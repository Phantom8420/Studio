"""Soundtrack for a no-reference edit: a royalty-free track that suits the edit, and the stretch worth cutting to."""
from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from autoedit.footage import JS

log = logging.getLogger(__name__)

# words in the task -> (Openverse mood search, NCS search, bpm range the cuts want); first match wins
MOODS = (
    (r"tribute|emotional|sad|farewell|retire|legacy|memorial|journey", "emotional cinematic", "emotional", (60, 110)),
    (r"cinematic|epic|movie|trailer", "epic cinematic trailer", "epic", (80, 150)),
    (r"chill|calm|aesthetic|lofi|travel|vlog", "chill lofi", "chill", (70, 110)),
    (r"dark|villain|aggressive|phonk|menace", "dark aggressive electronic", "phonk", (120, 175)),
    (r"", "energetic electronic", "dubstep", (110, 175)),   # hype / sports / default
)
# CC BY / BY-SA / CC0 only: CC 4.0 counts syncing music to video as an adaptation, which ND forbids
OPENVERSE = "https://api.openverse.org/v1/audio/?q={q}&license=by,by-sa,cc0&category=music&page_size={n}"


def grid(path: Path):
    """Beat grid of any audio or video file."""
    from audio.beat_detect import detect_beats
    from ffmpeg_tools import ffmpeg_bin

    if path.suffix.lower() not in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
        wav = Path(tempfile.mkdtemp()) / "audio.wav"
        subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "22050",
                        str(wav)], check=True)
        path = wav
    return detect_beats(path)


def window(beats: list[float], strength: list[float], duration: float) -> tuple[float, float]:
    """Best `duration`-long stretch, starting on a beat: (offset, score 0..1). Score rewards strong, even beats."""
    b, s = np.asarray(beats), np.asarray(strength)
    best = (0.0, 0.0)
    for i in range(0, len(b), 4):                       # start on a bar line so the intro card lands on the one
        inside = (b >= b[i]) & (b < b[i] + duration)
        if b[i] + duration > b[-1] or inside.sum() < 16:
            break
        gaps = np.diff(b[inside])
        steady = 1 / (1 + 10 * gaps.std() / gaps.mean())
        score = float(np.mean(s[inside] > 0.4) * steady)
        if score > best[1]:
            best = (float(b[i]), score)
    return best


def mood(purpose: str) -> tuple[str, str, tuple[int, int]]:
    return next((ov, ncs, bpm) for pat, ov, ncs, bpm in MOODS if re.search(pat, purpose, re.I))


def tempo_fit(bpm: float, lo: int = 110, hi: int = 175) -> float:
    if bpm < lo and lo <= bpm * 2 <= hi:
        bpm *= 2                                         # half-time reads as the same pulse
    return 1.0 if lo <= bpm <= hi else 0.5


def _openverse(query: str, out_dir: Path, duration: float, n: int) -> dict[str, dict]:
    req = urllib.request.Request(OPENVERSE.format(q=urllib.parse.quote(query), n=n),
                                 headers={"User-Agent": "autoedit"})
    credits = {}
    for r in json.load(urllib.request.urlopen(req, timeout=30))["results"]:
        if not duration + 2 <= (r.get("duration") or 0) / 1000 <= 600:
            continue
        path = out_dir / f"ov_{r['id']}.mp3"
        if not path.exists():
            try:
                urllib.request.urlretrieve(r["url"], path)
            except OSError as exc:
                log.warning("music: %s failed (%s)", r["title"], exc)
                continue
        credits[path.name] = {"title": r["title"], "credit": r.get("attribution") or
                              f'"{r["title"]}" by {r["creator"]} ({r["license"]})', "url": r["foreign_landing_url"]}
    return credits


def _ncs(query: str, out_dir: Path, duration: float, n: int) -> dict[str, dict]:
    """NoCopyrightSounds: free to use in videos with the credit from the description."""
    import yt_dlp

    def usable(info, *, incomplete):
        d = info.get("duration")
        if d and (not duration + 2 <= d <= 600 or "nocopyrightsounds" not in (info.get("channel") or "").lower()
                  .replace(" ", "")):
            return "skip"
        return None

    opts = {"format": "ba[ext=m4a]/ba", "outtmpl": str(out_dir / "ncs_%(id)s.%(ext)s"), "match_filter": usable,
            "quiet": True, "no_warnings": True, "ignoreerrors": True, "writeinfojson": True, "js_runtimes": JS}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"ytsearch{n}:NCS {query} NoCopyrightSounds"])
    credits = {}
    for meta in out_dir.glob("ncs_*.info.json"):
        info = json.loads(meta.read_text(encoding="utf-8"))
        track = next(out_dir.glob(f"ncs_{info['id']}.*[!n]"), None)   # the audio, not the .json
        if track:
            credits[track.name] = {"title": info["title"], "credit": f'{info["title"]} [NCS Release], '
                                   "Music provided by NoCopyrightSounds", "url": info["webpage_url"]}
    return credits


def pick(purpose: str, out_dir: Path, duration: float, *, per_source: int = 8) -> tuple[Path, float, str]:
    """Find royalty-free tracks that suit `purpose` (the task text); return (track, offset into it, credit line)."""
    ov_query, ncs_query, (lo, hi) = mood(purpose)
    out_dir = out_dir / ov_query.replace(" ", "_")   # one folder per mood, so moods don't mix
    out_dir.mkdir(parents=True, exist_ok=True)
    credits = {}
    for source in (_openverse, _ncs):
        try:
            credits.update(source(ov_query if source is _openverse else ncs_query, out_dir, duration, per_source))
        except Exception as exc:  # noqa: BLE001 - one source down shouldn't stop the other
            log.warning("music: %s unavailable (%s)", source.__name__, exc)

    scored = []
    for name in credits:
        try:
            g = grid(out_dir / name)
        except Exception as exc:  # noqa: BLE001 - one bad download shouldn't sink the pick
            log.warning("music: skipping %s (%s)", name, exc)
            continue
        offset, score = window(list(g.beats), list(g.beat_strength), duration)
        scored.append((score * tempo_fit(g.bpm, lo, hi), name, offset, g.bpm))
    if not scored:
        raise RuntimeError(f"music: no usable royalty-free track for {purpose!r}; pass --music")
    score, name, offset, bpm = max(scored)
    c = credits[name]
    log.info("music (%s): %r, %.0f bpm, from %.1fs (score %.2f of %d tracks)\n  credit: %s",
             ov_query, c["title"], bpm, offset, score, len(scored), c["credit"])
    return out_dir / name, offset, f'{c["credit"]}\n{c["url"]}'
