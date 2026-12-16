"""Soundtrack for a no-reference edit: find an upbeat track and the stretch of it worth cutting to."""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from autoedit.footage import JS

log = logging.getLogger(__name__)

# plain "edit audio" searches return 20-min compilations; these lean towards single tracks
QUERIES = ("phonk edit audio #shorts", "hype edit audio #shorts", "edit audio song", "{t} edit audio")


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


def tempo_fit(bpm: float) -> float:
    bpm = bpm * 2 if bpm < 85 else bpm                  # half-time reads as the same pulse
    return 1.0 if 110 <= bpm <= 175 else 0.5


def pick(topic: str, out_dir: Path, duration: float, *, per_query: int = 6) -> tuple[Path, float]:
    """Download candidate tracks for `topic`, return (best track, offset into it)."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)

    def usable(info, *, incomplete):
        d = info.get("duration")
        return "skip: length" if d and not duration + 2 <= d <= 600 else None

    opts = {"format": "ba[ext=m4a]/ba", "outtmpl": str(out_dir / "%(id)s.%(ext)s"), "match_filter": usable,
            "quiet": True, "no_warnings": True, "ignoreerrors": True, "writeinfojson": True, "js_runtimes": JS}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for q in QUERIES:
            ydl.download([f"ytsearch{per_query}:{q.format(t=topic)}"])

    scored = []
    for track in sorted(p for p in out_dir.iterdir() if p.suffix in (".m4a", ".webm", ".opus", ".mp3")):
        try:
            g = grid(track)
        except Exception as exc:  # noqa: BLE001 - one bad download shouldn't sink the pick
            log.warning("music: skipping %s (%s)", track.name, exc)
            continue
        offset, score = window(list(g.beats), list(g.beat_strength), duration)
        scored.append((score * tempo_fit(g.bpm), track, offset, g.bpm))
    if not scored:
        raise RuntimeError(f"music: no usable track found for {topic!r}; pass --music")
    score, track, offset, bpm = max(scored, key=lambda x: x[0])
    meta = out_dir / f"{track.stem}.info.json"
    title = json.loads(meta.read_text(encoding="utf-8")).get("title", track.stem) if meta.exists() else track.stem
    log.info("music: %r, %.0f bpm, from %.1fs (score %.2f of %d tracks)", title, bpm, offset, score, len(scored))
    return track, offset
