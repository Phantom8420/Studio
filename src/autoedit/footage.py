"""Footage for an edit: find clips for a topic on the web, split them into shots, embed each shot."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoedit.vision import embed_images, grab, person_score, zero_shot
from editing.verify import detect_scene_cuts

log = logging.getLogger(__name__)

QUERIES = ("{t} scene pack 4k", "{t} clips for edits", "{t} 4k highlights")
FORMAT = "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/b[height<=1080]"
MIN_SHOT = 0.5
JS = {"node": {}}  # YouTube hides most formats unless yt-dlp can run its player JS


@dataclass
class Shot:
    src: Path
    start: float
    end: float
    emb: np.ndarray
    person: float            # 0..1, CLIP's belief that a person is in frame

    @property
    def duration(self) -> float:
        return self.end - self.start


def fetch_topic(topic: str, out_dir: Path, *, per_query: int = 5, max_seconds: int = 600) -> list[Path]:
    """Search YouTube for footage of `topic` and download it (<=1080p). Writes credits.json."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    words = topic.lower().split()

    def short_enough(info, *, incomplete):
        d = info.get("duration")   # the search playlist itself has none: let it through
        if d and not 20 <= d <= max_seconds:
            return "skip: length"
        title = (info.get("title") or "").lower()
        if d and sum(w in title for w in words) < min(2, len(words)):
            return "skip: off topic"   # searches drift to other people fast
        return None

    opts = {
        "format": FORMAT, "merge_output_format": "mp4", "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "match_filter": short_enough, "retries": 15, "fragment_retries": 15, "http_chunk_size": 5 << 20,
        "quiet": True, "no_warnings": True, "ignoreerrors": True, "writeinfojson": True, "js_runtimes": JS,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        for q in QUERIES:
            ydl.download([f"ytsearch{per_query}:{q.format(t=topic)}"])
    videos = sorted(p for p in out_dir.glob("*.mp4"))
    credits = []
    for v in videos:
        info = v.with_suffix(".info.json")
        if info.exists():
            d = json.loads(info.read_text(encoding="utf-8"))
            credits.append({"file": v.name, "title": d.get("title"), "uploader": d.get("uploader"),
                            "url": d.get("webpage_url")})
    (out_dir / "credits.json").write_text(json.dumps(credits, indent=1), encoding="utf-8")
    log.info("footage: %d videos for %r", len(videos), topic)
    return videos


def download(url: str, out_dir: Path) -> Path:
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {"format": FORMAT, "merge_output_format": "mp4", "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
            "retries": 15, "fragment_retries": 15, "quiet": True, "no_warnings": True, "js_runtimes": JS}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return out_dir / f"{info['id']}.mp4"


def shots_of(video: Path) -> list[Shot]:
    """Shots of one video, cached next to it as <name>.shots.npz."""
    cache = video.with_suffix(".shots.npz")
    if cache.exists():
        z = np.load(cache)
        return [Shot(video, float(s), float(e), emb, float(p))
                for s, e, emb, p in zip(z["start"], z["end"], z["emb"], z["person"])]
    from ffmpeg_tools import probe_json

    total = float(probe_json(video)["format"]["duration"])
    bounds = [0.0, *detect_scene_cuts(video, threshold=0.3), total]
    spans = [(a, b) for a, b in zip(bounds, bounds[1:]) if b - a >= MIN_SHOT]
    frames = [grab(video, (a + b) / 2, 224, 224) for a, b in spans]
    keep = [i for i, f in enumerate(frames) if f.mean() > 18]  # black frames are not footage
    spans, frames = [spans[i] for i in keep], [frames[i] for i in keep]
    emb = embed_images(frames)
    person = person_score(emb)
    is_card = zero_shot(emb, "text or a logo on a plain background, a title card or end screen",
                        "a real photo or video frame") > 0.6
    rows = [i for i in range(len(spans)) if not is_card[i]]
    np.savez(cache, start=np.array([spans[i][0] for i in rows]), end=np.array([spans[i][1] for i in rows]),
             emb=emb[rows], person=person[rows])
    return shots_of(video)


def library(videos: list[Path]) -> list[Shot]:
    out: list[Shot] = []
    for v in videos:
        try:
            out += shots_of(v)
        except Exception as exc:  # one broken download must not sink the edit
            log.warning("skipping %s: %s", v.name, exc)
    log.info("footage: %d shots from %d videos", len(out), len(videos))
    return out

