"""python -m autoedit: build an edit from a reference video, or from a task alone.

  python -m autoedit --reference ref.mp4 --topic "lewis hamilton"
  python -m autoedit --reference https://youtu.be/... --topic "max verstappen" --music song.mp3
  python -m autoedit --task "make a 20s max verstappen edit" --music song.mp3
  python -m autoedit --task "..." --footage my_clips/      # your own clips instead of web search
"""
from __future__ import annotations

import argparse
import logging
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from autoedit import compose, footage, match, recipe, reference
from autoedit.plan import EditPlan, retime

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("autoedit")


def parse_task(task: str) -> tuple[str, float | None]:
    """("make a 20s max verstappen edit") -> ("max verstappen", 20.0)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", task, re.I)
    dur = float(m.group(1)) if m else None
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", " ", task, flags=re.I)
    t = re.sub(r"^\s*(?:please\s+)?(?:make|create|build|do|give me)\s+(?:me\s+)?(?:an?\s+)?", "", t, flags=re.I)
    t = re.sub(r"\b(?:long\s+)?(?:hype\s+|cinematic\s+|sports\s+)?(?:edit|video|tribute|montage)\b.*$", "", t, flags=re.I)
    return " ".join(t.split()), dur


def beats_of(path: Path) -> list[float]:
    from audio.beat_detect import detect_beats

    if path.suffix.lower() not in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
        wav = Path(tempfile.mkdtemp()) / "audio.wav"
        from ffmpeg_tools import ffmpeg_bin
        subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "22050",
                        str(wav)], check=True)
        path = wav
    return list(detect_beats(path).beats)


def retime_plan(plan: EditPlan, src: list[float], dst: list[float]) -> EditPlan:
    f = lambda t: round(retime(t, src, dst), 3)  # noqa: E731
    for group in (plan.slots, plan.panels, plan.titles, plan.overlays):
        for x in group:
            x.start, x.end = f(x.start), f(x.end)
    return replace(plan, duration=f(plan.duration))


def gather(topic: str, dirs: list[Path]) -> list[Path]:
    if dirs:
        vids = [p for d in dirs for p in ([d] if d.is_file() else sorted(d.rglob("*")))
                if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")]
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
        vids = footage.fetch_topic(topic, ROOT / "inputs" / "cache" / "autoedit" / slug)
    if not vids:
        raise SystemExit("no footage found; pass --footage with your own clips")
    return vids


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="autoedit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", help="reference edit: a video file or a URL")
    ap.add_argument("--task", default="", help='e.g. "make a 20s max verstappen edit"')
    ap.add_argument("--topic", help="what the footage is of (taken from --task if omitted)")
    ap.add_argument("--subject", help="name used for titles (defaults to the topic)")
    ap.add_argument("--music", type=Path, help="soundtrack; with a reference, the edit is retimed onto its beats")
    ap.add_argument("--duration", type=float, help="seconds (no-reference mode)")
    ap.add_argument("--footage", type=Path, action="append", default=[], help="your own clips (file or folder)")
    ap.add_argument("--out", type=Path, help="project folder (default output/autoedit/<topic>)")
    ap.add_argument("--plan-only", action="store_true", help="write plan.json and stop before rendering")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    task_topic, task_dur = parse_task(a.task) if a.task else ("", None)
    topic = a.topic or task_topic
    if not topic:
        ap.error("say what the edit is about: --topic or --task")
    subject = a.subject or topic
    out = a.out or ROOT / "output" / "autoedit" / re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    out.mkdir(parents=True, exist_ok=True)

    if a.reference:
        ref = Path(a.reference)
        if not ref.exists():
            ref = footage.download(a.reference, ROOT / "inputs" / "cache" / "references")
        plan = reference.analyse(ref, subject)
        if a.music:
            plan = retime_plan(plan, beats_of(ref), beats_of(a.music))
            plan.music = str(a.music.resolve())
        else:
            plan.music = str(ref.resolve())   # the reference's own soundtrack, so the cuts still land
    else:
        if not a.music:
            ap.error("no-reference mode needs --music to cut to")
        duration = a.duration or task_dur or 20.0
        plan = recipe.build(topic, beats_of(a.music), duration, subject=subject)
        plan.music = str(a.music.resolve())

    shots = footage.library(gather(topic, a.footage))
    plan = match.assign(plan, shots, topic)
    plan.save(out / "plan.json")
    log.info("plan written to %s", out / "plan.json")
    if a.plan_only:
        return out / "plan.json"
    video = compose.render(plan, out, out / "edit.mp4")
    log.info("done: %s", video)
    return video


if __name__ == "__main__":
    main()
