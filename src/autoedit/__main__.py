"""python -m autoedit: build an edit from a reference video, or from a task alone.

  python -m autoedit --reference ref.mp4 --topic "lewis hamilton"
  python -m autoedit --reference https://youtu.be/... --topic "max verstappen" --music song.mp3
  python -m autoedit --task "make a 20s max verstappen edit"            # picks a royalty-free track that suits it
  python -m autoedit --task "..." --footage my_clips/      # your own clips instead of web search
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import replace
from pathlib import Path

from autoedit import commentary, compose, footage, match, music, recipe, reference
from autoedit.plan import EditPlan, retime

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("autoedit")


COMMENTARY = re.compile(r"\b(?:(?:with|and|plus|add|adding|include)\s+)?(?:some\s+)?"
                        r"(?:real\s+|race\s+|broadcast\s+|live\s+)?commentary\b", re.I)
DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b", re.I)
FILLER = {"a", "an", "the", "and", "with", "please", "for", "me", "of", "to", "it", "long"}


def parse_task(task: str) -> tuple[str, float | None, bool]:
    """("make a 20s max verstappen edit with commentary") -> ("max verstappen", 20.0, True).

    Raises ValueError naming any words it could not place, rather than dropping them.
    """
    wants = bool(COMMENTARY.search(task))
    t = COMMENTARY.sub(" ", task)
    m = DURATION.search(t)
    dur = float(m.group(1)) if m else None
    t = DURATION.sub(" ", t)
    t = re.sub(r"^\s*(?:please\s+)?(?:(?:make|create|build|do|give me)\s+)?(?:me\s+)?(?:to\s+)?(?:an?\s+)?", "", t,
               flags=re.I)
    kind = re.compile(r"\b(?:hype\s+|cinematic\s+|sports\s+)?(?:edit|video|tribute|montage)\b", re.I)
    topic, rest = (kind.split(t, maxsplit=1) + [""])[:2]
    unknown = [w for w in re.findall(r"[\w']+", rest) if w.lower() not in FILLER]
    if unknown:
        raise ValueError(f"didn't understand: {' '.join(unknown)}")
    topic = " ".join(w for w in topic.split() if w.lower() not in ("with", "and"))
    return topic, dur, wants


def beats_of(path: Path) -> list[float]:
    return list(music.grid(path).beats)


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
    ap.add_argument("--music", type=Path, help="soundtrack; with a reference, the edit is retimed onto its beats; without one, a royalty-free track is picked to suit the task")
    ap.add_argument("--duration", type=float, help="seconds (no-reference mode)")
    ap.add_argument("--footage", type=Path, action="append", default=[], help="your own clips (file or folder)")
    ap.add_argument("--out", type=Path, help="project folder (default output/autoedit/<topic>)")
    ap.add_argument("--commentary", action="store_true", help="lift real commentary lines from the clips' audio")
    ap.add_argument("--plan-only", action="store_true", help="write plan.json and stop before rendering")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        task_topic, task_dur, task_commentary = parse_task(a.task) if a.task else ("", None, False)
    except ValueError as exc:
        ap.error(f"--task: {exc}")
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
        duration = a.duration or task_dur or 20.0
        if a.music:
            track = a.music
            g = music.grid(track)
            offset = music.window(list(g.beats), list(g.beat_strength), duration)[0]
        else:
            track, offset, credit = music.pick(a.task or topic, ROOT / "inputs" / "cache" / "music" / out.name,
                                               duration)
            (out / "music_credit.txt").write_text(credit + "\n", encoding="utf-8")   # CC BY / NCS need it shown
            g = music.grid(track)
        plan = recipe.build(topic, [b - offset for b in g.beats if b >= offset], duration, subject=subject)
        plan.music, plan.music_offset = str(track.resolve()), offset

    videos = gather(topic, a.footage)
    plan = match.assign(plan, footage.library(videos), topic)
    if a.commentary or task_commentary:
        plan = commentary.add(plan, videos, subject)
    plan.save(out / "plan.json")
    log.info("plan written to %s", out / "plan.json")
    if a.plan_only:
        return out / "plan.json"
    video = compose.render(plan, out, out / "edit.mp4")
    log.info("done: %s", video)
    return video


if __name__ == "__main__":
    main()
