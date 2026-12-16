"""Real commentary lines from the footage's own audio ("...is the world champion!").

Every source clip is transcribed once (faster-whisper, CPU; cached next to the
video), the short segments that name the subject or sound like a hype call
are scored, and the best one or two are placed over the intro card and the
build-up into the last title.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from autoedit.plan import EditPlan, Voice

log = logging.getLogger(__name__)
HYPE = ("world champion", "champion", "championship", "what a", "unbelievable", "incredible", "wins", "victory", "history",
        "lights out", "pole position", "the lead", "fastest", "sensational", "magnificent", "brilliant",
        "here he comes", "he's done it", "six", "century", "goal")
MIN_LEN, MAX_LEN = 1.2, 6.0


def transcript(video: Path) -> list[dict]:
    cache = video.with_suffix(".transcript.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from audio.transcribe import transcribe_audio

    t = transcribe_audio(video, language="en")
    segs = [{"start": s.start, "end": s.end, "text": s.text,
             "conf": sum(w.probability for w in s.words) / len(s.words) if s.words else 0.0}
            for s in t.segments]
    cache.write_text(json.dumps(segs, indent=1), encoding="utf-8")
    return segs


def score(seg: dict, subject: str) -> float:
    """0 when the segment is no use; higher for the subject's name and hype calls."""
    if not MIN_LEN <= seg["end"] - seg["start"] <= MAX_LEN or seg["conf"] < 0.5:
        return 0.0
    text = seg["text"].lower()
    names = sum(2.0 for w in subject.lower().split() if _heard(w, text))
    hype = sum(1.5 for h in HYPE if re.search(rf"\b{re.escape(h)}\b", text))
    return (names + hype) * seg["conf"] if names + hype else 0.0


def _heard(name: str, text: str) -> bool:
    """Whisper mangles surnames ("for Stappen"), so a close-enough word or word pair counts."""
    from difflib import SequenceMatcher

    words = re.findall(r"[a-z']+", text)
    grams = words + [a + b for a, b in zip(words, words[1:])]
    return any(g == name or (len(name) > 4 and SequenceMatcher(None, g, name).ratio() >= 0.75) for g in grams)


def pick(candidates: list[tuple[float, str, dict]], n: int = 2) -> list[tuple[str, dict]]:
    """Best `n` distinct lines from (score, src, segment) candidates."""
    out: list[tuple[str, dict]] = []
    for sc, src, seg in sorted(candidates, key=lambda c: -c[0]):
        key = re.sub(r"\W+", " ", seg["text"].lower()).strip()
        if sc > 0 and all(re.sub(r"\W+", " ", s["text"].lower()).strip() != key for _, s in out):
            out.append((src, seg))
        if len(out) == n:
            break
    return out


def place(plan: EditPlan, lines: list[tuple[str, dict]]) -> list[Voice]:
    """First line over the intro, second ending where the last title section drops in."""
    voices: list[Voice] = []
    drop = plan.titles[-1].start if plan.titles else plan.duration - 1.0
    for k, (src, seg) in enumerate(lines):
        length = seg["end"] - seg["start"]
        start = 0.3 if k == 0 else drop - length
        start = max(start, voices[-1].end + 0.2 if voices else 0.0)
        end = min(start + length, plan.duration)
        if end - start < MIN_LEN:
            continue
        voices.append(Voice(round(start, 3), round(end, 3), src, round(seg["start"], 3), seg["text"]))
    return voices


def add(plan: EditPlan, videos: list[Path], subject: str) -> EditPlan:
    cands = []
    for v in videos:
        try:
            cands += [(score(s, subject), str(v), s) for s in transcript(v)]
        except Exception as exc:  # a clip with no audio track is not fatal
            log.warning("no transcript for %s: %s", v.name, exc)
    plan.voices = place(plan, pick(cands))
    for v in plan.voices:
        log.info("commentary %.2f-%.2f: %r", v.start, v.end, v.text)
    if not plan.voices:
        log.warning("commentary: no line in the footage names %r or sounds like a call", subject)
    return plan
