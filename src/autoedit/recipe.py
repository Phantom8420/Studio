"""No reference: build a hype-edit plan from a topic and the music's beat grid.

The structure is the one the reference analyser finds in cinematic sports
edits: glowing intro card, big first-name title with the subject cut out in
front of it, silhouette flashes on bar lines, a whip, a split-screen burst,
the surname title, a pale dream section and a closing hero shot.
"""
from __future__ import annotations

from autoedit.plan import EditPlan, Overlay, Panel, Query, Slot, Title

PROMPTS = {
    "hero": "a dramatic close-up portrait of {t}",
    "face": "extreme close-up of {t}'s face",
    "action": "{t} in action, fast motion",
    "wide": "a wide cinematic shot of {t} in the arena",
    "celebrate": "{t} celebrating with fists raised",
    "crowd": "a huge cheering crowd",
    "detail": "close-up detail of {t}'s equipment",
}


def build(topic: str, beats: list[float], duration: float, *, subject: str = "") -> EditPlan:
    subject = subject or topic
    words = [w.upper() for w in subject.split()] or ["TITLE"]
    first, last = words[0], words[-1]
    beats = [b for b in beats if b < duration]
    if len(beats) < 16:
        raise ValueError("need at least 16 beats of music for a recipe edit")
    plan = EditPlan(duration=beats[-1] if duration - beats[-1] < 0.5 else duration, subject=subject, letterbox=130)
    q = {k: Query(text=v.format(t=topic)) for k, v in PROMPTS.items()}
    n = len(beats)
    b = lambda i: beats[min(i, n - 1)]  # noqa: E731
    bar = 4

    # intro: two bars of glowing initials with streaks
    intro = 2 * bar
    plan.overlays += [Overlay("mark", 0.0, b(intro)), Overlay("streak", b(1), b(1) + 0.3),
                      Overlay("streak", b(intro - 2), b(intro - 2) + 0.5)]
    cycle = ["hero", "face", "action", "celebrate", "detail", "wide"]

    def run(i0: int, i1: int, step: int, cut: bool, kinds: list[str], flash_every: int = 0, **extra):
        i, k = i0, 0
        while i < i1:
            j = min(i + step, i1)
            if flash_every and k and k % flash_every == 0:
                plan.slots.append(Slot(b(i), b(i) + 0.05, flash=True))
                plan.slots.append(Slot(b(i) + 0.05, b(j), q[kinds[k % len(kinds)]], cut=cut, push=True, **extra))
            else:
                plan.slots.append(Slot(b(i), b(j), q[kinds[k % len(kinds)]], cut=cut, push=step > 1, **extra))
            i, k = j, k + 1

    # section A: first name behind the subject, one shot per beat, flash every 4 shots
    a1 = intro + 4 * bar
    plan.titles.append(Title(first, b(intro), b(a1)))
    run(intro, a1, 1, True, cycle, flash_every=4)
    # section B: action at full speed, a whip into a split-screen burst
    b1 = a1 + 2 * bar
    run(a1, b1 - 2, 1, False, ["action", "wide", "action", "detail"], flash_every=3)
    plan.slots.append(Slot(b(b1 - 2), b(b1 - 1), q["action"], whip=True, bg="whip"))
    plan.slots.append(Slot(b(b1 - 1), b(b1), q["wide"]))
    for k, (x, side) in enumerate([(0, "left"), (640, "up"), (1280, "down")]):
        plan.panels.append(Panel(b(b1 - 1) + 0.07 * k, b(b1), x, 0, 640, 1080, side,
                                 q[("action", "face", "celebrate")[k]]))
    # section C: surname, condensed, held shots with the subject in front
    c1 = min(b1 + 2 * bar, n - bar - 1)
    plan.titles.append(Title(last, b(b1), b(c1), x=440, y=170, w=1040, h=780))
    run(b1, c1, 2, True, ["hero", "celebrate", "face"])
    plan.overlays.append(Overlay("crest", b(c1) - 0.6, b(c1)))
    # section D: dream backdrop, then the closing hero shot over the crowd
    d1 = max(c1 + 1, n - bar)
    plan.titles.append(Title(first, b(c1), plan.duration))
    run(c1, d1, 2, True, ["celebrate", "face"], flash_every=1, bg="dream")
    plan.slots.append(Slot(b(d1), plan.duration, q["hero"], cut=True, push=True, bg="crowd"))
    plan.overlays.append(Overlay("stamp", plan.duration - 0.6, plan.duration))
    return plan
