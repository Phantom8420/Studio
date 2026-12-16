"""Assign footage to every slot and panel of a plan: greedy CLIP matching."""
from __future__ import annotations

import numpy as np

from autoedit.footage import Shot
from autoedit.plan import EditPlan, Query
from autoedit.vision import embed_texts

REUSE = 0.35      # score cost of using a shot again (scaled by how often)
TOPIC = 0.5       # weight of "is this the topic at all"
PERSON = 0.15     # cut-outs and silhouettes need a person in frame


def _query_vec(q: Query, cache: dict) -> np.ndarray | None:
    if q.embedding:
        return np.asarray(q.embedding, np.float32)
    if q.text:
        if q.text not in cache:
            cache[q.text] = embed_texts([q.text])[0]
        return cache[q.text]
    return None


def assign(plan: EditPlan, shots: list[Shot], topic: str = "") -> EditPlan:
    if not shots:
        raise ValueError("no footage to match against")
    embs = np.stack([s.emb for s in shots])
    person = np.array([s.person for s in shots])
    durs = np.array([s.duration for s in shots])
    topical = embs @ embed_texts([f"a photo of {topic}"])[0] if topic else np.zeros(len(shots))
    topical = (topical - topical.mean()) / (topical.std() + 1e-6) * 0.05   # z-score, small scale like cosine gaps
    used = np.zeros(len(shots))
    cache: dict = {}

    def pick(q: Query, dur: float, want_person: bool) -> int:
        v = _query_vec(q, cache)
        score = (embs @ v if v is not None else np.zeros(len(shots))) + TOPIC * topical - REUSE * used
        if want_person:
            score += PERSON * person
        score[durs < min(dur, 2.5) * 0.9] -= 10      # too short to fill the slot
        k = int(np.argmax(score))
        used[k] += 1
        return k

    def place(k: int, dur: float) -> tuple[str, float]:
        s = shots[k]
        slack = max(s.duration - dur, 0)
        # centred in the shot; each reuse starts further in, so repeats show different frames
        off = (slack * 0.5 + 0.7 * (used[k] - 1)) % slack if slack > 0.01 else 0.0
        return str(s.src), round(s.start + off, 3)

    for i, slot in enumerate(plan.slots):
        if slot.flash:
            continue
        k = pick(slot.query, slot.duration, slot.cut)
        slot.src, slot.src_in = place(k, slot.duration)
    # a flash is the silhouette of the shot it lands on (or the one before, at the end)
    for i, slot in enumerate(plan.slots):
        if slot.flash:
            donor = next((s for s in plan.slots[i + 1:] if s.src), None) or \
                    next((s for s in reversed(plan.slots[:i]) if s.src), None)
            if donor:
                slot.src, slot.src_in = donor.src, donor.src_in
    for p in plan.panels:
        k = pick(p.query, p.end - p.start, False)
        p.src, p.src_in = place(k, p.end - p.start)
    return plan
