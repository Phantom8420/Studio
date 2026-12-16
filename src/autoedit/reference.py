"""Read a reference edit and write down everything it does, as an EditPlan.

Detected: cuts and flash frames, letterbox, black title cards, persistent
overlay titles (position, colour, letter count, whether the subject stands in
front of them), white silhouette flashes, split-screen panels, horizontal
whips, pale blurred backdrops, the grade, and a CLIP embedding of every shot
so footage with the same composition can be found for it.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoedit.plan import EditPlan, Overlay, Panel, Query, Slot, Title
from autoedit.vision import GRAB_H, GRAB_W, embed_images, grab, person_score
from ffmpeg_tools import ffmpeg_bin, probe_json

log = logging.getLogger(__name__)
SX = 1920 / GRAB_W   # analysis frames are 320x180; plan coordinates are 1080p


@dataclass
class _Shot:
    start: float
    end: float
    frame: np.ndarray
    card: bool = False
    title_px: np.ndarray | None = None   # bool mask of overlay-title pixels in this shot


def measure_cuts(video: Path) -> tuple[list[float], list[float]]:
    """(cuts, flashes) from HyperFrames' detector; scene-change fallback without Node."""
    try:
        from motion.hyperframes import _run
        with tempfile.TemporaryDirectory() as tmp:
            d = json.loads(_run(["measure", "cuts", str(video), "--json"], Path(tmp)))
        return [c["t"] for c in d["cuts"]], [n["t"] for n in d.get("not_cuts", []) if n.get("kind") == "flash"]
    except Exception as exc:
        log.warning("hyperframes measure failed (%s); using scene detection", exc)
        from editing.verify import detect_scene_cuts
        return detect_scene_cuts(video, threshold=0.3), []


def letterbox(video: Path, total: float) -> int:
    out = subprocess.run(
        [ffmpeg_bin(), "-ss", f"{total * 0.3:.2f}", "-t", "4", "-i", str(video), "-vf", "cropdetect=limit=24:round=2",
         "-f", "null", "-"], capture_output=True, text=True).stderr
    crops = [ln.rsplit("crop=", 1)[1].split()[0] for ln in out.splitlines() if "crop=" in ln]
    if not crops:
        return 0
    w, h, _, _ = map(int, max(set(crops), key=crops.count).split(":"))
    bar = round((1 - (h / w) / (9 / 16)) * 1080 / 2) if w else 0
    return max(0, bar) if bar > 20 else 0


def _hsv(f: np.ndarray):
    x = f.astype(np.float32) / 255
    v = x.max(axis=2)
    s = np.where(v > 0, (v - x.min(axis=2)) / np.maximum(v, 1e-6), 0)
    return s, v


def is_card(f: np.ndarray) -> bool:
    """Mostly black frame with a graphic on it."""
    luma = f.mean(axis=2)
    return (luma < 30).mean() > 0.7


def white_flash(f: np.ndarray) -> bool:
    return (f.min(axis=2) > 235).mean() > 0.10


def whip(f: np.ndarray) -> bool:
    """Horizontal motion blur: detail survives vertically but not horizontally."""
    y = f.mean(axis=2)
    gx = np.abs(np.diff(y, axis=1)).mean()
    gy = np.abs(np.diff(y, axis=0)).mean()
    return gy > 1.5 and gx / gy < 0.3


def dreamy(f: np.ndarray) -> bool:
    """Pale, soft backdrop at the frame edges (a subject cut out over a blurred bright plate)."""
    edges = np.concatenate([f[:, : GRAB_W // 4], f[:, -GRAB_W // 4:]], axis=1)
    y = edges.mean(axis=2)
    return y.mean() > 165 and np.abs(np.diff(y, axis=1)).mean() < 4


def panel_edges(f: np.ndarray, bar: int, title_px: np.ndarray | None = None) -> list[int]:
    """x positions (analysis px) of full-height straight vertical seams: split-screen borders."""
    top = int(bar / SX) + 2
    body = f[top: GRAB_H - top].astype(np.int16)
    d = np.abs(np.diff(body, axis=1)).max(axis=2)             # (rows, w-1)
    valid = np.ones_like(d, bool)
    if title_px is not None:                                  # letter strokes are not seams
        t = title_px[top: GRAB_H - top]
        valid = ~(t[:, 1:] | t[:, :-1])
    strong = ((d > 40) & valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
    min_w = GRAB_W // 8
    xs = [x for x in range(min_w, GRAB_W - min_w) if strong[x] > 0.65 and strong[x] >= strong[x - 2:x + 3].max()]
    merged: list[int] = []
    for x in xs:
        if not merged or x - merged[-1] >= min_w:
            merged.append(x)
    return merged


def persistent(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Saturated pixels that keep the same colour across a cut: overlay graphics, not footage."""
    sa, va = _hsv(a)
    same = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) < 28
    return same & (sa > 0.45) & (va > 0.3)


def letter_count(mask: np.ndarray) -> int:
    cols = mask.mean(axis=0) > 0.04
    runs = np.diff(np.concatenate([[0], cols.astype(np.int8), [0]]))
    return int((runs == 1).sum())


def pick_word(words: list[str], letters: int) -> str:
    return min(words, key=lambda w: (abs(len(w) - letters), -len(w))) if words else ""


def analyse(video: Path, subject: str = "") -> EditPlan:
    total = float(probe_json(video)["format"]["duration"])
    cuts, flashes = measure_cuts(video)
    bar = letterbox(video, total)
    bounds = [0.0, *[c for c in cuts if 0 < c < total], total]
    shots = [_Shot(a, b, grab(video, (a + b) / 2)) for a, b in zip(bounds, bounds[1:]) if b - a > 0.01]
    for s in shots:
        s.card = is_card(s.frame)

    # the edit ends where the picture goes black for good
    while len(shots) > 1 and shots[-1].frame.mean() < 8:
        shots.pop()
    end = shots[-1].end
    words = [w.upper() for w in subject.split()] or ["TITLE"]
    plan = EditPlan(duration=end, subject=subject, letterbox=bar)

    _find_titles(shots, plan, words)

    prev_panels: list[Panel] = []
    for i, s in enumerate(shots):
        f, dur = s.frame, s.end - s.start
        if s.card:
            plan.overlays.append(Overlay("mark", s.start, s.end))
            continue
        if dur <= 0.12 and white_flash(f):
            plan.slots.append(Slot(s.start, s.end, flash=True))
            continue
        edges = panel_edges(f, bar, s.title_px) if dur > 0.12 else []
        if edges:
            prev_panels = _panels(s, edges, bar, prev_panels, plan)
            continue
        prev_panels = []
        masked = f.copy()
        if s.title_px is not None:
            masked[s.title_px] = 128
        emb = embed_images([masked])
        slot = Slot(s.start, s.end, Query(embedding=emb[0].round(5).tolist()))
        slot.whip = whip(f)
        slot.bg = "whip" if slot.whip else ""
        # a subject that always hides the same letters shows no occlusion, so a person in a title shot counts too
        slot.cut = _behind_title(s, plan) or (s.title_px is not None and person_score(emb)[0] > 0.6)
        if slot.cut and dreamy(f):
            slot.bg = "dream"
        slot.push = dur >= 0.45 and not slot.whip  # shortcut: zoom is assumed on held shots, not measured
        plan.slots.append(slot)

    for t in flashes:
        if t < end:
            plan.overlays.append(Overlay("streak", t, t + 0.25))
    plan.grade = _grade([s.frame for s in shots if not s.card])
    log.info("reference: %d slots, %d panels, %d titles, %d overlays, letterbox %d",
             len(plan.slots), len(plan.panels), len(plan.titles), len(plan.overlays), bar)
    return plan


def _find_titles(shots: list[_Shot], plan: EditPlan, words: list[str]) -> None:
    """Group shots that share a saturated graphic that survives the cut into title runs."""
    n = len(shots)
    masks = [np.zeros((GRAB_H, GRAB_W), bool) for _ in range(n)]
    for i in range(n - 1):
        a, b = shots[i].frame, shots[i + 1].frame
        if shots[i].card or shots[i + 1].card:
            continue
        m = persistent(a, b)
        rest = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)[~m]
        if m.mean() > 0.01 and rest.size and rest.mean() > 30:   # the footage changed, the graphic did not
            masks[i] |= m
            masks[i + 1] |= m
    colors = [np.median(shots[i].frame[masks[i]], axis=0) if masks[i].mean() > 0.015 else None for i in range(n)]
    colors = [c if c is not None and c.max() > 120 and (c.max() - c.min()) / c.max() > 0.6 else None for c in colors]
    boxes = [_box(m) for m in masks]

    def same(i, j):
        return (colors[i] is not None and colors[j] is not None and np.abs(colors[i] - colors[j]).max() < 45
                and _iou(boxes[i], boxes[j]) > 0.4)

    i = 0
    while i < n:
        if colors[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and same(j, j + 1):
            j += 1
        start, stop = shots[i].start, shots[j].end
        if stop - start >= 0.6:
            # template: pixels that are title-coloured in at least half of the run
            hit = np.mean([(np.abs(shots[k].frame.astype(np.int16) - colors[i]).max(axis=2) < 45) & masks[k]
                           for k in range(i, j + 1)], axis=0)
            tpl = _dilate(hit >= 0.5, 2)
            x0, y0, x1, y1 = _box(tpl) or boxes[i]
            if (x1 - x0) < 1.2 * (y1 - y0):      # tall, narrow graphic: an emblem, not a word
                plan.overlays.append(Overlay("crest", start, stop))
                i = j + 1
                continue
            color = "#%02x%02x%02x" % tuple(int(c) for c in colors[i])
            word = pick_word(words, letter_count((hit >= 0.5)[y0:y1, x0:x1]))
            plan.titles.append(Title(word, start, stop, int(x0 * SX), int(y0 * SX),
                                     int((x1 - x0) * SX), int((y1 - y0) * SX), color))
            for k in range(i, j + 1):
                shots[k].title_px = tpl
        i = j + 1


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _box(m: np.ndarray):
    """Bounding box of the dense part of a mask (ignores stray pixels)."""
    cols = np.nonzero(m.mean(axis=0) > 0.03)[0]
    rows = np.nonzero(m.mean(axis=1) > 0.03)[0]
    if not len(cols) or not len(rows):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _behind_title(s: _Shot, plan: EditPlan) -> bool:
    """Part of the title is hidden in this shot, so the subject stands in front of it."""
    title = next((t for t in plan.titles if t.start <= s.start < t.end), None)
    if title is None or s.title_px is None or not s.title_px.any():
        return False
    color = np.array([int(title.color[k:k + 2], 16) for k in (1, 3, 5)])
    showing = (np.abs(s.frame.astype(np.int16) - color).max(axis=2) < 45) & s.title_px
    return showing.sum() < 0.85 * s.title_px.sum()


def _panels(s: _Shot, edges: list[int], bar: int, prev: list[Panel], plan: EditPlan) -> list[Panel]:
    xs = [0, *edges, GRAB_W]
    y, h = bar, 1080 - 2 * bar
    crops = [s.frame[:, a:b] for a, b in zip(xs, xs[1:]) if b - a > 10]
    regions = [(a, b) for a, b in zip(xs, xs[1:]) if b - a > 10]
    embs = embed_images(crops)
    out = []
    for k, ((a, b), e) in enumerate(zip(regions, embs)):
        x, w = int(a * SX), int((b - a) * SX)
        same = next((p for p in prev if abs(p.x - x) < 40 and abs(p.w - w) < 40
                     and np.dot(p.query.embedding, e) > 0.85), None)
        if same:
            same.end = s.end
            out.append(same)
            continue
        p = Panel(s.start, s.end, x, y, w, h, ("left", "up", "down", "right")[k % 4],
                  Query(embedding=e.round(5).tolist()))
        plan.panels.append(p)
        out.append(p)
    return out


def _grade(frames: list[np.ndarray]) -> dict:
    if not frames:
        return EditPlan(0).grade
    sat = float(np.mean([_hsv(f)[0].mean() for f in frames]))
    std = float(np.mean([f.mean(axis=2).std() for f in frames]))
    # shortcut: absolute targets from the reference look; per-source matching would be tighter
    return {"contrast": round(min(max(std / 52, 0.95), 1.3), 2),
            "saturation": round(min(max(sat / 0.33, 0.85), 1.45), 2), "gamma": 0.96}
