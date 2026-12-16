"""The edit plan: every decision the auto-editor makes, as plain data.

A plan comes from a reference video (reference.py) or from a task + music
(recipe.py), gets footage assigned (match.py), then compiles to a HyperFrames
composition (compose.py). It is JSON so it can be inspected and hand-tuned.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Query:
    """What footage a slot wants: a reference frame embedding, or a text prompt."""
    text: str = ""
    embedding: list[float] | None = None


@dataclass
class Slot:
    start: float
    end: float
    query: Query = field(default_factory=Query)
    cut: bool = False        # subject cutout layered above the title
    flash: bool = False      # white silhouette of the subject over the previous shot
    push: bool = False       # slow zoom in
    whip: bool = False       # horizontal motion-blur slide
    bg: str = ""             # "" | "dream" (pale blurred backdrop) | "whip" | "crowd"
    # filled by match.py
    src: str = ""
    src_in: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Panel:
    start: float
    end: float
    x: int
    y: int
    w: int
    h: int
    side: str = "left"       # slide in from
    query: Query = field(default_factory=Query)
    src: str = ""
    src_in: float = 0.0


@dataclass
class Title:
    text: str
    start: float
    end: float
    x: int = 0               # bounding box of the lettering, 1920x1080 space
    y: int = 290
    w: int = 1920
    h: int = 700
    color: str = "#b8130c"


@dataclass
class Overlay:
    kind: str                # "mark" (glowing initials card) | "streak" | "stamp" | "crest"
    start: float
    end: float


@dataclass
class Voice:
    """A commentary line lifted from a source clip's own audio."""
    start: float
    end: float
    src: str
    src_in: float
    text: str = ""


@dataclass
class EditPlan:
    duration: float
    subject: str = ""
    music: str = ""
    music_offset: float = 0.0
    letterbox: int = 0       # bar height in px at 1080p
    grade: dict = field(default_factory=lambda: {"contrast": 1.14, "saturation": 1.2, "gamma": 0.96})
    slots: list[Slot] = field(default_factory=list)
    panels: list[Panel] = field(default_factory=list)
    titles: list[Title] = field(default_factory=list)
    overlays: list[Overlay] = field(default_factory=list)
    voices: list[Voice] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1, default=lambda o: o.item()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EditPlan":
        d = json.loads(path.read_text(encoding="utf-8"))
        q = lambda x: Query(**x)  # noqa: E731
        return cls(
            **{k: v for k, v in d.items() if k not in ("slots", "panels", "titles", "overlays", "voices")},
            slots=[Slot(**{**s, "query": q(s["query"])}) for s in d["slots"]],
            panels=[Panel(**{**p, "query": q(p["query"])}) for p in d["panels"]],
            titles=[Title(**t) for t in d["titles"]],
            overlays=[Overlay(**o) for o in d["overlays"]],
            voices=[Voice(**v) for v in d.get("voices", [])],
        )


def retime(t: float, src_beats: list[float], dst_beats: list[float]) -> float:
    """Move a time from one track's beat grid onto another's, keeping its place between beats."""
    import numpy as np

    n = min(len(src_beats), len(dst_beats))
    if n < 2:
        return t
    idx = np.interp(t, src_beats[:n], np.arange(n), left=np.nan, right=np.nan)
    if np.isnan(idx):  # outside the grid: extrapolate at the edge tempo
        side = 0 if t < src_beats[0] else n - 1
        ratio = (dst_beats[1] - dst_beats[0]) / (src_beats[1] - src_beats[0]) if side == 0 else \
                (dst_beats[n - 1] - dst_beats[n - 2]) / (src_beats[n - 1] - src_beats[n - 2])
        return dst_beats[side] + (t - src_beats[side]) * ratio
    return float(np.interp(idx, np.arange(n), dst_beats[:n]))
