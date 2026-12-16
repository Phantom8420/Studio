"""Animated captions from HyperFrames (heygen-com/hyperframes, Apache-2.0).

HyperFrames renders an HTML/GSAP composition to video by seeking a paused
timeline frame by frame in headless Chrome, so a render is deterministic. Its
registry ships caption styles that look like hand-made After Effects work; this
module borrows them instead of rebuilding each one in ffmpeg.

Every caption component in the registry keeps its words in one JS array literal
(`WORDS = [...]` or `TRANSCRIPT = [...]`), some with a `RAW_GROUPS` literal next
to it. We fetch a component with `npx hyperframes add`, swap in our own Whisper
word timings, put the finished edit behind it as a `<video>`, and render.

Free and local: the CLI runs from npm, renders on this machine and needs no
account. Telemetry is switched off with DO_NOT_TRACK. Only the paid "Pro"
features of HyperFrames (reverse-any-video, style templates, cloud render) need
sign-in, and nothing here touches them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

VERSION = "0.10.46"
REGISTRY = "https://raw.githubusercontent.com/heygen-com/hyperframes/main/registry"

# Registry components whose words live in a plain array literal we can replace.
# The other caption-* components build their text differently and are left out.
CAPTION_STYLES = (
    "highlight",
    "pill-karaoke",
    "kinetic-slam",
    "clip-wipe",
    "gradient-fill",
    "neon-glow",
    "glitch-rgb",
    "matrix-decode",
    "particle-burst",
    "camera-follow",
    "texture",
)

_WORDS_RE = re.compile(r"((?:var|const|let)\s+(?:WORDS|TRANSCRIPT)\s*=\s*)\[.*?\];", re.S)
_GROUPS_RE = re.compile(r"((?:var|const|let)\s+RAW_GROUPS\s*=\s*)\[\s*\[.*?\]\s*,?\s*\];", re.S)
_DURATION_RE = re.compile(r'data-duration="[\d.]+"')
_DURATION_VAR_RE = re.compile(r"((?:var|const|let)\s+DURATION\s*=\s*)[\d.]+")
_ROOT_RE = re.compile(r"<div\b[^>]*\bdata-composition-id=[^>]*>")


class HyperframesNotFound(RuntimeError):
    """Node/npx is not installed, so HyperFrames cannot run."""


class HyperframesError(RuntimeError):
    """The CLI ran but failed, or a component was not in the expected shape."""


def npx_bin() -> str:
    found = shutil.which("npx")
    if not found:
        raise HyperframesNotFound(
            "npx not found. Install Node.js 22.19+ (free) to use --captions."
        )
    return found


def _run(args: list[str], cwd: Path) -> str:
    env = {**os.environ, "DO_NOT_TRACK": "1", "HYPERFRAMES_NO_TELEMETRY": "1"}
    cmd = [npx_bin(), "--yes", f"hyperframes@{VERSION}", *args]
    log.info("hyperframes %s", " ".join(args))
    proc = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip()[-1500:]
        raise HyperframesError(f"hyperframes {args[0]} failed:\n{tail}")
    return proc.stdout


def _write_config(project: Path) -> None:
    (project / "hyperframes.json").write_text(json.dumps({
        "registry": REGISTRY,
        "paths": {"blocks": "compositions", "components": "compositions/components",
                  "assets": "assets"},
    }, indent=2), encoding="utf-8")


def component_html(style: str, cache_dir: Path) -> str:
    """The registry source of `caption-<style>`, fetched once and cached."""
    if style not in CAPTION_STYLES:
        raise HyperframesError(f"Unknown caption style {style!r}. Pick one of {CAPTION_STYLES}.")
    name = f"caption-{style}"
    scaffold = cache_dir / "hyperframes" / VERSION
    path = scaffold / "compositions" / "components" / f"{name}.html"
    if not path.exists():
        scaffold.mkdir(parents=True, exist_ok=True)
        _write_config(scaffold)
        _run(["add", name, "--no-clipboard"], cwd=scaffold)
    return path.read_text(encoding="utf-8")


def group_words(words: list[dict], *, max_words: int = 3, pause: float = 0.15) -> list[list[int]]:
    """[first, last] word indices per caption group: break on a sentence end,
    a pause of `pause` seconds or `max_words`, as the HyperFrames caption guide does."""
    groups: list[list[int]] = []
    start = 0
    for i, word in enumerate(words):
        last = i == len(words) - 1
        ends_sentence = word["text"].rstrip()[-1:] in ".!?,"
        gap = not last and words[i + 1]["start"] - word["end"] >= pause
        if last or ends_sentence or gap or i - start + 1 >= max_words:
            groups.append([start, i])
            start = i + 1
    return groups


def fill_component(
    html: str,
    words: list[dict],
    *,
    duration: float,
    width: int,
    height: int,
    fps: float,
    video_src: str = "assets/base.mp4",
) -> str:
    """Swap the component's sample words, length, size and background for ours."""
    if not _WORDS_RE.search(html):
        raise HyperframesError("Component has no WORDS/TRANSCRIPT array to replace.")
    html = _WORDS_RE.sub(lambda m: m.group(1) + json.dumps(words) + ";", html, count=1)
    html = _GROUPS_RE.sub(lambda m: m.group(1) + json.dumps(group_words(words)) + ";", html, count=1)
    html = _DURATION_RE.sub(f'data-duration="{duration:.3f}"', html)
    html = _DURATION_VAR_RE.sub(lambda m: f"{m.group(1)}{duration:.3f}", html)
    html = re.sub(r'data-fps="[\d.]+"', f'data-fps="{fps:g}"', html)
    if (width, height) != (1920, 1080):
        # shortcut: a plain swap of the 1920x1080 design size; type sizes and max widths
        # inside the component stay landscape-tuned. Re-tune per style if portrait looks off.
        size = {"1920": str(width), "1080": str(height)}
        html = re.sub(r"\b(1920|1080)\b", lambda m: size[m.group(1)], html)
    root = _ROOT_RE.search(html)
    if not root:
        raise HyperframesError("Component has no composition root.")
    video = (
        f'\n      <video id="hf-base" class="clip" data-start="0" data-duration="{duration:.3f}" '
        f'src="{video_src}" muted style="position:absolute;inset:0;width:100%;height:100%;'
        f'object-fit:cover;z-index:0"></video>'
    )
    return html[: root.end()] + video + html[root.end():]


def burn_captions(
    video_path: Path,
    words: Iterable[dict],
    out_path: Path,
    *,
    style: str,
    duration: float,
    width: int,
    height: int,
    fps: float,
    cache_dir: Path,
) -> Path:
    """Render `video_path` with `style` captions over it to `out_path`, audio kept."""
    from ffmpeg_tools import ffmpeg_bin

    words = [
        {"text": w["text"].strip(), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
        for w in words if w["text"].strip()
    ]
    if not words:
        raise HyperframesError("No words to caption.")
    html = fill_component(
        component_html(style, cache_dir), words,
        duration=duration, width=width, height=height, fps=fps,
    )
    work_root = cache_dir / "hyperframes" / "renders"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_root) as tmp:
        project = Path(tmp)
        _write_config(project)
        (project / "assets").mkdir()
        shutil.copy2(video_path, project / "assets" / "base.mp4")
        (project / "index.html").write_text(html, encoding="utf-8")
        silent = project / "captioned.mp4"
        _run(["render", "--output", str(silent), "--fps", f"{fps:g}", "--quiet"], cwd=project)
        # The page renders muted; put the edit's own audio back without re-encoding.
        subprocess.run(
            [ffmpeg_bin(), "-v", "error", "-y", "-i", str(silent), "-i", str(video_path),
             "-map", "0:v", "-map", "1:a?", "-c", "copy", "-shortest", str(out_path)],
            check=True,
        )
    return out_path
