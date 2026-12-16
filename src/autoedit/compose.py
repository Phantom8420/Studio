"""Compile a matched EditPlan into a HyperFrames composition and render it.

Layers: footage plates z1, titles z2, subject cut-outs z3, panels and white
silhouette flashes z4, overlays z5-7, letterbox z50. Every clip is extracted
and graded with ffmpeg first (cached by recipe), cut-outs come from
`hyperframes remove-background` (local u2net, CPU).
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path

from autoedit.plan import EditPlan, Slot
from ffmpeg_tools import ffmpeg_bin
from motion.hyperframes import _run

log = logging.getLogger(__name__)
FPS = 30
TEMPLATE = Path(__file__).with_name("template.html")
DREAM = "gblur=sigma=38,eq=brightness=0.22:contrast=0.8:saturation=0.35"
WHIP = "avgblur=sizeX=36:sizeY=1"
CROWD = "gblur=sigma=6"
FONTS = ("C:/Windows/Fonts/timesbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
         "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf")


class Composer:
    def __init__(self, plan: EditPlan, project: Path):
        self.plan, self.project = plan, project.resolve()
        self.assets = self.project / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        g = plan.grade
        self.grade = (f"eq=contrast={g['contrast']}:saturation={g['saturation']}:gamma={g['gamma']},"
                      "colorbalance=bs=0.04:bm=0.02:rs=-0.02,unsharp=5:5:0.6")
        self.layers: list[str] = []
        self.tweens: list[str] = []

    # media -------------------------------------------------------------
    def extract(self, src: str, src_in: float, dur: float, vf: str = "", size=(1920, 1080)) -> Path:
        w, h = size
        chain = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={FPS},{self.grade}"
        if vf:
            chain += "," + vf
        tag = hashlib.md5(f"{src}|{src_in:.3f}|{dur:.3f}|{chain}".encode()).hexdigest()[:12]
        out = self.assets / f"c_{tag}.mp4"
        if not out.exists():
            subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{src_in:.3f}", "-t", f"{dur + 0.1:.3f}",
                            "-i", src, "-an", "-vf", chain, "-t", f"{dur + 0.05:.3f}", "-c:v", "libx264",
                            "-crf", "14", "-pix_fmt", "yuv420p", str(out)], check=True)
        return out

    def cutout(self, plate: Path) -> Path:
        out = plate.with_suffix(".webm")
        if not out.exists():
            _run(["remove-background", str(plate), "-o", str(out), "--quality", "balanced"], self.project)
        return out

    def video(self, id_: str, src: Path, start: float, dur: float, z: int, style: str = "") -> None:
        self.layers.append(
            f'<video id="{id_}" class="clip" data-start="{start:.3f}" data-duration="{dur:.3f}" '
            f'data-track-index="{z}" src="assets/{src.name}" muted style="z-index:{z};{style}"></video>')

    def title_png(self, i: int, text: str, w: int, h: int, color: str) -> Path:
        """The word drawn so its ink fills exactly w x h: the reference's stretched lettering."""
        from PIL import Image, ImageDraw, ImageFont

        font_path = next((f for f in FONTS if Path(f).exists()), None)
        font = ImageFont.truetype(font_path, 400) if font_path else ImageFont.load_default(400)
        x0, y0, x1, y1 = font.getbbox(text)
        img = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((-x0, -y0), text, font=font, fill=color)
        out = self.assets / f"title{i}.png"
        img.resize((max(w, 1), max(h, 1)), Image.LANCZOS).save(out)
        return out

    # sections ------------------------------------------------------------
    def slots(self) -> None:
        slots = [s for s in self.plan.slots if s.src]
        for i, s in enumerate(slots):
            if s.flash:
                sil = self.cutout(self.extract(s.src, s.src_in, max(s.duration, 0.1)))
                self.video(f"f{i}", sil, s.start, s.duration, 4, "filter:brightness(0) invert(1)")
                continue
            nxt = slots[i + 1] if i + 1 < len(slots) else None
            hold = nxt.duration if nxt and nxt.flash else 0.0   # the plate keeps running under a flash
            dur = s.duration + hold
            plate = self.extract(s.src, s.src_in, dur)
            under = {"dream": lambda: self.extract(s.src, s.src_in, dur, DREAM),
                     "whip": lambda: self.extract(s.src, s.src_in, dur, WHIP),
                     "crowd": lambda: self.extract(s.src, s.src_in, dur, CROWD)}.get(s.bg, lambda: plate)()
            self.video(f"p{i}", under, s.start, dur, 1)
            ids = [f"#p{i}"]
            if s.cut:
                style = "transform:scale(1.05);transform-origin:50% 100%" if s.bg == "crowd" else ""
                self.video(f"c{i}", self.cutout(plate), s.start, dur, 3, style)
                ids.append(f"#c{i}")
            if s.whip:
                self.tweens.append(f'tl.fromTo("#p{i}", {{xPercent: 8, scale: 1.3}}, {{xPercent: -14, scale: 1.3, '
                                   f'duration: {s.duration:.3f}, ease: "power2.in"}}, {s.start:.3f});')
            elif s.push:
                self.tweens.append(f'tl.fromTo("{", ".join(ids)}", {{scale: 1}}, {{scale: 1.09, '
                                   f'duration: {s.duration:.3f}, ease: "none"}}, {s.start:.3f});')

    def panels(self) -> None:
        frm = {"left": "xPercent: -100", "right": "xPercent: 100", "up": "yPercent: -100", "down": "yPercent: 100"}
        for j, p in enumerate(q for q in self.plan.panels if q.src):
            clip = self.extract(p.src, p.src_in, p.end - p.start, size=(p.w, p.h))
            self.video(f"n{j}", clip, p.start, p.end - p.start, 4,
                       f"inset:auto;left:{p.x}px;top:{p.y}px;width:{p.w}px;height:{p.h}px;box-shadow:0 0 0 3px #000")
            self.tweens.append(f'tl.from("#n{j}", {{{frm.get(p.side, frm["left"])}, duration: 0.12, '
                               f'ease: "expo.out"}}, {p.start:.3f});')

    def titles(self) -> None:
        for k, t in enumerate(self.plan.titles):
            png = self.title_png(k, t.text, t.w, t.h, t.color)
            self.layers.append(
                f'<div id="t{k}" class="clip" data-start="{t.start:.3f}" data-duration="{t.end - t.start:.3f}" '
                f'data-track-index="2" style="position:absolute;left:{t.x}px;top:{t.y}px;width:{t.w}px;'
                f'height:{t.h}px;z-index:2"><img id="t{k}-in" src="assets/{png.name}" style="width:100%;height:100%"></div>')
            self.tweens.append(f'tl.fromTo("#t{k}-in", {{scale: 1.08, filter: "blur(6px)"}}, {{scale: 1, '
                               f'filter: "blur(0px)", duration: 0.16, ease: "expo.out"}}, {t.start:.3f});')

    def overlays(self) -> None:
        initials = "".join(w[0] for w in self.plan.subject.upper().split()[:2]) or "•"
        color = self.plan.titles[0].color if self.plan.titles else "#d4140d"
        for k, o in enumerate(self.plan.overlays):
            d = o.end - o.start
            box = f'id="o{k}" class="clip" data-start="{o.start:.3f}" data-duration="{d:.3f}" data-track-index="6"'
            if o.kind == "mark":
                self.layers.append(
                    f'<div {box} style="position:absolute;inset:0;z-index:6;display:flex;align-items:center;'
                    f'justify-content:center"><div id="o{k}-in" style="font:700 360px TitleFont,serif;color:{color};'
                    f'text-shadow:0 0 40px {color},0 0 90px {color}">{initials}</div></div>')
                self.tweens.append(f'tl.fromTo("#o{k}-in", {{scale: 1.12, filter: "blur(10px)", opacity: 0}}, '
                                   f'{{scale: 1, filter: "blur(0px)", opacity: 1, duration: 0.25, ease: "expo.out"}}, {o.start:.3f});')
                self.tweens.append(f'tl.to("#o{k}-in", {{scale: 1.05, duration: {max(d - 0.25, 0.01):.3f}, '
                                   f'ease: "none"}}, {o.start + 0.25:.3f});')
            elif o.kind == "streak":
                self.layers.append(
                    f'<div {box} style="position:absolute;left:0;top:{560 + 120 * (k % 3)}px;width:1920px;height:200px;'
                    f'z-index:6;mix-blend-mode:screen"><div id="o{k}-in" style="position:absolute;inset:0;'
                    f'background:linear-gradient(90deg,transparent,{color} 30%,#ffb347 55%,{color} 75%,transparent);'
                    f'filter:blur(14px);opacity:.9"></div></div>')
                self.tweens.append(f'tl.fromTo("#o{k}-in", {{xPercent: -70, scaleY: 0.3, opacity: 0}}, '
                                   f'{{xPercent: 70, scaleY: 1, opacity: 1, duration: {d:.3f}, ease: "power2.inOut"}}, {o.start:.3f});')
            elif o.kind in ("crest", "stamp"):
                svg = (f'<svg viewBox="0 0 400 460" style="width:100%" fill="none" stroke="{color}" stroke-width="12">'
                       '<path d="M200 20 L330 80 L380 200 L340 330 L270 420 L200 440 L130 420 L60 330 L20 200 L70 80 Z"/>'
                       f'<text x="200" y="290" text-anchor="middle" font-family="TitleFont,serif" font-size="190" '
                       f'fill="{color}" stroke="none">{initials}</text></svg>')
                self.layers.append(f'<div {box} style="position:absolute;left:600px;top:150px;width:720px;z-index:7">'
                                   f'<div id="o{k}-in">{svg}</div></div>')
                self.tweens.append(f'tl.fromTo("#o{k}-in", {{scale: 1.6, filter: "blur(12px)", opacity: 0}}, '
                                   f'{{scale: 1, filter: "blur(0px)", opacity: 1, duration: 0.1, ease: "expo.out"}}, {o.start:.3f});')
                if o.kind == "crest":
                    self.tweens.append(f'tl.to("#o{k}-in", {{opacity: 0.35, duration: 0.04, yoyo: true, repeat: 5, '
                                       f'ease: "none"}}, {o.start + 0.15:.3f});')

    def music(self) -> str:
        if not self.plan.music:
            return ""
        out = self.assets / "music.wav"
        cmd = [ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{self.plan.music_offset:.3f}", "-t",
               f"{self.plan.duration:.3f}", "-i", self.plan.music]
        for v in self.plan.voices:
            cmd += ["-ss", f"{v.src_in:.3f}", "-t", f"{v.end - v.start:.3f}", "-i", v.src]
        if self.plan.voices:
            cmd += ["-filter_complex", duck_filter(self.plan.voices), "-map", "[out]"]
        subprocess.run(cmd + ["-vn", "-ac", "2", "-ar", "48000", "-t", f"{self.plan.duration:.3f}", str(out)],
                       check=True)
        return (f'<audio id="music" class="clip" data-start="0" data-duration="{self.plan.duration:.3f}" '
                f'src="assets/music.wav"></audio>')

    def write(self) -> Path:
        self.slots()
        self.panels()
        self.titles()
        self.overlays()
        audio = self.music()
        font = next((f for f in FONTS if Path(f).exists()), None)
        if font:
            shutil.copy2(font, self.assets / "title.ttf")
        bar = self.plan.letterbox
        bars = (f'<div class="bar" style="top:0;height:{bar}px"></div>'
                f'<div class="bar" style="top:{1080 - bar}px;height:{bar}px"></div>') if bar else ""
        html = (TEMPLATE.read_text(encoding="utf-8")
                .replace("{{DURATION}}", f"{self.plan.duration:.3f}")
                .replace("{{LAYERS}}", "\n      ".join(self.layers + [bars, audio]))
                .replace("/*{{TWEENS}}*/", "\n      ".join(self.tweens)))
        index = self.project / "index.html"
        index.write_text(html, encoding="utf-8")
        log.info("compose: %d layers, %d tweens", len(self.layers), len(self.tweens))
        return index


def duck_filter(voices, ramp: float = 0.15, depth: float = 0.75) -> str:
    """Music (input 0) dips ~12 dB with short ramps under each voice line (inputs 1..n), voices on top."""
    dips = [f"clip(min(t-{v.start - ramp:.3f}\\,{v.end + ramp:.3f}-t)/{ramp}\\,0\\,1)" for v in voices]
    dip = dips[0]
    for d in dips[1:]:
        dip = f"max({dip}\\,{d})"
    parts = [f"[0:a]aformat=channel_layouts=stereo,volume='1-{depth}*{dip}':eval=frame[m]"]
    for i, v in enumerate(voices, 1):
        ms = int(v.start * 1000)
        parts.append(f"[{i}:a]aformat=channel_layouts=stereo,volume=1.6,adelay={ms}|{ms}[v{i}]")
    parts.append("[m]" + "".join(f"[v{i}]" for i in range(1, len(voices) + 1))
                 + f"amix=inputs={len(voices) + 1}:normalize=0:duration=first[out]")
    return ";".join(parts)


def render(plan: EditPlan, project: Path, output: Path) -> Path:
    project = project.resolve()
    Composer(plan, project).write()
    _run(["render", "--output", str(output.resolve()), "--fps", str(FPS), "--quiet"], project)
    return output
