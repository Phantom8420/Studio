"""Frame grabs and CLIP embeddings: the eyes of the auto-editor.

CLIP (open_clip ViT-B-32, LAION weights) runs on CPU, free. The weights (~600 MB)
download once from Hugging Face on first use.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from ffmpeg_tools import ffmpeg_bin

GRAB_W, GRAB_H = 320, 180


def grab(video: Path | str, t: float, w: int = GRAB_W, h: int = GRAB_H) -> np.ndarray:
    """One RGB frame at `t` seconds as an (h, w, 3) uint8 array."""
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    if len(raw) < w * h * 3:
        return np.zeros((h, w, 3), np.uint8)
    return np.frombuffer(raw[: w * h * 3], np.uint8).reshape(h, w, 3)


@lru_cache(maxsize=1)
def _model():
    import open_clip
    import torch

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    return model, preprocess, open_clip.get_tokenizer("ViT-B-32")


def embed_images(frames: list[np.ndarray]) -> np.ndarray:
    """Unit-norm CLIP embeddings, one row per frame."""
    import torch
    from PIL import Image

    if not frames:
        return np.zeros((0, 512), np.float32)
    model, preprocess, _ = _model()
    batch = torch.stack([preprocess(Image.fromarray(f)) for f in frames])
    with torch.no_grad():
        emb = model.encode_image(batch).float()
    return torch.nn.functional.normalize(emb, dim=-1).numpy()


def embed_texts(texts: list[str]) -> np.ndarray:
    import torch

    model, _, tokenizer = _model()
    with torch.no_grad():
        emb = model.encode_text(tokenizer(texts)).float()
    return torch.nn.functional.normalize(emb, dim=-1).numpy()


def zero_shot(emb: np.ndarray, yes: str, no: str) -> np.ndarray:
    """P(yes) per row of `emb`, CLIP zero-shot between two captions."""
    t = embed_texts([yes, no])
    logits = 100 * emb @ t.T
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e[:, 0] / e.sum(axis=1)


def person_score(emb: np.ndarray) -> np.ndarray:
    return zero_shot(emb, "a photo of a person", "a photo with no people in it")
