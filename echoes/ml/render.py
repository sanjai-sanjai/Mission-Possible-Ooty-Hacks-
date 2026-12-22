"""Rendering of evidence artefacts from real inputs: log-mel spectrograms (with optional time-frequency relevance
overlay), image relevance heatmaps, privacy blurring. Pure numpy + PIL (matplotlib only for the colour tables)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@lru_cache(maxsize=4)
def lut(name: str = "magma") -> np.ndarray:
    try:
        from matplotlib import colormaps

        return (colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    except Exception:
        g = np.linspace(0, 255, 256).astype(np.uint8)
        return np.stack([g, g, g], 1)


def logmel(x: np.ndarray, sr: int, n_mels: int = 128, fmax: float = 16000, hop: int = 320) -> np.ndarray:
    import librosa

    S = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=hop, n_mels=n_mels, fmin=50, fmax=fmax)
    return librosa.power_to_db(S, ref=np.max, top_db=80)


def spectrogram_png(x: np.ndarray, sr: int, out: Path, max_seconds: float = 120.0, width_per_s: int = 40,
                    height: int = 256) -> dict:
    x = x[: int(max_seconds * sr)]
    S = logmel(x, sr)
    a = (S - S.min()) / (S.max() - S.min() + 1e-9)
    img = lut("magma")[(a[::-1] * 255).astype(np.uint8)]
    w = max(200, int(len(x) / sr * width_per_s))
    im = Image.fromarray(img).resize((w, height), Image.BILINEAR)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return dict(path=str(out), seconds=len(x) / sr, fmin=50, fmax=16000, mel_bins=128, width=w, height=height)


def overlay_png(base: Image.Image, rel: np.ndarray, out: Path, alpha: float = 0.55) -> str:
    """Positive relevance as a warm overlay on the image (relevance grid upsampled bilinearly)."""
    r = np.maximum(np.asarray(rel, np.float32), 0)
    r = r / (r.max() + 1e-9)
    heat = Image.fromarray((r * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    h = np.asarray(heat, np.float32) / 255.0
    col = lut("inferno")[(h * 255).astype(np.uint8)].astype(np.float32)
    b = np.asarray(base.convert("RGB"), np.float32)
    a = (alpha * h)[..., None]
    o = (b * (1 - a) + col * a).clip(0, 255).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(o).save(out, quality=88)
    return str(out)


def blur_regions(im: Image.Image, boxes_px: list, radius: float = 18) -> Image.Image:
    """Blur people (and anything else passed) before an image is stored for display (privacy)."""
    im = im.copy()
    for (x0, y0, x1, y1) in boxes_px:
        reg = im.crop((int(x0), int(y0), int(x1), int(y1))).filter(ImageFilter.GaussianBlur(radius))
        im.paste(reg, (int(x0), int(y0)))
    return im


BOX_COLOURS = {"species": (62, 224, 143), "unfamiliar": (184, 146, 255), "unsure": (255, 181, 71)}


@lru_cache(maxsize=8)
def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType sizes
        return ImageFont.load_default()


def draw_boxes(im: Image.Image, dets: list, out: Path) -> str:
    """Animal boxes on the display copy. A box with a "label" (from services/counting.py, e.g. "Tiger 2") gets that
    label in a chip above it, coloured by its group; boxes without one get their position number."""
    im = im.copy().convert("RGB")
    d = ImageDraw.Draw(im)
    W, H = im.size
    lw = max(2, max(W, H) // 400)
    f = _font(max(12, max(W, H) // 55))
    for k, det in enumerate(dets):
        x, y, w, h = det["bbox"]
        col = BOX_COLOURS.get(det.get("group"), (255, 214, 64))
        b = [x * W, y * H, (x + w) * W, (y + h) * H]
        d.rectangle(b, outline=(20, 24, 22), width=lw + 2)
        d.rectangle(b, outline=col, width=lw)
        text = det.get("label") or f"{k + 1}"
        tb = d.textbbox((0, 0), text, font=f)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(3, th // 4)
        ty = b[1] - th - 2 * pad if b[1] - th - 2 * pad >= 0 else b[1]
        tx = min(max(0, b[0]), max(0, W - tw - 2 * pad))
        d.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=col)
        d.text((tx + pad - tb[0], ty + pad - tb[1]), text, fill=(20, 24, 22), font=f)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=88)
    return str(out)
