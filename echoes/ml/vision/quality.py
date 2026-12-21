"""Measured image quality: blur, exposure, contrast, monochrome (infrared night) detection, noise, and degradations
used only for clearly labelled robustness tests."""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
MAX_PIXELS = 60_000_000


class ImageDecodeError(Exception):
    pass


def load(data: bytes | str) -> Image.Image:
    """Decode safely: size limit, integrity check, EXIF orientation applied."""
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
        im = Image.open(src)
        im.verify()
        src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
        im = Image.open(src)
        im.load()
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")
    except Exception as e:
        raise ImageDecodeError(f"not a valid image: {e}") from e


def exif_summary(im: Image.Image, keep_location: bool = False) -> dict:
    """Camera make, model and capture time. GPS is dropped unless explicitly kept (location protection)."""
    out = {}
    try:
        ex = im.getexif()
        tags = {271: "make", 272: "model", 306: "datetime", 36867: "datetime_original"}
        for k, n in tags.items():
            if k in ex:
                out[n] = str(ex.get(k))[:64]
        if keep_location and 34853 in ex:
            out["has_gps"] = True
    except Exception:
        pass
    return out


@dataclass
class ImageQuality:
    width: int
    height: int
    blur_laplacian_var: float
    brightness: float
    contrast: float
    dark_fraction: float
    bright_fraction: float
    monochrome: bool
    noise_sigma: float
    low_light: bool
    blurred: bool


def quality(im: Image.Image) -> ImageQuality:
    from scipy import ndimage

    w, h = im.size
    small = im.copy()
    small.thumbnail((512, 512))
    a = np.asarray(small, np.float32) / 255.0
    g = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * 255.0
    lap = float(ndimage.laplace(g).var())
    lum = g / 255.0
    chroma = float(np.mean(np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])))
    hp = g - ndimage.gaussian_filter(g, 1.5)
    noise = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    bright = float(lum.mean())
    return ImageQuality(width=w, height=h, blur_laplacian_var=lap, brightness=bright, contrast=float(lum.std()),
                        dark_fraction=float(np.mean(lum < 0.08)), bright_fraction=float(np.mean(lum > 0.97)),
                        monochrome=chroma < 0.02, noise_sigma=noise, low_light=bright < 0.18, blurred=lap < 60.0)


def quality_dict(im: Image.Image) -> dict:
    return asdict(quality(im))


def phash(im: Image.Image, size: int = 8, factor: int = 4) -> str:
    """Perceptual hash (DCT of a 32x32 greyscale thumbnail; bits = low frequencies above their median)."""
    from scipy.fft import dct

    n = size * factor
    g = np.asarray(im.convert("L").resize((n, n), Image.LANCZOS), np.float32)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:size, :size]
    bits = (d > np.median(d)).flatten()
    return "".join(f"{int(''.join('1' if b else '0' for b in bits[i:i + 4]), 2):x}" for i in range(0, bits.size, 4))


# ---- degradations: synthetic, for robustness testing only (never presented as real observations) ---------------
def degrade(im: Image.Image, kind: str, level: float, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=level))
    if kind == "motion":
        from scipy import ndimage

        k = max(3, int(level) | 1)
        a = np.asarray(im, np.float32)
        a = np.stack([ndimage.uniform_filter1d(a[..., c], size=k, axis=1) for c in range(3)], -1)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "dark":
        a = np.asarray(im, np.float32) / 255.0
        a = np.clip(a * level, 0, 1)
        a = a + rng.normal(0, 0.02 * (1 / max(level, 0.05)) ** 0.5, a.shape)
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if kind == "infrared":
        g = ImageOps.grayscale(im)
        a = np.asarray(g, np.float32) / 255.0 * level
        a = a + rng.normal(0, 0.03, a.shape)
        g = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        return Image.merge("RGB", (g, g, g))
    if kind == "occlusion":
        a = np.asarray(im).copy()
        h, w = a.shape[:2]
        bh, bw = int(h * level), int(w * level)
        y, x = rng.integers(0, max(1, h - bh)), rng.integers(0, max(1, w - bw))
        foliage = np.array([46, 74, 38], np.uint8)
        a[y:y + bh, x:x + bw] = foliage + rng.integers(0, 30, (bh, bw, 3), dtype=np.uint8)
        return Image.fromarray(a)
    if kind == "noise":
        a = np.asarray(im, np.float32) / 255.0 + rng.normal(0, level, (im.size[1], im.size[0], 3))
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if kind == "lowres":
        w, h = im.size
        return im.resize((max(8, int(w * level)), max(8, int(h * level))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    raise ValueError(kind)
