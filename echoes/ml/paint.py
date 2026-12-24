"""Draw animal outlines: a see-through colour over each animal, a line around it, its label, and a key with the counts.

The picture passed in must already have people blurred; nothing here removes a blur."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .render import _font

FILL = 0.42


def mask_of(score: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Raw outline scores (coarse grid) -> true/false at `size` (width, height), smooth at the edges."""
    import cv2

    return cv2.resize(score.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0


def polygons(score: np.ndarray, most: int = 3) -> list[list[list[float]]]:
    """Outline as a few closed shapes, points normalised to [0, 1] (for drawing over a live picture in the browser)."""
    import cv2

    gh, gw = score.shape
    m = mask_of(score, (gw * 2, gh * 2)).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:most]:
        if out and cv2.contourArea(c) < 12:
            break
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0]
        if len(c) >= 3:
            out.append([[round(float(x) / (gw * 2), 4), round(float(y) / (gh * 2), 4)] for x, y in c])
    return out


def fill(rgb: np.ndarray, items: list[dict], alpha: float = FILL) -> np.ndarray:
    """items: dict(mask=bool [H, W], colour=(r, g, b)). No part of the picture gets two colours. Returns a new picture."""
    import cv2

    out = rgb.copy()
    H, W = out.shape[:2]
    t = max(1, round(max(H, W) / 700))
    free = np.ones((H, W), bool)
    for it in sorted(items, key=lambda i: int(i["mask"].sum())):  # where two overlap, the smaller one is in front
        m = it["mask"] & free
        free &= ~m
        if not m.any():
            continue
        col = np.array(it["colour"], np.float32)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        part, pm = out[y0:y1, x0:x1], m[y0:y1, x0:x1]
        part[pm] = (part[pm] * (1 - alpha) + col * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, tuple(int(v) for v in it["colour"]), t, cv2.LINE_AA)
    return out


def labels(im: Image.Image, animals: list[dict], few: int = 5) -> None:
    """A small label on every animal: its whole label when there is room (few animals, or only one or two of its kind),
    else only its number (the key has the names). An animal whose label is None gets none."""
    d = ImageDraw.Draw(im)
    W, H = im.size
    f, small = _font(max(11, max(W, H) // 58)), _font(max(10, max(W, H) // 76))
    alike = {}
    for a in animals:
        alike[a.get("group"), a.get("taxon_id")] = alike.get((a.get("group"), a.get("taxon_id")), 0) + 1
    names = {id(a): len(animals) <= few or (a.get("group") == "species" and alike[a["group"], a["taxon_id"]] <= 2) for a in animals}
    done = []
    for a in sorted(animals, key=lambda a: not names[id(a)]):
        if a.get("label") is None:
            continue
        x, y, w, h = a["bbox"]
        text, f = (a["label"], f) if names[id(a)] else (str(a["number"]), small)
        tb = d.textbbox((0, 0), text, font=f)
        tw, th, pad = tb[2] - tb[0], tb[3] - tb[1], 3
        cx = min(max(0, (x + w / 2) * W - tw / 2 - pad), max(0, W - tw - 2 * pad))
        ty = y * H - th - 2 * pad - 1
        ty = ty if ty >= 0 else y * H + 1
        r = [cx, ty, cx + tw + 2 * pad, ty + th + 2 * pad]
        for _ in range(6):  # move down past a label that is already there
            hit = next((o for o in done if r[0] < o[2] and o[0] < r[2] and r[1] < o[3] and o[1] < r[3]), None)
            if hit is None:
                break
            r = [r[0], hit[3] + 1, r[2], hit[3] + 1 + r[3] - r[1]]
        done.append(r)
        d.rounded_rectangle(r, radius=3, fill=a["rgb"])
        d.text((r[0] + pad - tb[0], r[1] + pad - tb[1]), text, fill=_ink(a["rgb"]), font=f)


def _ink(c) -> tuple[int, int, int]:
    return (16, 22, 20) if 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 120 else (255, 255, 255)


def key(im: Image.Image, rows: list[dict], total: int) -> None:
    """Top-left panel: how many animals, then one line per species with its colour and count."""
    if not total:
        return
    d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    s = max(12, max(W, H) // 56)
    f, fb = _font(s), _font(round(s * 1.15))
    head = f"{total} animal{'s' if total != 1 else ''}"
    lines = [(r["name"], str(r["count"]), r["colour"]) for r in rows]
    tw = max([d.textlength(head, font=fb)] + [d.textlength(n, font=f) + d.textlength(c, font=f) + 2.6 * s for n, c, _ in lines])
    pad, lh = round(0.7 * s), round(1.5 * s)
    w, h = min(W - 8, tw + 2 * pad), 2 * pad + round(1.5 * s) + lh * len(lines)
    m = max(6, s // 2)
    d.rounded_rectangle([m, m, m + w, m + h], radius=max(6, s // 2), fill=(12, 20, 18, 205))
    d.text((m + pad, m + pad), head, fill=(255, 255, 255), font=fb)
    y = m + pad + round(1.6 * s)
    for n, c, col in lines:
        rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        d.rounded_rectangle([m + pad, y + s * 0.15, m + pad + s * 0.9, y + s * 1.05], radius=3, fill=rgb)
        d.text((m + pad + 1.4 * s, y), n, fill=(240, 244, 242), font=f)
        d.text((m + w - pad - d.textlength(c, font=f), y), c, fill=(255, 255, 255), font=f)
        y += lh


def picture(im: Image.Image, animals: list[dict], rows: list[dict], total: int, out: Path | None = None) -> Image.Image:
    """animals: dict(score=raw outline or None, bbox, label, number, colour="#rrggbb"). The finished picture."""
    im = im.convert("RGB")
    for a in animals:
        a["rgb"] = tuple(int(a["colour"][i:i + 2], 16) for i in (1, 3, 5))
    items = [dict(mask=mask_of(a["score"], im.size), colour=a["rgb"]) for a in animals if a.get("score") is not None]
    res = Image.fromarray(fill(np.asarray(im), items))
    labels(res, animals)
    key(res, rows, total)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        res.save(out, quality=90)
    return res
