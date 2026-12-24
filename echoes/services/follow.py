"""Follow animals through the analysed frames of a video.

Each animal found in a frame is joined to the most similar one in the frames just before it (place, outline and what the
finder called it). A chain of joined animals is one "track": the same animal seen several times. Naming a track from its
clearest views is steadier than naming every frame alone. A track says nothing about individual identity: an animal that
leaves the picture and returns starts a new track.
"""
from __future__ import annotations

import numpy as np

from ..ml.vision.scene import iou

LEAST = 0.16  # likeness below which two finds are different animals
COAT_OTHER = 40  # change of colour (Lab) that shows another animal. Measured on three videos: one animal changes by at most 11
#                  from picture to picture (97 of 100 times), a black ostrich and the springbok in front of it differ by 60 to 90
COAT_SHARE = 0.1  # a colour that this share of the clearly found animals of a species has is normal for the species here
MAX_GAP = 3  # frames an animal may be missing (hidden behind another) before its track ends


def look_of(im) -> tuple[np.ndarray, np.ndarray]:
    """What a picture looks like as a whole: its layout and its colours, small enough to compare."""
    from PIL import Image

    a = np.asarray(im.convert("RGB").resize((24, 24), Image.BOX), np.float32)
    h = np.concatenate([np.bincount(c.ravel() * 24 // 256, minlength=24) for c in
                        np.moveaxis(np.asarray(im.convert("HSV").resize((120, 120)), np.int64), 2, 0)]).astype(float)
    return (a - a.mean((0, 1))).ravel(), h / h.sum()


def new_scene(a, b) -> bool:
    """Did the film cut to another place between two pictures? A moving camera keeps the colours and some of the layout."""
    n = np.linalg.norm(a[0]) * np.linalg.norm(b[0])
    return bool((n > 0 and float(a[0] @ b[0]) / n < 0.2) or np.minimum(a[1], b[1]).sum() < 0.78)


def coats(im, animals: list[dict]) -> None:
    """Note the mean colour of every animal inside its own outline, compared with the whole picture (so that a change of
    light does not count), in "coat". Of two animals one in front of the other the boxes are nearly the same; the coats are not."""
    import cv2

    shapes = [np.asarray(d["outline"]) > 0 if d.get("outline") is not None else None for d in animals]
    first = next((m for m in shapes if m is not None), None)
    if first is None:
        return
    h, w = first.shape
    lab = cv2.cvtColor(cv2.resize(np.asarray(im.convert("RGB")), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    times = np.sum([m for m in shapes if m is not None and m.shape == first.shape], 0)
    for d, m in zip(animals, shapes):
        if m is None or m.shape != first.shape:
            continue
        own = m & (times == 1)  # not where it lies over a neighbour, unless little else is left
        use = own if own.sum() >= max(3, 0.2 * m.sum()) else m
        if use.sum() >= 3:
            d["coat"] = lab[use].mean(0) - lab.mean((0, 1))


def other_coat(a, b) -> bool:
    return a is not None and b is not None and float(np.linalg.norm(np.asarray(a) - np.asarray(b))) >= COAT_OTHER


def borrowed(finds: list[dict], taxa: list, worn: list[tuple] | None = None) -> set[int]:
    """Which names of one picture may only come from the neighbour: the animal touches a better seen one of the same name
    but wears quite another coat (a black ostrich behind a springbok), and one that this species hardly has elsewhere (a
    zebra in the shade is also dark, but so are others). taxa[i]: the species name find i got, None if none. worn: every
    (name, find) of the video; without it, those of this picture."""
    from ..ml.vision.scene import crowded

    worn, out = worn if worn is not None else list(zip(taxa, finds)), set()
    for i, a in enumerate(finds):
        if taxa[i] is None or not any(j != i and taxa[j] == taxa[i] and b["score"] > a["score"] and other_coat(a.get("coat"), b.get("coat"))
                                      and crowded(a, [b]) for j, b in enumerate(finds)):
            continue
        others = [d["coat"] for t, d in worn if t == taxa[i] and d is not a and not d.get("weak") and d.get("coat") is not None]
        alike = [c for c in others if float(np.linalg.norm(c - a["coat"])) < COAT_OTHER / 2]
        if len(alike) < COAT_SHARE * len(others):
            out.add(i)
    return out


def _like(a: dict, b: dict, dt: int) -> float:
    """How well box b continues box a (0 = not at all)."""
    if a["bbox"][2] * a["bbox"][3] <= 0 or b["bbox"][2] * b["bbox"][3] <= 0:
        return 0.0
    v = iou(a["bbox"], b["bbox"])
    ax, ay = a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2
    bx, by = b["bbox"][0] + b["bbox"][2] / 2, b["bbox"][1] + b["bbox"][3] / 2
    size = max(np.sqrt(a["bbox"][2] * a["bbox"][3]), np.sqrt(b["bbox"][2] * b["bbox"][3]))
    near = 1.0 - np.hypot(ax - bx, ay - by) / (1.6 * size + 1e-9)  # a small bird can move more than its own length
    ratio = min(a["bbox"][2] * a["bbox"][3], b["bbox"][2] * b["bbox"][3]) / max(a["bbox"][2] * a["bbox"][3], b["bbox"][2] * b["bbox"][3])
    if near <= 0 or ratio < 0.25:
        return 0.0
    wa, wb = a.get("word") or a.get("label"), b.get("word") or b.get("label")
    same = 1.0 if wa == wb or "animal" in (wa, wb) else 0.8
    if a.get("kind") and b.get("kind") and a["kind"] != b["kind"]:
        same = 0.55  # a bird in front of a deer is rarely the same animal, but the finder does mix up the two at times
    return float((0.6 * v + 0.3 * near + 0.1 * ratio) * same * 0.9 ** (dt - 1))


def pairs(before: list[tuple[dict, int]], now: list[dict], least: float = LEAST) -> list[tuple[int, int]]:
    """before: (animal, how many pictures ago). Best one-to-one matches: (index in before, index in now)."""
    from scipy.optimize import linear_sum_assignment

    if not before or not now:
        return []
    m = np.array([[_like(a, d, dt) for d in now] for a, dt in before])
    return [(int(r), int(c)) for r, c in zip(*linear_sum_assignment(-m)) if m[r, c] >= least]


def tracks(frames: list[list[dict]], least: float = LEAST, cuts: set[int] = frozenset()) -> list[list[tuple[int, int]]]:
    """frames[i] = animals of frame i -> tracks, each a list of (frame, index in that frame). `cuts`: frames that begin
    a new scene; no animal is followed across them."""
    out: list[list[tuple[int, int]]] = []
    live: list[int] = []
    for i, now in enumerate(frames):
        live = [] if i in cuts else [t for t in live if i - out[t][-1][0] <= MAX_GAP]
        joined = set()
        for r, c in pairs([(frames[out[t][-1][0]][out[t][-1][1]], i - out[t][-1][0]) for t in live], now, least):
            out[live[r]].append((i, c))
            joined.add(c)
        for c in range(len(now)):
            if c not in joined:
                out.append([(i, c)])
                live.append(len(out) - 1)
    return out
