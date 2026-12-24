"""Find and outline every animal in one picture, the small and half-hidden ones too. No species is decided here.

1. Two finders look at the whole picture: D-FINE (good with herds) and MegaDetector (good with camera-trap animals).
2. D-FINE looks again at enlarged pieces around the animals, because tiny animals vanish when a picture is shrunk.
3. MobileSAM outlines every box. The outlines show which boxes are only a part of an animal that is already there.
4. Where two boxes overlap, one outline often runs over both animals. MobileSAM is then asked again with hint points: "this
   spot is the animal, that spot is the other one" (pull_apart). For a box that was already dropped as "the same animal"
   this gives a pair: two halves that may be two animals. The caller takes them for two only when the species model firmly
   names two different ones (two_species), so the front and the back of one animal never become two.

A box scored STRONG or more is an animal. A weaker one is only a "maybe": it is returned separately, and the caller may
count it only when the species model names an animal of the same broad kind in it.
"""
from __future__ import annotations

import numpy as np

STRONG = 0.45
WEAK = 0.06
SAME = 0.6        # overlap (intersection over union) above which two boxes are the same thing
FAINT = 0.2       # a find weaker than this that lies on a clearly found animal of the same kind is a part of it (a hip, a leg)
PART = 0.6        # share of an outline inside another animal's outline above which it is a part of that animal
SURE = 0.8        # two finds this strong that the finder calls by different words are two animals, even one on top of the other
MIXED = 0.3       # share of an outline that it has in common with another one, above which the two are pulled apart
SPILL = 0.05      # the same for two animals that already count one by one: a neighbour's paw is worth a second look
CLEAN = 0.2       # the same after pulling apart: above it, it did not work
CLEAR = 0.75      # quality the outline model itself must give to both halves
MAX_PAIRS = 8     # boxes pulled apart in one picture, at most
MAX_TILES = 6
PLAIN = 24 / 640  # share of the picture from which the finder should also see a thing without enlarging it
REST = 0.25       # share of a weak find's outline that must be left when a clearly found animal is taken out of it
MIN_CELLS = 3     # an outline smaller than this many mask cells is not usable


def iou(a, b) -> float:
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy)


def inside(a, b) -> float:
    """Share of box a that lies in box b."""
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, ix) * max(0.0, iy) / (a[2] * a[3] + 1e-12)


def once(dets: list[dict], thr: float = SAME, both: float | None = None) -> list[dict]:
    """Every thing once. both: two boxes that are STRONG may overlap this much. They can be two animals that stand in
    front of each other; their outlines tell (see _no_parts)."""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["bbox"], k["bbox"]) <= (both if both and min(d["score"], k["score"]) >= STRONG else thr) for k in keep):
            keep.append(d)
    return keep


def lies_on(outline, others: list, share: float = 0.5) -> bool:
    """Does more than this share of an outline lie on the outlines of the others? Then a weak find of the same species
    is not one more animal."""
    others = [o > 0 for o in others if o is not None]
    if outline is None or not others:
        return False
    b = outline > 0
    return bool((b & np.any(others, axis=0)).sum() > share * max(1, b.sum()))


def tiles(W: int, H: int, found: list[dict], most: int = MAX_TILES) -> list[tuple[int, int, int, int]]:
    """Pieces of the picture to enlarge: around the animals already found (small animals keep near them, and it is where
    the ground is), else the whole picture in quarters. Empty when enlarging would gain nothing."""
    if found:
        x0, y0 = min(d["bbox"][0] for d in found) * W, min(d["bbox"][1] for d in found) * H
        x1, y1 = (max(d["bbox"][i] + d["bbox"][i + 2] for d in found) * v for i, v in ((0, W), (1, H)))
        pad = 0.06 * max(W, H)
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    side = max(min(x1 - x0, y1 - y0), 0.28 * max(W, H)) if found else 0.6 * max(W, H)
    if side > 0.62 * max(W, H):
        return []

    def starts(a, b, limit):
        if b - a <= side:
            return [min(max(0, (a + b - side) / 2), max(0, limit - side))]
        n = int(np.ceil((b - a - side) / (0.8 * side))) + 1
        return [a + i * (b - a - side) / (n - 1) for i in range(n)]

    out = [(int(x), int(y), int(min(W, x + side)), int(min(H, y + side))) for y in starts(y0, y1, H) for x in starts(x0, x1, W)]
    w, h = min(t[2] - t[0] for t in out), min(t[3] - t[1] for t in out)
    return [(x, y, x + w, y + h) for x, y, _, _ in out][:most]


def _zoom(finder, im, found, most) -> list[dict]:
    W, H = im.size
    ts = tiles(W, H, found, most)
    if not ts:
        return []
    out = []
    for (x0, y0, x1, y1), dets in zip(ts, finder.detect_many([im.crop(t) for t in ts], WEAK)):
        w, h = x1 - x0, y1 - y0
        for d in dets:
            bx, by, bw, bh = d["bbox"]
            cut = ((bx < 0.01 and x0 > 0) or (by < 0.01 and y0 > 0) or (bx + bw > 0.99 and x1 < W) or (by + bh > 0.99 and y1 < H))
            if cut or bw * bh > 0.5:  # cut off by the edge of the piece, or large enough to be seen without enlarging
                continue
            out.append(dict(d, bbox=[(x0 + bx * w) / W, (y0 + by * h) / H, bw * w / W, bh * h / H], source="zoom"))
    return out


def _only_enlarged(d: dict, whole: list[dict], md_dets: list[dict], md_threshold: float) -> bool:
    """Was it found in an enlarged piece only, although it is large enough to be seen in the whole picture, where neither the
    finder (not even faintly) nor MegaDetector sees anything? Every such find on camera-trap pictures was a stick or a log."""
    if d.get("source") != "zoom" or max(d["bbox"][2], d["bbox"][3]) < PLAIN:
        return False
    there = lambda o: o["group"] == "animal" and (iou(o["bbox"], d["bbox"]) > 0.3 or inside(d["bbox"], o["bbox"]) > 0.7)
    return not (any(o["score"] >= FAINT and there(o) for o in whole) or any(o["score"] >= md_threshold and there(o) for o in md_dets))


def find(im, md_dets: list[dict], md_threshold: float, zoom: int = MAX_TILES, maybes: int = 24, pairs: int = 2) -> dict:
    """md_dets: what MegaDetector (and COCO for people) found, from detector.detect_for_app.
    Returns animals (certain) and maybes, both with "outline" (raw mask scores) and boxes normalised to [0, 1], pairs
    (dict(animal=one of the animals, parts=[two finds]): it may be two animals, see two_species), and the picture the
    outline model has read."""
    from .finder import Finder
    from .segment import Outliner

    finder = Finder.get()
    W, H = im.size
    seen = whole = [dict(d, source="d-fine") for d in finder.detect(im, WEAK)]
    strong = [d for d in seen if d["group"] == "animal" and d["score"] >= STRONG]
    if zoom:
        seen = whole + _zoom(finder, im, strong, zoom)
    people = [d for d in seen if d["group"] == "person" and d["score"] >= 0.5] + \
             [d for d in md_dets if d["group"] == "person" and d["score"] >= 0.6]
    cand = once([d for d in seen if d["group"] == "animal"], both=0.9)
    strong = [d for d in cand if d["score"] >= STRONG and not _only_enlarged(d, whole, md_dets, md_threshold)]
    for d in md_dets:  # camera-trap animals D-FINE has no word for (snakes, lizards, civets ...)
        if d["group"] != "animal" or d["score"] < md_threshold:
            continue
        if any(iou(d["bbox"], s["bbox"]) > 0.4 for s in strong) or sum(inside(s["bbox"], d["bbox"]) > 0.7 for s in strong) >= 1:
            continue  # the same animal, or one box around animals that were found one by one
        strong.append(dict(d, source="megadetector", kind=None))
        cand = [c for c in cand if iou(c["bbox"], d["bbox"]) <= SAME]
    strong = [d for d in strong if not any(p["score"] > d["score"] and iou(p["bbox"], d["bbox"]) > 0.55 for p in people)]
    sure = {id(d) for d in strong}
    weak = [d for d in cand if id(d) not in sure and not any(iou(p["bbox"], d["bbox"]) > 0.4 for p in people)]
    weak = [d for d in weak if d["bbox"][2] * d["bbox"][3] < 0.6][:maybes]
    picture = None
    if strong or weak:
        picture = Outliner.get().look(im)
        px = [[d["bbox"][0] * W, d["bbox"][1] * H, (d["bbox"][0] + d["bbox"][2]) * W, (d["bbox"][1] + d["bbox"][3]) * H]
              for d in strong + weak]
        masks, quality = picture.boxes(px)
        for d, m, q in zip(strong + weak, masks, quality):
            d["outline"], d["outline_quality"] = m, float(q)
    animals, maybe = _no_parts(strong, weak)
    double = []
    if picture is not None:
        _untangle(picture, W, H, animals, maybe)
        _take_out(animals, maybe)
        _belongs(picture, W, H, animals, maybe, [d for d in seen if d["group"] == "animal" and d["score"] >= FAINT])
        if pairs:
            double = _double(im, picture, animals, [d for d in seen if d["group"] == "animal" and d["score"] >= FAINT], pairs)
    return dict(animals=animals, maybes=maybe, pairs=double, people=people, picture=picture)


def _deep(area: np.ndarray, most: int = 2) -> list[tuple[float, float]]:
    """The points of a true/false area that lie furthest from its edge, not close together. Empty when it is only a rim."""
    import cv2

    left, out = area.astype(np.uint8), []
    for _ in range(most):
        far = cv2.distanceTransform(np.pad(left, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(far.argmax()), far.shape)
        if far[y, x] < 1.5:
            break
        out.append((x + 0.5, y + 0.5))
        left = left.copy()
        cv2.circle(left, (int(x), int(y)), int(max(2, far[y, x] * 1.5)), 0, -1)
    return out


def pull_apart(picture, W: int, H: int, pairs: list[tuple]) -> list[tuple | None]:
    """pairs: (box a, outline a, box b, outline b) of two overlapping boxes whose outlines run into each other. The outline
    model is asked again for each box, with points on what only this box holds, and points on what only the other holds.
    Returns (outline a, quality a, outline b, quality b) per pair, or None where the two do not come apart."""
    gx, gy = W / picture.gw, H / picture.gh
    px = lambda b: [b[0] * W, b[1] * H, (b[0] + b[2]) * W, (b[1] + b[3]) * H]
    at = lambda pts: [(x * gx, y * gy) for x, y in pts]

    def cells(b, shape):
        x0, y0, x1, y1 = px(b)
        z = np.zeros(shape, bool)
        z[int(y0 / gy):int(np.ceil(y1 / gy)), int(x0 / gx):int(np.ceil(x1 / gx))] = True
        return z

    todo, out = [], [None] * len(pairs)
    for n, (ba, oa, bb, ob) in enumerate(pairs):
        a, b, both = cells(ba, oa.shape), cells(bb, ob.shape), (oa > 0) | (ob > 0)
        pa, pb = _deep(both & a & ~b), _deep(both & b & ~a)
        if pa or pb:
            todo.append([n, ba, bb, pa, pb])
    if not todo:
        return out

    def ask(rows):  # rows: (box, points on it, points on the other)
        return picture.hints([px(r[0]) for r in rows], [at(r[1]) for r in rows], [at(r[2]) for r in rows])

    m, q = ask([r for _, ba, bb, pa, pb in todo for r in ((ba, pa, pb), (bb, pb, pa))])
    again = []
    for i, (_, ba, bb, pa, pb) in enumerate(todo):  # once more: now it is known better where the other one is
        a, b = m[2 * i] > 0, m[2 * i + 1] > 0
        ya, yb = pa or _deep(a & ~b), pb or _deep(b & ~a)
        again += [(ba, ya, _deep(b & ~a) or pb), (bb, yb, _deep(a & ~b) or pa)]
    m, q = ask(again)
    for i, t in enumerate(todo):
        a, b = m[2 * i] > 0, m[2 * i + 1] > 0
        small = min(int(a.sum()), int(b.sum()))
        if small >= MIN_CELLS and (a & b).sum() <= CLEAN * small:
            out[t[0]] = (m[2 * i], float(q[2 * i]), m[2 * i + 1], float(q[2 * i + 1]))
    return out


def _shared(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max(1, min(a.sum(), b.sum())))


def _untangle(picture, W, H, animals, maybes) -> None:
    """Animals that already count one by one, but whose outlines run into each other, each get their own outline."""
    ds = animals + maybes
    todo = [(a, b) for i, a in enumerate(ds) for b in ds[i + 1:]
            if inside(a["bbox"], b["bbox"]) > 0.05 and _shared(a["outline"], b["outline"]) > SPILL]
    todo = sorted(todo, key=lambda t: -min(t[0]["score"], t[1]["score"]))[:MAX_PAIRS]
    done = set()
    for (a, b), r in zip(todo, pull_apart(picture, W, H, [(a["bbox"], a["outline"], b["bbox"], b["outline"]) for a, b in todo])):
        if r is None or min(r[1], r[3]) < CLEAR or id(a) in done or id(b) in done or _shared(r[0], r[2]) >= _shared(a["outline"], b["outline"]):
            continue
        for d, m, q in ((a, r[0], r[1]), (b, r[2], r[3])):
            d["outline"], d["outline_quality"] = m, q
            done.add(id(d))


def _take_out(animals: list[dict], maybes: list[dict]) -> None:
    """An animal that shows only behind another one is often outlined together with it, and is then named after the one in
    front. What a clearly found, smaller animal fills is taken out of a weak find: the rest is what only this find holds.
    If the rest gets the same name, the two were one animal after all ("of", see part_of)."""
    import cv2

    for m in maybes:
        all_ = rest = m["outline"] > 0
        front = [a for a in animals if (a["outline"] > 0).sum() < all_.sum() and (all_ & (a["outline"] > 0)).sum() > 0.7 * (a["outline"] > 0).sum()]
        for a in front:
            rest = rest & ~(a["outline"] > 0)
        if not front:
            continue
        rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # not the rim around the other one
        n, which, stats, _ = cv2.connectedComponentsWithStats(rest)
        rest = np.isin(which, [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= 0.1 * rest.sum()])
        if rest.sum() < max(MIN_CELLS, REST * all_.sum()):
            continue
        m["outline"] = np.where(rest, m["outline"], np.minimum(m["outline"], -1.0)).astype(np.float32)
        m["bbox"], m["of"] = _around(m["outline"], m["bbox"]), max(front, key=lambda a: a["score"])


def _belongs(picture, W, H, animals, maybes, boxes) -> None:
    """The back of an animal that shows behind another one comes as a weak find of its own. When one box of the finder, and
    one outline, hold it together with a clearly found animal, that animal is noted in "of": if both get the same name,
    they are one (see part_of)."""
    boxes, todo = once(boxes, thr=0.9), []
    for m in maybes:
        for a in animals:
            todo += [(m, a, c) for c in boxes if c["bbox"] != a["bbox"] and c["bbox"] != m["bbox"]
                     and inside(m["bbox"], c["bbox"]) > 0.85 and inside(a["bbox"], c["bbox"]) > 0.85][:2]
    todo = todo[:2 * MAX_PAIRS]
    if not todo:
        return
    masks, _ = picture.boxes([[c["bbox"][0] * W, c["bbox"][1] * H, (c["bbox"][0] + c["bbox"][2]) * W, (c["bbox"][1] + c["bbox"][3]) * H]
                              for _, _, c in todo])
    for (m, a, _), whole in zip(todo, masks):
        w, x, y = whole > 0, m["outline"] > 0, a["outline"] > 0
        if (w & x).sum() > 0.7 * x.sum() and (w & y).sum() > 0.7 * y.sum() and (w & (x | y)).sum() > 0.7 * w.sum():
            m["of"] = a


def part_of(d: dict, same: list[dict], others: list[dict] = ()) -> bool:
    """d: a weak find, same: the animals of its species in this picture, others: those of other species. Is it a part of one
    of the first?"""
    return any(d.get("of") is a for a in same) or lies_on(d.get("outline"), [a.get("outline") for a in same]) \
        or any(shows_past(d, a, f) for f in others for a in same)


def joined(a: dict, pieces: list[dict]) -> dict:
    """The animal with the pieces of it that were found on their own, for drawing: one box and one outline."""
    if not pieces:
        return a
    all_ = [a] + pieces
    x0, y0 = (min(d["bbox"][i] for d in all_) for i in (0, 1))
    x1, y1 = (max(d["bbox"][i] + d["bbox"][i + 2] for d in all_) for i in (0, 1))
    return dict(a, bbox=[x0, y0, x1 - x0, y1 - y0], outline=np.maximum.reduce([d["outline"] for d in all_ if d.get("outline") is not None]))


def shows_past(d: dict, a: dict, front: dict) -> bool:
    """Is d what still shows of animal a, below or on the far side of another animal that stands in front of it?"""
    if any(x.get("outline") is None for x in (d, a, front)) or max(inside(d["bbox"], x["bbox"]) for x in (front, a)) < 0.8 or \
            not 0.25 <= inside(a["bbox"], front["bbox"]) < 0.8:  # two birds before one elephant hide nothing of each other
        return False
    import cv2

    wide = cv2.dilate((front["outline"] > 0).astype(np.uint8), np.ones((5, 5))) > 0
    return bool((wide & (d["outline"] > 0)).any() and (wide & (a["outline"] > 0)).any())


def _double(im, picture, animals, boxes, most) -> list[dict]:
    """Animals that may be two, one in front of the other: another box of the finder, dropped because its outline was the
    same, comes apart from it. Best first: the two halves that differ most in colour."""
    W, H = im.size
    boxes = once(boxes, thr=0.9)
    todo = []
    for a in animals:
        if a.get("outline") is None or (a["outline"] > 0).sum() < 60:
            continue
        near = [d for d in boxes if 0.2 < iou(a["bbox"], d["bbox"]) < 0.9
                and not any(o is not a and iou(o["bbox"], d["bbox"]) > SAME for o in animals)][:3]
        todo += [(a, a, d) for d in near] + [(a, near[0], d) for d in near[1:] if iou(near[0]["bbox"], d["bbox"]) < 0.9]
    todo = sorted(todo, key=lambda t: -t[2]["score"])[:MAX_PAIRS]
    if not todo:
        return []
    new = {id(d): d for _, c, d in todo for d in (c, d)}
    own, _ = picture.boxes([[d["bbox"][0] * W, d["bbox"][1] * H, (d["bbox"][0] + d["bbox"][2]) * W, (d["bbox"][1] + d["bbox"][3]) * H]
                            for d in new.values()])
    own = {k: o for k, o in zip(new, own)}
    todo = [t for t in todo if _shared(own[id(t[1])], own[id(t[2])]) > MIXED]
    small = np.asarray(im.convert("RGB").resize((picture.gw, picture.gh)), np.float32)
    best = {}
    for (a, c, d), r in zip(todo, pull_apart(picture, W, H, [(c["bbox"], own[id(c)], d["bbox"], own[id(d)]) for _, c, d in todo])):
        if r is None or min(r[1], r[3]) < CLEAR:
            continue
        x, y = r[0] > 0, r[2] > 0
        whole = a["outline"] > 0
        if (whole & (x | y)).sum() < 0.6 * whole.sum():
            continue  # something else than this animal
        if min(x.sum(), y.sum()) < max(30, 0.12 * (x | y).sum()) or \
                any(_shared(m, o["outline"]) > 0.5 for m in (r[0], r[2]) for o in animals if o is not a and o.get("outline") is not None):
            continue  # one half is a speck, or it is an animal that has been found already
        differ = float(np.abs(small[x].mean(0) - small[y].mean(0)).sum() + np.abs(small[x].std(0) - small[y].std(0)).sum())
        if id(a) not in best or differ > best[id(a)]["differ"]:
            parts = [dict(b, outline=m, outline_quality=q, bbox=_around(m, b["bbox"]), score=min(a["score"], max(b["score"], STRONG)))
                     for b, m, q in ((c, r[0], r[1]), (d, r[2], r[3]))]
            best[id(a)] = dict(animal=a, parts=parts, differ=differ)
    return sorted(best.values(), key=lambda p: -p["differ"])[:most]


def _around(outline, box) -> list:
    """The box that just holds an outline (the finder's own box where the outline is empty)."""
    ys, xs = np.nonzero(outline > 0)
    if not len(xs):
        return list(box)
    h, w = outline.shape
    return [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1 - xs.min()) / w), float((ys.max() + 1 - ys.min()) / h)]


def crowded(d: dict, others: list[dict], share: float = 0.05) -> bool:
    """Do neighbours reach into the space of this animal? Then its outline may hold a piece of them, and what is left of it
    may look like something else: brown antelope and striped zebra in one outline look like a tiger."""
    if d.get("outline") is None:
        return False
    gh, gw = d["outline"].shape
    x, y, w, h = _wider(d["bbox"])
    part = np.s_[max(0, int(y * gh)):int(np.ceil((y + h) * gh)), max(0, int(x * gw)):int(np.ceil((x + w) * gw))]
    near = np.zeros((gh, gw), bool)
    for o in others:
        if o is not d and o.get("outline") is not None:
            near |= o["outline"] > 0
    return bool(near[part].mean() > share)


def two_species(p, q, *ranks, least: float = 0.8) -> bool:
    """p, q: the species probabilities of the two halves. ranks: the genus of every species, its family ... Two animals only
    when, at one of these ranks, both halves are firmly placed, and differently. Leopard or cheetah may be an open question:
    a cat it is, and so not the antelope in front of it."""
    for rank in ranks:
        names, at = np.unique(np.asarray(rank, dtype=str), return_inverse=True)
        a, b = np.bincount(at, p, len(names)), np.bincount(at, q, len(names))
        if a.max() >= least and b.max() >= least and a.argmax() != b.argmax():
            return True
    return False


def _no_parts(strong: list[dict], weak: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop boxes that show only a part of an animal that has its own box. A bird standing on or in front of a larger
    animal is not a part of it, so "maybes" of another kind stay (the species model decides about them)."""
    animals, bits = [], []
    for d in sorted(strong, key=lambda d: -d["score"]):
        b = d["outline"] > 0
        if any(iou(d["bbox"], a["bbox"]) > SAME and (b & o).sum() > 0.35 * max(1, min(b.sum(), o.sum())) for a, o in zip(animals, bits)):
            continue  # nearly the same box and no outline of its own: found twice
        apart = [i for i, a in enumerate(animals) if _two_animals(d, a) and _twin(b, [a], [bits[i]], 0.8) is not None]
        rest = [i for i in range(len(animals)) if i not in apart]
        twin = _twin(b, animals, [bits[i] if i in rest else np.zeros_like(b) for i in range(len(animals))], 0.8)
        if twin is None:
            for i in apart:  # a dog asleep on a cow: the place where they overlap belongs to the smaller one
                if b.sum() <= bits[i].sum():
                    bits[i] = bits[i] & ~b
                    animals[i]["outline"] = np.where(b, -10.0, animals[i]["outline"]).astype(np.float32)
                else:
                    b = b & ~bits[i]
                    d["outline"] = np.where(bits[i], -10.0, d["outline"]).astype(np.float32)
        if twin is not None:
            # Two animals that touch can come back as one outline. When neither box holds the other, the second animal
            # keeps what the first one has not taken; otherwise it is the same animal, or a part of it.
            o = animals[twin]["bbox"]
            left = b & ~bits[twin]
            if max(inside(d["bbox"], o), inside(o, d["bbox"])) > 0.85 or left.sum() < max(0.35 * b.sum(), 0.2 * _cells(d, b)):
                continue
            if _twin(left, animals, bits, 0.5) is not None:
                continue
            d["outline"], b = np.where(left, d["outline"], -10.0).astype(np.float32), left
        animals.append(d)
        bits.append(b)
    taken = [(a, b) for a, b in zip(animals, bits) if b.any()]
    keep = []
    for d in sorted(weak, key=lambda d: -d["score"]):
        b = d["outline"] > 0
        n = int(b.sum())
        if n < MIN_CELLS:
            continue
        if d["score"] < FAINT and any(a.get("label") == d.get("label") and inside(d["bbox"], _wider(a["bbox"])) > 0.5 for a in animals):
            continue
        over = [(a, (b & o).sum() / n) for a, o in taken]
        if any(v > PART and (a.get("kind") == d.get("kind") or a.get("kind") is None) for a, v in over):
            continue
        same = sum(v for a, v in over if a.get("kind") == d.get("kind"))
        if same > PART or any((b & (k["outline"] > 0)).sum() / min(n, int((k["outline"] > 0).sum())) > 0.8 for k in keep):
            continue
        keep.append(d)
    return animals, keep


def _two_animals(a, b) -> bool:
    """Does the finder call these two boxes, both beyond doubt, by different words? (Its words are not used as names.)"""
    return bool(a.get("kind") and b.get("kind") and a.get("label") != b.get("label")
                and min(a["score"], b["score"]) >= SURE and iou(a["bbox"], b["bbox"]) <= SAME)


def _wider(b, by: float = 0.1) -> list:
    return [b[0] - by * b[2], b[1] - by * b[3], b[2] * (1 + 2 * by), b[3] * (1 + 2 * by)]


def _cells(d, b) -> float:
    return d["bbox"][2] * d["bbox"][3] * b.size


def _twin(b, animals, bits, share) -> int | None:
    """Index of an animal whose outline is (nearly) the same area as b, or that contains b, or that b contains."""
    n = int(b.sum())
    if n < MIN_CELLS:
        return None
    for i, o in enumerate(bits):
        m = int(o.sum())
        if m >= MIN_CELLS and (b & o).sum() / min(n, m) > share:
            return i
    return None


RIM = 0.03
ROOMS = (0.5, 0.3, 0.15)  # room around an animal, as a share of its size: the most that shows little of its neighbours


def cut(im, d: dict, others: list[dict] = (), least: int = 64):
    """The piece of the picture that shows one animal. The species model looks only at the middle square of what it is
    given, so the piece is square, with room around the animal: a tight, wide piece would lose its head and tail.
    Neighbours that reach into the piece are painted over in the colour of the ground, so the species model judges this
    animal and not the one next to it. Where they would fill much of the piece there is less room, because even a painted
    neighbour still shows its shape."""
    for room in ROOMS:
        piece, painted = _piece(im, d, others, room, least)
        if painted <= 0.2:
            break
    return piece


def _piece(im, d, others, room, least):
    import cv2
    from PIL import Image

    W, H = im.size
    x, y, w, h = d["bbox"]
    side = max(max(w * W, h * H) * (1 + 2 * room), least)
    if side > min(W, H):  # not that much room in the picture: as much as there is, but never less than the animal itself
        side = max(min(W, H), max(w * W, h * H) * 1.1)

    def span(middle, limit):
        a = min(max(0.0, middle - side / 2), max(0.0, limit - side))  # moved inwards at the edge of the picture
        return int(a), int(min(limit, a + side))

    (x0, x1), (y0, y1) = span((x + w / 2) * W, W), span((y + h / 2) * H, H)
    piece = im.crop((x0, y0, max(x1, x0 + 2), max(y1, y0 + 2)))
    near = [o for o in others if o is not d and o.get("outline") is not None and inside(o["bbox"], [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]) > 0]
    if d.get("outline") is None or not near:
        return piece, 0.0
    gh, gw = d["outline"].shape
    grid = (x0 * gw / W, y0 * gh / H, x1 * gw / W, y1 * gh / H)

    def part(score):
        m = Image.fromarray(score.astype(np.float32)).crop((int(np.floor(grid[0])), int(np.floor(grid[1])),
                                                            int(np.ceil(grid[2])), int(np.ceil(grid[3]))))
        return np.asarray(m.resize(piece.size, Image.BILINEAR)) > 0

    mine = part(d["outline"])
    away = np.zeros_like(mine)
    for o in near:
        away |= part(o["outline"])
    if (away & ~mine).mean() < 0.02:
        return piece, 0.0
    k = max(1, round(RIM * max(piece.size)))  # a little wider: outlines leave a rim of the neighbour's fur, which tells its name
    away = cv2.dilate(away.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    away &= ~mine
    a = np.asarray(piece).copy()
    ground = a[~(mine | away)]
    a[away] = np.median(ground, 0) if len(ground) > 20 else (124, 124, 116)
    return Image.fromarray(a), float(away.mean())


def broad_kind(taxon_id) -> str | None:
    """"bird" or "mammal" for a species, from its place in the tree of life."""
    from ..datasets import taxonomy as tx

    return {"Aves": "bird", "Mammalia": "mammal"}.get(tx.lineage(int(taxon_id)).get("class"))
