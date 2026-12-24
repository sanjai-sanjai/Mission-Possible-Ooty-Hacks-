"""Every animal in a video: find, follow, name, count, and colour its outline.

Frames are not judged one by one. All frames are searched first, then each animal is followed from frame to frame
(follow.py), and only then named, from its clearest views together. So a blurred or half-hidden moment does not change
the name, and a herd does not need every animal classified in every frame.

What decides a name is unchanged: the same species model, the same known / unfamiliar / not sure policy and the same
thresholds as for a photo. Only the evidence is better, because several views of one animal are averaged first.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR
from . import colours
from .counting import label_regions, maybe_name
from .turns import turn
from .follow import MAX_GAP, borrowed, coats, look_of, new_scene, other_coat, tracks

VIEWS = 5          # clearest views of one animal that are named together
FAR = 0.9          # frames this many seconds apart (one a second comes out as 0.97 to 0.99): animals change places between them
VIEWS_FAR = 8      # the same for such frames
VIEWS_HELD = 16    # and when the name is held back, although some views show a species that is firmly named in the video
VIEWS_DOUBT = 9    # and when those views do not agree on the species
MOST_VIEWS = 80    # views named in one video; in a large herd each animal gets fewer (never under 3)
MOST_EACH = 160    # up to this many, every view is named when the frames are far apart: two animals through the longest video
CLOSE_ALWAYS = 40  # frames up to which every frame is also searched in enlarged pieces
BATCH = 8
MIN_SEEN = 2       # frames an animal must be seen in to be counted (one frame alone may be a flicker) ...
MOST_ONCE = 24     # ... unless it was found clearly and gets a firm name: a bird in flight is far away by the next frame
MIN_SEEN_WEAK = 2  # the same for weak finds, which also need the species model's support


def available() -> bool:
    from ..ml.vision import finder, segment

    return finder.available() and segment.available()


def _small(score) -> np.ndarray:
    """Outline scores as whole numbers from -127 to 127: a quarter of the memory, the edge stays where it was."""
    return np.clip(np.round(score * 12), -127, 127).astype(np.int8)


def judge(logits: np.ndarray, emb: np.ndarray, quality: dict) -> dict:
    """The decision for one animal from its (averaged) evidence: the same policy and thresholds as for a photo."""
    from ..agents.reasoning import top_k
    from ..ml.calibration import softmax
    from ..ml.vision.model import VisionModel
    from . import media

    o, vm = media.orchestrator(), VisionModel.get()
    P = softmax(logits[None], vm.T)[0]
    pc = o.visual.p_correct(dict(quality=quality), float(P.max()))
    d = o.novelty.score("image", logits, emb, vm.T, bio=None, p_correct=pc)[0]
    d.update(top=top_k(P, vm.labels), taxon_id=int(vm.labels.taxa[int(P.argmax())]), probs=P, logits=logits)
    return d


def _views(track, found, sizes, most: int = VIEWS) -> list[tuple[int, int]]:
    """The clearest views of one animal, spread over the time it was seen: large, sharply found, not cut by the edge."""
    def worth(p):
        d = found[p[0]][p[1]]
        x, y, w, h = d["bbox"]
        W, H = sizes[p[0]]
        cut = (x < 0.005) + (y < 0.005) + (x + w > 0.995) + (y + h > 0.995)
        return min(w * W, h * H) ** 0.5 * (0.5 + d["score"]) * (0.6 if cut else 1.0)

    if len(track) <= most:
        return list(track)
    parts = np.array_split(np.arange(len(track)), most)
    return [track[max(p, key=lambda i: worth(track[i]))] for p in parts]


def _looks(gap: float, lengths: list[int], frames: int) -> int:
    """How many views of each animal to name. gap: seconds between two frames, lengths: frames each animal was seen in."""
    if gap >= FAR and sum(lengths) <= MOST_EACH:
        return frames  # few animals, frames far apart: look at every one of them, since any may have changed places
    return int(np.clip(MOST_VIEWS // max(1, len(lengths)), 3, VIEWS_FAR if gap >= FAR else VIEWS))


def _telling(views: list, probs) -> list:
    """The views that count as evidence. A view that looks like nothing in particular (no species reaches 50%) says that
    the moment was unclear, not that the animal is another one. It is left out when most views are clear; when most are
    unclear, all count, so the animal stays "not sure"."""
    clear = [v for v in views if float(probs(v).max()) >= 0.5]
    return clear if len(clear) >= 2 and 2 * len(clear) > len(views) else list(views)


def _good_moments(says: list[dict], here: set[int]) -> list[int]:
    """says: the decision for each view on its own. An animal that hides its head most of the time shows itself well now and
    then. Which views do: at least two that are firm, that all give one name, and one that was also firmly given to another
    animal of this video. As in by_company, a view that is at least 90% sure of such a species is firm enough. A single firm
    view, or firm views that contradict each other, prove nothing."""
    from ..agents.orchestrator import SURE_BESIDE

    firm = [j for j, d in enumerate(says) if d["category"] == KNOWN or (d["taxon_id"] in here and (d["confidence"] or 0) >= SURE_BESIDE)]
    names = {says[j]["taxon_id"] for j in firm}
    return firm if len(firm) >= 2 and len(names) == 1 and names <= here else []


def _once_is_enough(d: dict, here: set[int]) -> bool:
    """An animal seen in one frame only, or found weakly in two, counts when it has a firm name, and when that species was
    also followed in this video or the species model has almost no doubt. Anything else may be a trick of the picture."""
    return d["category"] == KNOWN and (d["taxon_id"] in here or d["confidence"] >= 0.97)


def _surely_an_animal(d: dict, kind: str | None, seen: int) -> bool:
    """A find that was followed for three frames or more (or was found very clearly), and that both the finder and the species model (at least
    90% sure) take for a bird, or both for a mammal, is an animal. It is counted, although its name is held back."""
    from ..ml.vision.scene import broad_kind

    return (seen >= 3 and d["category"] == UNFAMILIAR and (d["confidence"] or 0) >= SHOWN and kind is not None
            and broad_kind(d["taxon_id"]) == kind)


TINY = 64          # pixels: at this size an animal is enlarged several times before the species model sees it


def tiny_maybe(d: dict, side: float, kind: str | None) -> dict | None:
    """A tiny bird always looks "unusual", so its name is held back even when the species model is sure. It then gets the
    label "Maybe <species>": shown and counted apart, never as that species. Larger animals stay "unfamiliar", and so do
    mammals: that both models say "mammal" is too little (a crouching ostrich was once "maybe a sloth bear")."""
    if kind != "bird" or d["category"] != UNFAMILIAR or (d["confidence"] or 0) < SHOWN or side >= TINY or not d.get("top"):
        return None
    return dict(taxon_id=d["taxon_id"], name=d["top"][0].get("common") or d["top"][0]["name"])


SMALLEST = 12      # pixels: anything smaller is a dot, and a stone is a dot too
SMALL_BIRD = dict(taxon_id=0, name="small bird", label="Small bird")


def is_small_bird(kinds: list, sides: list) -> bool:
    """Does the finder mostly see a bird here, too small for the species model but larger than a dot?"""
    return sum(k == "bird" for k in kinds) * 2 > len(kinds) and SMALLEST <= float(np.median(sides)) < TINY


def name_small_birds(birds: list[dict], T: float, labels) -> list[bool]:
    """Which small birds count, and what they are called. Both models must see a bird: the finder already did, and the species
    model's best guess has to be one too. Small birds seen together are most likely one flock, and what one of them hides
    another one shows, so for two or more their evidence is averaged. When it is at least 90% sure, each of them that does
    not clearly look like something else gets "Maybe <species>"; otherwise it is only called a small bird. Firm names stay."""
    from ..ml.calibration import softmax
    from ..ml.vision.scene import broad_kind

    together, flock = False, None
    if len(birds) > 1:
        p = softmax(np.mean([d["logits"] for d in birds], 0)[None], T)[0]
        k = int(p.argmax())
        together = broad_kind(labels.taxa[k]) == "bird"
        if together and p[k] >= SHOWN:
            flock = dict(taxon_id=int(labels.taxa[k]), name=str(labels.commons[k] or labels.names[k]))
    count = []
    for d in birds:
        count.append(bool(together or d["category"] == KNOWN or d.get("maybe") or broad_kind(d["taxon_id"]) == "bird"))
        if count[-1] and d["category"] != KNOWN and not d.get("maybe"):
            like = flock and (d["confidence"] < 0.5 or flock["taxon_id"] in [g["taxon_id"] for g in d["top"][:3]])
            d["maybe"] = dict(flock) if like else dict(SMALL_BIRD)
    return count


def _doubtful(p: list[np.ndarray]) -> bool:
    """Do the views of one animal give different names, or is one of them less than 90% sure?"""
    return len({int(x.argmax()) for x in p}) > 1 or min(float(x.max()) for x in p) < 0.9


SWAP = 3.0         # evidence (log of the odds, about 20 to 1) needed to say that a track changed from one species to another


SHOWN = 0.9        # certainty of at least one view on either side of such a change


def _change(p: np.ndarray, genus: np.ndarray) -> tuple[int, int, int] | None:
    """p: the species probabilities of each view of one track, in time order. Two animals that cross between two frames
    can swap their tracks; then the views before and after agree among themselves but not with each other. Returns
    (first view after the swap, species before, species after), or None. Both animals must have shown themselves clearly:
    an animal that bends down and looks like nothing in particular for a while is still the same one."""
    lp = np.log(np.clip(p, 0.01, 1.0))
    whole, best = lp.sum(0).max(), None
    for c in range(1, len(lp)):
        a, b = lp[:c].sum(0), lp[c:].sum(0)
        gain = a.max() + b.max() - whole
        clear = p[:c, a.argmax()].max() >= SHOWN and p[c:, b.argmax()].max() >= SHOWN
        if gain >= SWAP and clear and genus[a.argmax()] != genus[b.argmax()] and (best is None or gain > best[0]):
            best = (gain, c, int(a.argmax()), int(b.argmax()))
    return best[1:] if best else None


def _odd(p: np.ndarray, genus: np.ndarray) -> list[int]:
    """The views of one track that show, beyond doubt, another species than its other views together: for one frame the
    track was on a neighbour. The other views must be clear about theirs; views that are only doubtful are not odd."""
    lp = np.log(np.clip(p, 0.01, 1.0))
    out = []
    for i in range(len(p)) if len(p) > 2 else ():
        c, j = int((lp.sum(0) - lp[i]).argmax()), int(p[i].argmax())
        if p[i, j] >= SHOWN and p[i, c] <= 0.02 and np.delete(p[:, c], i).max() >= SHOWN and genus[c] != genus[j]:
            out.append(i)
    return out if 2 * len(out) < len(p) else []


def _strays(p: np.ndarray, genus: np.ndarray, beside: np.ndarray) -> list[list[int]]:
    """The views in which a track was on a neighbour, one group per species of neighbour. Once a track is known to jump
    (_odd), a view that does not look like its animal at all is a stray too when that animal is clearly found elsewhere in
    the same picture: a pair of legs, or a head turned away. beside[i]: per species, the most any other find of that picture
    looks like it."""
    odd = _odd(p, genus)
    if not odd:
        return []
    groups: dict = {}
    for i in odd:
        groups.setdefault(genus[int(p[i].argmax())], []).append(i)
    left = [i for i in range(len(p)) if i not in odd]
    c = int(np.log(np.clip(p[left], 0.01, 1.0)).sum(0).argmax())
    like = lambda i, g: float(p[i][genus == g].sum())
    more = [i for i in left if p[i, c] <= 0.02 and beside[i, c] >= SHOWN and max(like(i, g) for g in groups) > p[i, c]]
    if 2 * (len(odd) + len(more)) < len(p):
        for i in more:
            groups[max(groups, key=lambda g: like(i, g))].append(i)
    return [sorted(g) for g in groups.values()]


def _unswap(chains: list[list], views: list[list], look, probs, genus) -> tuple[list[list], list[list]]:
    """Cut every track at the frames where it jumped to another species. chains[n]: [(frame, find)], views[n]: those of
    them that were named; look(points) names more, probs(point) gives the answer for one."""
    done, todo = [], [(t, sorted(v)) for t, v in zip(chains, views)]
    while todo:
        open_, later = [], []
        for t, v in todo:
            c = _change(np.stack([probs(x) for x in v]), genus) if len(v) > 1 else None
            if c is None:
                done.append((t, v))
            else:
                at = {x: j for j, x in enumerate(t)}
                open_.append([t, v, at[v[c[0] - 1]], at[v[c[0]]], c[1], c[2]])
        while True:  # look between the last view before and the first view after, until they are neighbours
            mid = [(o, o[0][(o[2] + o[3]) // 2]) for o in open_ if o[3] - o[2] > 1]
            if not mid:
                break
            look([x for _, x in mid])
            for o, x in mid:
                o[1] = sorted(set(o[1]) | {x})
                j = (o[2] + o[3]) // 2
                if probs(x)[o[4]] >= probs(x)[o[5]]:
                    o[2] = j
                else:
                    o[3] = j
        for t, v, _, j, _, _ in open_:
            first = set(t[:j])
            later += [(t[:j], [x for x in v if x in first]), (t[j:], [x for x in v if x not in first])]
        todo = later
    apart, named_in = [], {}
    for _, v in done:
        for x in v:
            named_in.setdefault(x[0], []).append(x)
    for t, v in done:
        p = np.stack([probs(x) for x in v])
        beside = np.stack([np.max([np.zeros(p.shape[1])] + [probs(y) for y in named_in[x[0]] if y != x], 0) for x in v])
        strays = [[v[i] for i in g] for g in _strays(p, genus, beside)]
        away = {x for g in strays for x in g}
        apart += [([x for x in t if x not in away], [x for x in v if x not in away])] + [(g, list(g)) for g in strays]
    return [t for t, _ in apart], [v for _, v in apart]


def _owner(d: dict, kin: int, here: list[tuple[dict, int]]) -> int | None:
    """A weak find may be a piece of an animal it was found on ("of", see scene.py) and still have got into the track of its
    neighbour, whose name it then has. Returns the species of the animal it was found on when that is not its own name:
    if the find itself looks like that species, it is a piece of that animal. here: (find, species) of this picture."""
    if not d.get("weak") or d.get("of") is None:
        return None
    return next((k for a, k in here if a is d["of"] and k != kin), None)


def _no_second_chance(t: list[tuple[int, int]], frames: int, d: dict, counted: list[dict]) -> bool:
    """An animal must be seen twice to count, but one that walks in as the video ends cannot be: a clear find in the last
    picture counts, unless it is a part of an animal that is there anyway."""
    from ..ml.vision.scene import lies_on

    return frames >= MIN_SEEN and len(t) == 1 and t[0][0] == frames - 1 and not d["weak"] \
        and not lies_on(d.get("outline"), [a.get("outline") for a in counted if a is not d])


def _own_coat(chains: list[list], views: list[list], probs, coat) -> list[list]:
    """A name belongs to the animal that earned it. Two animals one in front of the other have nearly the same box, so a
    track can jump from one to the other and carry the name along. The finds of a track whose coat is quite another one than
    in the views that gave the name are taken out of it. Returns them as tracks of their own, to be named by themselves."""
    apart = []
    for n, t in enumerate(chains):
        clear = [(int(probs(p).argmax()), p) for p in views[n] if float(probs(p).max()) >= 0.5 and coat(p) is not None]
        if len(clear) < 2:
            continue
        says = [k for k, _ in clear]
        top = max(set(says), key=says.count)
        ref = np.median([coat(p) for k, p in clear if k == top], 0)
        stay = [p for p in t if not other_coat(coat(p), ref)]
        if len(stay) == len(t) or not set(stay) & set(views[n]):
            continue
        for p in sorted(set(t) - set(stay)):
            if apart and apart[-1][0] == n and p[0] - apart[-1][1][-1][0] <= MAX_GAP:
                apart[-1][1].append(p)
            else:
                apart.append((n, [p]))
        chains[n], views[n] = stay, [p for p in views[n] if p in set(stay)]
    return [t for _, t in apart]


LENT = "it touches a better seen animal of this name but has quite another colour: the name may be that of its neighbour"
STAYED = 0.6       # overlap of two boxes in neighbouring frames that shows an animal has stayed where it was


def _same_animal(named: list[dict], chains: list[list], box, cuts: set[int]) -> None:
    """An animal that stays in its place keeps the name from its clearer views, for example while it hides its face.
    Applies to a track without a firm name that directly continues (or leads to) a firmly named one, when that species is
    also one of its own three best guesses."""
    from ..ml.vision.scene import iou

    moved = True
    while moved:
        moved = False
        for n, t in enumerate(chains):
            if named[n]["category"] == KNOWN:
                continue
            for m, u in enumerate(chains):
                if named[m]["category"] != KNOWN or named[m]["taxon_id"] not in [g["taxon_id"] for g in named[n]["top"][:3]]:
                    continue
                a, b = (u[-1], t[0]) if u[-1][0] < t[0][0] else (t[-1], u[0])
                if b[0] - a[0] != 1 or b[0] in cuts or iou(box(a), box(b)) < STAYED:
                    continue
                named[n] = dict(named[m], reasons=["named from clearer views of the same animal, which stayed in its place; "
                                                   f"in these frames alone: {named[n]['reasons'][0]}"])
                moved = True
                break


def analyse(frames: list[dict], progress=lambda done, total, what: None) -> dict:
    """frames: dict(time_s, path, art) in time order, art = folder for that frame's pictures.
    Returns dict(results=[one per frame, shaped like media.analyze_image], keys=[what the outlined video needs])."""
    from ..agents.orchestrator import backs_up, by_company, no_surprises
    from ..agents.visual import privacy_policy
    from ..ml.calibration import softmax
    from ..ml.render import blur_regions
    from ..ml.vision.model import VisionModel
    from ..ml.vision.quality import load, quality_dict
    from ..ml.vision.scene import shows_past, crowded, cut, joined, part_of
    from . import media

    o = media.orchestrator()
    vm, pol = VisionModel.get(), privacy_policy()
    found, sizes, quality, tops, people, displays, looks = [], [], [], [], [], [], []
    act = None
    steps = len(frames) + max(1, len(frames) // 3)
    zoom_helped = 0
    for i, f in enumerate(frames):
        im = load(Path(f["path"]).read_bytes())
        # small animals are only found in the enlarged pieces: always look closer, but in a long video only where it helps
        zoom = 6 if len(frames) <= CLOSE_ALWAYS or i < 3 or i % 4 == 0 or zoom_helped > 0 else 0
        with turn():
            seen = o.visual.find(im, zoom=zoom)
        act = seen["activity"]
        for d in seen["animals"] + seen["maybes"]:
            d["weak"] = any(d is m for m in seen["maybes"])
        if zoom:
            zoom_helped = 3 if any(d.get("source") == "zoom" and d["bbox"][2] * d["bbox"][3] < 0.02 for d in seen["animals"] + seen["maybes"]) else zoom_helped - 1
        W, H = im.size
        found.append(seen["animals"] + seen["maybes"])
        coats(im, found[-1])
        sizes.append((W, H))
        quality.append(quality_dict(im))
        looks.append(look_of(im))
        tops.append(max([d["score"] for d in seen["detections"] if d["group"] == "animal"], default=0.0))
        hide = seen["people"] + ([d for d in seen["detections"] if d["group"] == "vehicle" and d["score"] >= pol["vehicle_min_score"]]
                                 if pol["blur_vehicles"] else [])
        people.append([d["bbox"] for d in hide])
        disp = blur_regions(im, [(b[0] * W, b[1] * H, (b[0] + b[2]) * W, (b[1] + b[3]) * H) for b in people[-1]], radius=pol["blur_radius"])
        disp.thumbnail((1600, 1600))
        Path(f["art"]).mkdir(parents=True, exist_ok=True)
        displays.append(Path(f["art"]) / "display.jpg")
        disp.save(displays[-1], quality=88)
        version = seen["version"]
        progress(i + 1, steps, "looking for animals")

    # ---- follow, then name every animal from its clearest views ----------------------------------------------------------
    times = [f["time_s"] for f in frames]
    gap = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    least = 1 if len(frames) < 3 or gap > 2.5 else MIN_SEEN  # frames far apart: an animal is rarely seen in two of them
    cuts = {i for i in range(1, len(looks)) if new_scene(looks[i - 1], looks[i])}
    ends = sorted({0, len(frames)} | cuts)
    alone = {i for a, b in zip(ends, ends[1:]) if b - a < MIN_SEEN for i in range(a, b)}  # scenes of one frame: nothing to compare with
    every = tracks(found, cuts=cuts)
    flicker = lambda t: len(t) < least and t[0][0] not in alone
    weak = lambda t: all(found[i][k]["weak"] for i, k in t)
    chains = [t for t in every if not flicker(t) and (len(t) >= MIN_SEEN_WEAK or not weak(t))]
    once = sorted((t for t in every if flicker(t) and not weak(t)), key=lambda t: -found[t[0][0]][t[0][1]]["score"])[:MOST_ONCE]
    chains += once
    most = _looks(gap, [len(t) for t in chains], len(frames))
    told: dict[tuple[int, int], tuple] = {}  # (frame, find) -> (scores per species, embedding)

    def look(points):
        """Let the species model look at these finds (a few at a time)."""
        batch, pieces = [], []

        def flush():
            if pieces:
                with turn():
                    out = vm.from_tokens(vm.tokens(pieces))
                for p, lg, e in zip(batch, out["logits"], out["emb"]):
                    told[p] = (lg, e / (np.linalg.norm(e) + 1e-9))
                batch.clear()
                pieces.clear()

        im, at = None, None
        points = sorted(set(points) - told.keys())
        for m, (i, k) in enumerate(points):
            if at != i:
                im, at = load(Path(frames[i]["path"]).read_bytes()), i
            pieces.append(cut(im, found[i][k], found[i]))
            batch.append((i, k))
            if len(pieces) >= BATCH:
                flush()
                progress(len(frames) + (m + 1) * (steps - len(frames)) / len(points), steps, "naming the animals")
        flush()

    views = [_views(t, found, sizes, most) for t in chains]
    look([p for v in views for p in v])
    for n, t in enumerate(chains):  # one confusing moment must not decide the name: look at such an animal more often
        if len(t) > len(views[n]) and _doubtful([softmax(told[p][0][None], vm.T)[0] for p in views[n]]):
            views[n] = sorted(set(views[n]) | set(_views(t, found, sizes, VIEWS_DOUBT)))
    look([p for v in views for p in v])
    chains, views = _unswap(chains, views, look, lambda p: softmax(told[p][0][None], vm.T)[0],
                            np.array([str(x).split(" ")[0] for x in vm.labels.names]))
    strays = _own_coat(chains, views, lambda p: softmax(told[p][0][None], vm.T)[0], lambda p: found[p[0]][p[1]].get("coat"))
    chains, views = chains + strays, views + [_views(t, found, sizes, most) for t in strays]
    look([p for v in views for p in v])
    named = []
    for n, t in enumerate(chains):
        q = [quality[i] for i, _ in views[n]]
        mid = {k: (float(np.median([v[k] for v in q])) if not isinstance(q[0][k], bool) else sum(v[k] for v in q) * 2 > len(q))
               for k in ("blur_laplacian_var", "brightness", "contrast", "low_light", "monochrome")}
        use = _telling(views[n], lambda p: softmax(told[p][0][None], vm.T)[0])
        named.append(judge(np.mean([told[p][0] for p in use], 0), np.mean([told[p][1] for p in use], 0), mid))
    _same_animal(named, chains, lambda p: found[p[0]][p[1]]["bbox"], cuts)
    mostly_weak = [sum(found[i][k]["weak"] for i, k in t) * 2 > len(t) for t in chains]
    no_surprises(named, [mostly_weak[n] and all(found[i][k]["weak"] and crowded(found[i][k], found[i]) for i, k in views[n])
                         for n in range(len(chains))])
    by_company(named)
    brief = lambda t: flicker(t) or (len(t) <= MIN_SEEN_WEAK and weak(t) and t[0][0] not in alone)
    here = {named[n]["taxon_id"] for n, t in enumerate(chains) if named[n]["category"] == KNOWN and not brief(t)}
    guess = lambda p: softmax(told[p][0][None], vm.T)[0]
    held = [n for n, t in enumerate(chains) if named[n]["category"] != KNOWN and len(t) >= 4 and not brief(t)
            and any(int(vm.labels.taxa[int(guess(p).argmax())]) in here and guess(p).max() >= 0.5 for p in views[n])]
    for n in sorted(held, key=lambda n: -len(chains[n]))[:4]:  # the head was down most of the time: is there a moment that shows it well?
        look(_views(chains[n], found, sizes, VIEWS_HELD))
        seen_at = [p for p in chains[n] if p in told]
        good = _good_moments([judge(told[p][0], told[p][1], quality[p[0]]) for p in seen_at], here)
        if good:
            best = judge(np.mean([told[seen_at[j]][0] for j in good], 0), np.mean([told[seen_at[j]][1] for j in good], 0), quality[seen_at[good[0]][0]])
            by_company([best] + [d for d in named if d["category"] == KNOWN])
            if best["category"] == KNOWN:
                named[n] = best
    kinds = [[found[i][k].get("kind") for i, k in t if found[i][k].get("kind")] for t in chains]
    sides = [[max(found[i][k]["bbox"][2] * sizes[i][0], found[i][k]["bbox"][3] * sizes[i][1]) for i, k in t] for t in chains]
    small = {n for n, t in enumerate(chains) if is_small_bird(kinds[n], sides[n])}
    followed = {n for n in small if len(chains[n]) >= MIN_SEEN}
    if len(followed) < 2:  # a bird found clearly but in one frame only counts when others like it were followed
        small = followed
    keep = []
    for n, t in enumerate(chains):
        strong = [found[i][k] for i, k in t if not found[i][k]["weak"]]
        kind = max(set(kinds[n]), key=kinds[n].count) if kinds[n] else None
        sure = _surely_an_animal(named[n], kind, 3 if any(d["score"] >= 0.6 for d in strong) else len(t))
        if sure:
            named[n]["maybe"] = tiny_maybe(named[n], float(np.median(sides[n])), kind)
        if brief(t) and not _once_is_enough(named[n], here) and not sure and not _no_second_chance(
                t, len(frames), found[t[0][0]][t[0][1]], [found[i][k] for m in keep for i, k in chains[m] if i == t[0][0]]):
            continue
        if len(strong) * 2 >= len(t) or backs_up(named[n], kind) or sure:
            keep.append(n)

    small = sorted(small)
    keep = sorted(set(keep) | {n for n, ok in zip(small, name_small_birds([named[n] for n in small], vm.T, vm.labels)) if ok})
    kin = lambda n: (named[n].get("maybe") or named[n])["taxon_id"]

    def empty(i):
        """The answer for a frame in which no animal was found: the picture as a whole, or "nothing here"."""
        with turn():
            out = vm.from_tokens(vm.tokens([load(Path(frames[i]["path"]).read_bytes())]))
        w = judge(out["logits"][0], out["emb"][0], quality[i])
        if act:
            bio = act["model"].predict_proba(np.r_[out["frozen"][0] / (np.linalg.norm(out["frozen"][0]) + 1e-9), tops[i]][None])[0, 1]
            if bio < float(act["threshold"]):
                w["category"] = NOISE
        return w

    # ---- one result per frame, in the same shape as for a photo ------------------------------------------------------------
    per = [[] for _ in frames]
    for n in keep:
        for i, k in chains[n]:
            per[i].append((n, k))
    owners = {}
    for i, here in enumerate(per):
        for n, k in here:
            owner = _owner(found[i][k], kin(n), [(found[i][j], kin(m)) for m, j in here])
            if owner is not None:
                owners[(i, k)] = owner
    look(owners)
    for i, here in enumerate(per):  # a weak find on an animal of the same species is a part of it
        per[i], pieces = [], {}
        for n, k in sorted(here, key=lambda x: (found[i][x[1]]["weak"], -found[i][x[1]]["score"])):
            d = found[i][k]
            same, others = ([found[i][j] for m, j in per[i] if (kin(m) == kin(n)) == alike] for alike in (True, False))
            its = (i, k) in owners and int(vm.labels.taxa[int(guess((i, k)).argmax())]) == owners[(i, k)]
            if d["weak"] and (its or part_of(d, same, others)):
                whole = next((a for a in same + others if a is d.get("of")), None) if its or any(a is d.get("of") for a in same) else \
                    next((a for a in same if any(shows_past(d, a, f) for f in others)), None)
                if whole is not None:
                    pieces.setdefault(id(whole), []).append(d)
                continue
            per[i].append((n, k))
        for _, k in per[i]:
            found[i][k] = joined(found[i][k], pieces.get(id(found[i][k]), []))
    ids = {kin(n) for n in keep if named[n]["category"] == KNOWN or named[n].get("maybe")} - {0}
    col = colours.assign(ids)
    results, keys = [], []
    worn = [(named[n]["taxon_id"], found[i][k]) for n in keep if named[n]["category"] == KNOWN for i, k in chains[n]]
    for i, f in enumerate(frames):
        animals, outlines = [], []
        lent = borrowed([found[i][k] for _, k in per[i]], [named[n]["taxon_id"] if named[n]["category"] == KNOWN else None for n, _ in per[i]], worn)
        for m, (n, k) in enumerate(per[i]):
            d, r = found[i][k], named[n]
            if m in lent:
                r = dict(r, category=AMBIGUOUS, reasons=[LENT] + list(r.get("reasons") or []))
            animals.append(media._region(dict(r, kind="animal_detection", bbox=d["bbox"], detector_label="animal",
                                              detector_score=d["score"])) | dict(track=n))
            outlines.append(d["outline"])
        counts = label_regions(animals, len(animals))
        for a in animals:
            a["colour"] = colours.of(a, col)
        counts["legend"] = colours.legend(counts, col)
        best = max((a for a in animals), key=lambda a: (a["category"] == KNOWN, a["confidence"]), default=None)
        if best is None:
            w = empty(i)
            best = media._region(dict(w, kind="whole_frame", bbox=[0, 0, 1, 1], detector_label=None, detector_score=None))
        boxes = None
        if animals:
            boxes = media.draw_animals(displays[i], animals, outlines, counts, Path(f["art"]) / "boxes.jpg")
        results.append(dict(status="completed", decision=best["category"], taxon_id=best["taxon_id"], species=best["species"],
                            common=best["common"], confidence=best["confidence"], best=best, animals=animals,
                            animal_count=len(animals), counts=counts, people_blurred=len(people[i]), display=str(displays[i]),
                            boxes=boxes or str(displays[i]), model=dict(vision=vm.version, detector=version)))
        keys.append(dict(time_s=f["time_s"], people=people[i], counts=counts, animals=[
            dict(track=a["track"], bbox=a["bbox"], colour=a["colour"], group=a["group"], taxon_id=a["taxon_id"],
                 name=a["common"] or a["species"] or (maybe_name(a["maybe"]) if a["maybe"] else None), score=_small(s)) for a, s in zip(animals, outlines)]))
    return dict(results=results, keys=keys, colours=col, animals_followed=len(keep))
