"""The animals in front of a live camera, remembered from one picture to the next.

Finding animals takes the same time however many there are; naming them takes about half a second each. So a camera
remembers what it has already looked at: an animal that is still there keeps its evidence, and only new animals (and
those seen just once or twice) are named in each picture. The name comes from the average of its views, with the same
species model, policy and thresholds as for a photo. An animal that has not been looked at yet is counted as "not sure".
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from ..ml.calibration import softmax
from ..ml.decision import AMBIGUOUS, KNOWN, NOISE
from ..ml.vision.scene import iou
from .follow import MAX_GAP, borrowed, coats, look_of, new_scene, other_coat, pairs
from .turns import turn
from .video_animals import STAYED

NAMED_AT_ONCE = 6   # animals looked at closely in one picture
MAYBES_AT_ONCE = 3  # of these, at most this many weak finds
AGAIN = 3           # animals looked at again when none is new: those seen least, then those looked at longest ago
VIEWS = 4           # views the evidence is averaged over; a newer one counts for a quarter
FORGET_S = 45.0     # after a pause this long everything is new

_eyes: dict[str, "Eye"] = {}
_lock = threading.Lock()


def eye(camera: str | None) -> "Eye":
    """The memory of one camera (its name; the camera of this computer has none)."""
    with _lock:
        now = time.monotonic()
        for k in [k for k, e in _eyes.items() if now - e.at > 600]:
            del _eyes[k]
        return _eyes.setdefault(str(camera or "")[:80], Eye())


class Eye:
    def __init__(self):
        self.at, self.n, self.zoom, self.known = time.monotonic(), 0, 0, []
        self.view = None

    def remember(self, found: list[dict], view=None) -> None:
        """Give every animal of this picture the evidence of the one it continues, if there is one. `view`: what the
        picture looks like as a whole; when that changes suddenly, nothing is continued."""
        now = time.monotonic()
        if now - self.at > FORGET_S or (view is not None and self.view is not None and new_scene(self.view, view)):
            self.known = []
        self.view = view
        self.at, self.n = now, self.n + 1
        self.known = [k for k in self.known if self.n - k["seen"] <= MAX_GAP]
        for d in found:
            d.update(seen=self.n, views=0, times=1, logits=None, emb=None, looked=0, clear=False, kinds=[d.get("kind")])
        for r, c in pairs([(k, self.n - k["seen"]) for k in self.known], found):
            k = self.known[r]
            if other_coat(k.get("coat"), found[c].get("coat")):
                continue  # another animal stands there now: it does not get the name of the first one
            found[c].update(views=k["views"], times=k["times"] + 1, kinds=(k["kinds"] + found[c]["kinds"])[-8:], logits=k["logits"], emb=k["emb"], say=k.get("say"), looked=k["looked"], clear=k["clear"],
                            stayed=iou(k["bbox"], found[c]["bbox"]) >= STAYED)
            k["seen"] = -99  # replaced by the new find
        self.known = [k for k in self.known if k["seen"] > 0] + found

    @staticmethod
    def choose(found: list[dict]) -> list[dict]:
        """Which animals to look at closely now: those never named first, the clearly found and large ones before the rest."""
        size = lambda d: d["bbox"][2] * d["bbox"][3]
        sure = sorted((d for d in found if not d["weak"]), key=lambda d: (min(d["views"], VIEWS), d["looked"], -size(d)))
        # a weak find that was there before is more likely an animal than one that has just flickered up
        weak = sorted((d for d in found if d["weak"] and d["views"] < 2), key=lambda d: (d["views"], -d["times"], -d["score"]))
        fresh = [d for d in sure if d["views"] == 0]
        again = [d for d in sure if d["views"] > 0]
        return (fresh[:NAMED_AT_ONCE - 1] + weak[:MAYBES_AT_ONCE] + fresh[NAMED_AT_ONCE - 1:] + again)[:NAMED_AT_ONCE if fresh else AGAIN]


def add_view(d: dict, logits: np.ndarray, emb: np.ndarray, genus: np.ndarray, T: float) -> int:
    """Add one new view to the evidence of an animal. Returns how many earlier views still count: none when this view shows,
    beyond doubt, another species than the earlier ones. Pictures are seconds apart, so another animal can stand where the
    first one stood, even in exactly the same place. A weak find may be no animal at all, only the grass where one stood: it
    keeps a name only when that species is one of the three best guesses of its own new view."""
    from .video_animals import _change

    emb = emb / (np.linalg.norm(emb) + 1e-9)
    n = min(d["views"], VIEWS - 1)
    if n and _change(softmax(np.stack([d["logits"], logits]), T), genus) is not None:
        n = 0
    if n and d.get("weak") and int(d["logits"].argmax()) not in np.argsort(logits)[-3:]:
        n = 0
    d["logits"] = logits if n == 0 else (d["logits"] * n + logits) / (n + 1)
    d["emb"] = emb if n == 0 else (d["emb"] * n + emb) / (n + 1)
    d["views"] = n + 1
    return n


def look(path, artefacts, camera: str | None = None) -> dict:
    """See _look. A live picture goes before the analysis of recordings and uploads."""
    with turn(live=True):
        return _look(path, artefacts, camera)


def _look(path, artefacts, camera: str | None = None) -> dict:
    """One camera picture -> the same answer as media.analyze_image, with the outlines as shapes for the browser."""
    from ..agents.orchestrator import backs_up, by_company, no_surprises
    from ..agents.visual import privacy_policy
    from ..ml.paint import polygons
    from ..ml.render import blur_regions
    from ..ml.vision.model import VisionModel
    from ..ml.vision.quality import load, quality_dict
    from ..ml.vision.scene import crowded, cut, part_of
    from . import media
    from .video_animals import LENT, MIN_SEEN, _surely_an_animal, is_small_bird, judge, name_small_birds, tiny_maybe

    t0 = time.time()
    e, o, vm, pol = eye(camera), media.orchestrator(), VisionModel.get(), privacy_policy()
    im = load(Path(path).read_bytes())
    W, H = im.size
    zoom = e.zoom >= 0 or e.n % 3 == 0  # looking closer costs a second: often only while it finds something
    seen = o.visual.find(im, zoom=6 if zoom else 0, maybes=10, pairs=1)
    for d in seen["animals"] + seen["maybes"]:
        d["weak"] = any(d is m for m in seen["maybes"])
    found = seen["animals"] + seen["maybes"]
    if zoom:
        e.zoom = 1 if any(d.get("source") == "zoom" for d in found) else e.zoom - 1
    coats(im, found)
    e.remember(found, look_of(im))
    q = quality_dict(im)
    now = e.choose(found)
    if now:
        out = vm.from_tokens(vm.tokens([cut(im, d, seen["animals"] + seen["maybes"]) for d in now]))
        genus = np.array([str(x).split(" ")[0] for x in vm.labels.names])
        for d, lg, em in zip(now, out["logits"], out["emb"]):
            n = add_view(d, lg, em, genus, vm.T)
            d["looked"] = e.n
            d["clear"] = bool(n and d["clear"]) or not (d["weak"] and crowded(d, found))
            new, old = judge(d["logits"], d["emb"], q), d.get("say")
            # an animal that stays in its place keeps a firm name while its new views (face hidden, turned away) are unclear
            keep = n and d.get("stayed") and old and old["category"] == KNOWN and new["category"] != KNOWN and \
                old["taxon_id"] in [g["taxon_id"] for g in new["top"][:3]]
            d["say"] = old if keep else new
    side = lambda d: max(d["bbox"][2] * W, d["bbox"][3] * H)
    animals, outlines, counted = [], [], []
    said = {id(d): dict(d["say"]) for d in found if d.get("say")}  # copies: company may change from picture to picture
    asked = [d for d in found if id(d) in said]
    no_surprises([said[id(d)] for d in asked], [not d["clear"] for d in asked])
    by_company(list(said.values()))
    lent = borrowed(asked, [said[id(d)]["taxon_id"] if said[id(d)]["category"] == KNOWN else None for d in asked])
    lent = {id(asked[i]) for i in lent}
    birds = [d for d in found if id(d) in said and d["times"] >= MIN_SEEN and is_small_bird([k for k in d["kinds"] if k], [side(d)])]
    birds = {id(d) for d, ok in zip(birds, name_small_birds([said[id(d)] for d in birds], vm.T, vm.labels)) if ok}
    kin = lambda r: (r.get("maybe") or r)["taxon_id"]
    for d in sorted(found, key=lambda d: d["weak"]):
        say = said.get(id(d))
        sure = say is not None and _surely_an_animal(say, d.get("kind"), 3 if d["score"] >= 0.6 else d["times"])
        if sure and not say.get("maybe"):
            say["maybe"] = tiny_maybe(say, side(d), d.get("kind"))
        if d["weak"] and (say is None or not (backs_up(say, d.get("kind")) or sure or id(d) in birds)
                          or part_of(d, *([f for a, f in zip(animals, counted) if (kin(a) == kin(say)) == alike] for alike in (True, False)))):
            continue
        if id(d) in lent:
            say = dict(say, category=AMBIGUOUS, reasons=[LENT] + list(say.get("reasons") or []))
        r = dict(say or dict(category=AMBIGUOUS, confidence=None, top=[], reasons=["found, and looked at more closely in the next picture"]),
                 kind="animal_detection", bbox=d["bbox"], detector_label="animal", detector_score=d["score"])
        animals.append(media._region(r))
        outlines.append(d.get("outline"))
        counted.append(d)
    counts, _ = media.finish_animals(animals, len(animals), media._on_screen)
    for a, s in zip(animals, outlines):
        a["shape"] = polygons(s) if s is not None else None
    if animals:
        best = max(animals, key=lambda a: (a["category"] == KNOWN, a["confidence"] or 0))
    else:
        out = vm.from_tokens(vm.tokens([im]))
        w = judge(out["logits"][0], out["emb"][0], q)
        act = seen["activity"]
        if act:
            top = max([d["score"] for d in seen["detections"] if d["group"] == "animal"], default=0.0)
            f = np.r_[out["frozen"][0] / (np.linalg.norm(out["frozen"][0]) + 1e-9), top][None]
            if act["model"].predict_proba(f)[0, 1] < float(act["threshold"]):
                w["category"] = NOISE
        best = media._region(dict(w, kind="whole_frame", bbox=[0, 0, 1, 1], detector_label=None, detector_score=None))
    hide = seen["people"] + ([d for d in seen["detections"] if d["group"] == "vehicle" and d["score"] >= pol["vehicle_min_score"]]
                             if pol["blur_vehicles"] else [])
    disp = blur_regions(im, [(d["bbox"][0] * W, d["bbox"][1] * H, (d["bbox"][0] + d["bbox"][2]) * W, (d["bbox"][1] + d["bbox"][3]) * H)
                             for d in hide], radius=pol["blur_radius"])
    Path(artefacts).mkdir(parents=True, exist_ok=True)
    disp.save(Path(artefacts) / "display.jpg", quality=88)
    return dict(status="completed", decision=best["category"], taxon_id=best["taxon_id"], species=best["species"], common=best["common"],
                confidence=best["confidence"], best=best, animals=animals, animal_count=len(animals), counts=counts,
                people_blurred=len(hide), display=str(Path(artefacts) / "display.jpg"), boxes=None,
                model=dict(vision=vm.version, detector=seen["version"]), latency_ms=round((time.time() - t0) * 1000))
