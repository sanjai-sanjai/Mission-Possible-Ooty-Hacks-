"""Agent 4: visual intelligence.

Safe decode (size limit, integrity check, EXIF orientation; GPS never kept from EXIF), measured quality (blur,
exposure, contrast, infrared/monochrome, noise), perceptual hash, detection of animals / people / vehicles, species
recognition on the whole frame and on every animal crop (multiple animals handled independently), BioCLIP-space
embeddings, the image biological-activity score (empty-frame detector) and a privacy-blurred display copy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import CKPT, CONFIGS
from ..ml.vision.quality import exif_summary, load, phash, quality_dict
from .base import Agent

MAX_CROPS = 24  # every detected animal (highest detector scores first, up to this many) is classified on its own crop
MAX_MAYBES = 12  # weaker finds that count only when the species model names an animal in them


PRIVACY_DEFAULTS = dict(person_min_score=0.6, blur_vehicles=False, vehicle_min_score=0.6, blur_radius=18)


def privacy_policy() -> dict:
    """What the display copy blurs (configs/privacy.json). Recognition always runs on the original image; only the copy
    shown in the dashboard, alerts and history is blurred. Missing keys fall back to PRIVACY_DEFAULTS."""
    d = dict(PRIVACY_DEFAULTS)
    try:
        d.update({k: v for k, v in json.loads((CONFIGS / "privacy.json").read_text(encoding="utf8")).items() if k in d})
    except FileNotFoundError:
        pass
    return d


def image_activity_model():
    """Registered empty-frame vs animal model (trained on Caltech Camera Traps, split by camera location)."""
    import joblib

    from ..ml import registry

    v = registry.champion("vision-activity")
    if not v:
        return None
    return joblib.load(CKPT / "vision-activity" / v / "model.joblib") | dict(version=v)


_quality_model: dict = {}  # the version in use, kept in memory: it is asked for every animal


class VisualAgent(Agent):
    name = "visual_intelligence"
    timeout_s = 240.0

    def version(self):
        from ..ml.vision.model import VisionModel

        return VisionModel.get().version

    def find(self, im, **limits) -> dict:
        """Every animal in the picture (certain ones and "maybes", each with its outline) and every person, before any
        species is named (the species model is asked only where one outline may hold two animals, see _apart). When the finder or the outline model is not installed, MegaDetector's boxes are used alone. limits: see scene.find."""
        from ..ml.vision import finder, scene, segment
        from ..ml.vision.detector import Detector, detect_for_app

        act = image_activity_model()
        thr = float(act["detector_threshold"]) if act else 0.5
        dets, version = detect_for_app(im, Detector.get())  # active finder for animals, plus COCO for people
        least = privacy_policy()["person_min_score"]
        people = [d for d in dets if d["group"] == "person" and d["score"] >= least]
        if not (finder.available() and segment.available()):
            return dict(activity=act, threshold=thr, detections=dets, version=version, people=people, maybes=[],
                        animals=[d for d in dets if d["group"] == "animal" and d["score"] >= thr])
        found = scene.find(im, dets, thr, **limits)  # limits: zoom, maybes, pairs
        self._apart(im, found)
        # blurring only ever grows: people the new finder sees are added to the ones found before
        people += [d for d in found["people"] if d.get("source") in ("d-fine", "zoom") and d["score"] >= least
                   and all(scene.iou(d["bbox"], p["bbox"]) < 0.7 for p in people)]
        for d in found["animals"] + found["maybes"]:
            d["word"] = d["label"]  # used only to follow an animal from picture to picture
            d["label"] = "animal"  # the finder's own word (antelope, wild bird ...) is not a species name
        return dict(activity=act, threshold=thr, detections=dets, people=people, animals=found["animals"], maybes=found["maybes"],
                    version=f"{version}+{finder.Finder.get().version}+{segment.Outliner.get().version}")

    @staticmethod
    def _apart(im, found: dict) -> None:
        """Where one animal stands in front of another, both can share one box. Replace it by its two halves when the
        species model firmly sees a different kind of animal in each (another genus, or another family)."""
        from ..ml.calibration import softmax
        from ..ml.vision.model import VisionModel
        from ..ml.vision.scene import cut, lies_on, two_species

        if not found.get("pairs"):
            return
        vm = VisionModel.get()
        ranks = [str(x).split(" ")[0] for x in vm.labels.names], vm.labels.family
        pieces = []
        for p in found["pairs"]:
            others = [d for d in found["animals"] if d is not p["animal"]]
            pieces += [cut(im, a, others + [b]) for a, b in (p["parts"], p["parts"][::-1])]
        P = softmax(vm.from_tokens(vm.tokens(pieces))["logits"], vm.T)
        for i, p in enumerate(found["pairs"]):
            if two_species(P[2 * i], P[2 * i + 1], *ranks):
                at = next(k for k, d in enumerate(found["animals"]) if d is p["animal"])
                found["animals"][at:at + 1] = p["parts"]
                # weak finds that show one of the two again
                found["maybes"] = [m for m in found["maybes"] if not lies_on(m.get("outline"), [d["outline"] for d in p["parts"]])]

    def analyze(self, path: str, artefacts: Path) -> dict:
        from ..services.turns import turn

        with turn():
            return self._analyze(path, artefacts)

    def _analyze(self, path: str, artefacts: Path) -> dict:
        from PIL import Image

        from ..ml.render import blur_regions, draw_boxes
        from ..ml.vision.model import VisionModel
        from ..ml.vision.scene import cut

        data = Path(path).read_bytes()
        raw = Image.open(path)
        exif = exif_summary(raw)
        im = load(data)
        q = quality_dict(im)
        ph = phash(im)
        vm = VisionModel.get()
        seen = self.find(im)
        act, det_thr, dets, det_version = seen["activity"], seen["threshold"], seen["detections"], seen["version"]
        all_animals, maybes = seen["animals"], seen["maybes"][:MAX_MAYBES]
        animals = all_animals[:MAX_CROPS]
        pol = privacy_policy()
        people = seen["people"]
        vehicles = [d for d in dets if d["group"] == "vehicle" and d["score"] >= 0.6]  # reported (artefact reasoning)
        blur_vehicles = [d for d in dets if d["group"] == "vehicle" and d["score"] >= pol["vehicle_min_score"]] \
            if pol["blur_vehicles"] else []  # whole vehicle blurred: no licence-plate detector is used
        W, H = im.size
        crops, regions = [im], [dict(kind="whole_frame", bbox=[0, 0, 1, 1], detector_score=None, detector_label=None)]
        for kind, group in (("animal_detection", animals), ("maybe_animal", maybes)):
            for d in group:
                if d.get("outline") is None and min(d["bbox"][2] * W, d["bbox"][3] * H) * 1.3 < 32:
                    continue
                crops.append(cut(im, d, all_animals + seen["maybes"]))
                regions.append(dict(kind=kind, bbox=d["bbox"], detector_score=d["score"], detector_label=d["label"],
                                    finder_kind=d.get("kind"), outline=d.get("outline"), find=d))
        tok = vm.tokens(crops)
        out = vm.from_tokens(tok)
        max_animal = max([d["score"] for d in dets if d["group"] == "animal"], default=0.0)
        bio = None
        if act:
            f = np.r_[out["frozen"][0] / (np.linalg.norm(out["frozen"][0]) + 1e-9), max_animal][None]
            bio = float(act["model"].predict_proba(f)[0, 1])
        artefacts.mkdir(parents=True, exist_ok=True)
        disp = blur_regions(im, [(d["bbox"][0] * W, d["bbox"][1] * H, (d["bbox"][0] + d["bbox"][2]) * W,
                                  (d["bbox"][1] + d["bbox"][3]) * H) for d in people + blur_vehicles], radius=pol["blur_radius"])
        disp.thumbnail((1600, 1600))
        disp_path = artefacts / "display.jpg"
        disp.save(disp_path, quality=88)
        boxes_path = draw_boxes(disp, [r for r in regions if r["kind"] == "animal_detection"], artefacts / "boxes.jpg")
        return dict(quality=q, exif=exif, phash=ph, width=W, height=H, detections=dets, animals=animals,
                    animal_count=len(all_animals), people=people,
                    vehicles=vehicles, regions=regions, logits=out["logits"], emb=out["emb"], frozen=out["frozen"],
                    hier=out["hier"], tokens=tok, biological_activity=bio, max_animal_score=max_animal,
                    detector_threshold=det_thr, bio_threshold=float(act["threshold"]) if act else None,
                    display=str(disp_path), boxes=boxes_path, labels=vm.labels, temperature=vm.T, version=vm.version,
                    detector_version=det_version, privacy=dict(people_blurred=len(people), vehicles_blurred=len(blur_vehicles),
                                                               person_min_score=pol["person_min_score"]))

    def explain(self, out: dict, region: int, cls: int, artefacts: Path) -> dict:
        from PIL import Image

        from ..ml.render import overlay_png
        from ..ml.vision.model import VisionModel

        vm = VisionModel.get()
        e = vm.explain(out["tokens"][region:region + 1], cls)
        base = Image.open(out["display"]).convert("RGB")
        r = out["regions"][region]
        if r["kind"] == "animal_detection":
            W, H = base.size
            x, y, w, h = r["bbox"]
            base = base.crop((int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)))
        # the model sees a centre crop of the shortest side: map the 16x16 grid onto that square
        w0, h0 = base.size
        s = min(w0, h0)
        sq = base.crop(((w0 - s) // 2, (h0 - s) // 2, (w0 - s) // 2 + s, (h0 - s) // 2 + s))
        e["heatmap"] = overlay_png(sq, np.array(e["patch_relevance"]), artefacts / f"heatmap_{region}.jpg")
        return e

    def p_correct(self, out: dict, conf: float) -> float | None:
        import joblib

        from ..ml import registry

        v = registry.champion("novelty")
        f = CKPT / "novelty" / str(v) / "image_quality.joblib"
        if not v or not f.exists():
            return None
        if _quality_model.get("version") != v:
            _quality_model.update(version=v, model=joblib.load(f))
        m = _quality_model["model"]
        q = out["quality"]
        x = [[np.log1p(max(q["blur_laplacian_var"], 0)), q["brightness"], q["contrast"], float(q["low_light"]),
              float(q["monochrome"]), conf]]
        return float(m["model"].predict_proba(np.array(x))[0, 1])
