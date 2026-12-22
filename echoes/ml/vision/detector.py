"""Animal / person / vehicle detectors. Species never come from a detector: it only finds and separates animals and
people; species come from the BioCLIP-based recogniser applied to each crop.

* COCO: torchvision Faster R-CNN (MobileNetV3-Large FPN) pretrained on COCO. BSD-3 code, COCO weights, CPU-fast.
  Its animal classes are generic (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe).
* MegaDetector V6 (MDV6-apa-rtdetr-c, Microsoft AI for Good Lab): a camera-trap detector (animal / person /
  vehicle), RT-DETRv2 with a ResNet-18-vd backbone at 640x640. Model-zoo licence Apache-2.0, weights in Zenodo record
  15398270 (CC BY 4.0). ECHOES runs an ONNX export (scripts/export_megadetector.py) with ONNX Runtime, offline.

Which one runs: the detector the champion empty-frame model ("vision-activity") was fitted with, because that model's
detector threshold and its best-animal-score feature only mean something for that detector. Both are measured on the
same Caltech Camera Traps boxes (pipelines/camtrap.py).
"""
from __future__ import annotations

import json
import os
import threading

import numpy as np

from ...config import CKPT, MODELS

COCO_ANIMALS = {16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
                24: "zebra", 25: "giraffe"}
COCO_PERSON = {1: "person"}
COCO_VEHICLE = {2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
MD_NAME = "MDV6-apa-rtdetr-c"
MD_FILE = MODELS / "megadetector" / f"{MD_NAME}.onnx"
MD_CLASSES = {0: "animal", 1: "person", 2: "vehicle"}
DETECTORS = ("coco", "megadetector")

_active = {}


def active_name() -> str:
    """The detector the champion vision-activity model was fitted with (its card.json "detector"; models trained
    before the field existed used COCO). ECHOES_DETECTOR overrides it only when no such model is registered."""
    from .. import registry

    v = registry.champion("vision-activity")
    if not v:
        return os.environ.get("ECHOES_DETECTOR", "coco")
    if v not in _active:
        try:
            card = json.loads((CKPT / "vision-activity" / v / "card.json").read_text(encoding="utf8"))
        except (FileNotFoundError, ValueError):
            card = {}
        _active[v] = card.get("detector", "coco")
    return _active[v]


class Detector:
    """Shared detector instances by name; Detector.get() returns the active one."""
    _inst: dict = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, name: str | None = None):
        name = name or active_name()
        if name not in DETECTORS:
            raise ValueError(f"unknown detector {name!r}; choose one of {DETECTORS}")
        with cls._lock:
            if name not in cls._inst:
                cls._inst[name] = MegaDetector() if name == "megadetector" else CocoDetector()
            return cls._inst[name]


class CocoDetector:
    name = "coco"

    def __init__(self):
        os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
        import torch
        import torchvision

        self.torch = torch
        w = MODELS / "torch" / "hub" / "checkpoints" / "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
        if not w.exists():
            from ..audio.perch import ModelUnavailable

            raise ModelUnavailable(f"detector weights missing at {w}; run `make setup`")
        self.model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                                                                     box_score_thresh=0.05)
        self.model.load_state_dict(torch.load(w, map_location="cpu"))
        self.model.eval()
        self.version = "torchvision-fasterrcnn_mobilenet_v3_large_fpn-COCO_V1"

    def detect(self, im, min_score: float = 0.05) -> list[dict]:
        """Boxes [x, y, w, h] normalised to [0,1], with group animal / person / vehicle and the COCO label."""
        torch = self.torch
        a = torch.from_numpy(np.asarray(im.convert("RGB"), np.float32).transpose(2, 0, 1) / 255.0)
        with torch.inference_mode():
            r = self.model([a])[0]
        W, H = im.size
        out = []
        for b, l, s in zip(r["boxes"].numpy(), r["labels"].numpy(), r["scores"].numpy()):
            l = int(l)
            if s < min_score:
                continue
            group = "animal" if l in COCO_ANIMALS else "person" if l in COCO_PERSON else "vehicle" if l in COCO_VEHICLE else None
            if group is None:
                continue
            name = COCO_ANIMALS.get(l) or COCO_PERSON.get(l) or COCO_VEHICLE.get(l)
            x0, y0, x1, y1 = [float(v) for v in b]
            out.append(dict(bbox=[x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], group=group, label=name, score=float(s)))
        return out


class MegaDetector:
    """MegaDetector V6 (MDV6-apa-rtdetr-c) through ONNX Runtime. The ONNX graph holds the model and RT-DETR's
    post-processor: 300 (box, class, score) candidates in original-image pixels; no NMS is needed by design, the
    usual class-agnostic suppression (nms_groups) still runs afterwards."""
    name = "megadetector"
    SIZE = 640

    def __init__(self):
        if not MD_FILE.exists():
            from ..audio.perch import ModelUnavailable

            raise ModelUnavailable(f"MegaDetector ONNX missing at {MD_FILE}; run scripts/export_megadetector.py")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("ECHOES_TORCH_THREADS", max(1, (os.cpu_count() or 4) - 2)))
        self.sess = ort.InferenceSession(str(MD_FILE), so, providers=["CPUExecutionProvider"])
        card = MD_FILE.with_suffix(".json")
        sha = json.loads(card.read_text(encoding="utf8")).get("sha256", "")[:12] if card.exists() else "unknown"
        self.version = f"megadetector-v6-{MD_NAME}-onnx-{sha}"

    def detect(self, im, min_score: float = 0.05) -> list[dict]:
        """Boxes [x, y, w, h] normalised to [0,1], group animal / person / vehicle (MegaDetector's own classes)."""
        from PIL import Image

        rgb = im.convert("RGB")
        W, H = rgb.size
        x = np.asarray(rgb.resize((self.SIZE, self.SIZE), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
        labels, boxes, scores = self.sess.run(None, {"images": x, "orig_target_sizes": np.array([[W, H]], np.int64)})
        out = []
        for l, b, s in zip(labels[0], boxes[0], scores[0]):
            if s < min_score or int(l) not in MD_CLASSES:
                continue
            x0, y0, x1, y1 = [float(v) for v in b]
            x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if x1 <= x0 or y1 <= y0:
                continue
            g = MD_CLASSES[int(l)]
            out.append(dict(bbox=[x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], group=g, label=g, score=float(s)))
        return sorted(out, key=lambda d: -d["score"])


PEOPLE_BACKUP = ("person", "vehicle")


def detect_for_app(im, det=None) -> tuple[list[dict], str]:
    """The boxes the app uses, and a version string naming every finder that ran.

    Animals come from the active finder. When that is not COCO, COCO's person and vehicle boxes are added as well:
    MegaDetector gives lower person scores to small, distant people (a crowd beside a road), so on its own it would
    blur fewer faces than ECHOES did before. nms_groups keeps the higher-scored of two overlapping boxes, so a person
    either finder is sure about is blurred: blurring never gets weaker than with COCO alone."""
    det = det or Detector.get()
    found = list(det.detect(im))
    version = det.version
    if det.name != "coco":
        coco = Detector.get("coco")
        found += [d for d in coco.detect(im) if d["group"] in PEOPLE_BACKUP]
        version = f"{det.version}+people:{coco.version}"
    return nms_groups(found), version


def nms_groups(dets: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """Class-agnostic suppression within each group (COCO labels may double-count one animal as dog and cat)."""
    def iou(a, b):
        ax0, ay0, aw, ah = a
        bx0, by0, bw, bh = b
        ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
        iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
        inter = ix * iy
        return inter / (aw * ah + bw * bh - inter + 1e-9)

    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(not (k["group"] == d["group"] and iou(k["bbox"], d["bbox"]) > iou_thr) for k in keep):
            keep.append(d)
    return keep
