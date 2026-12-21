"""Animal / person / vehicle detector: torchvision Faster R-CNN (MobileNetV3-Large FPN) pretrained on COCO.

Chosen because it is legally usable (BSD-3 code, COCO weights), CPU-fast and offline. Its animal classes are generic
(bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe), so it is used to find and separate animals and
people, never to name species; species come from the BioCLIP-based recogniser applied to each crop. Its recall on
reptiles, amphibians and camouflaged camera-trap animals is limited and is measured on Caltech Camera Traps boxes.
MegaDetector would be the domain-specific choice; it is documented as a recommended upgrade (see BLOCKERS.md).
"""
from __future__ import annotations

import os
import threading

import numpy as np

from ...config import MODELS

COCO_ANIMALS = {16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
                24: "zebra", 25: "giraffe"}
COCO_PERSON = {1: "person"}
COCO_VEHICLE = {2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


class Detector:
    _inst = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "Detector":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Detector()
            return cls._inst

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
