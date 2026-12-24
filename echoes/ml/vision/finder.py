"""The everyday animal finder: D-FINE-L trained on Objects365 (Peng et al. 2024, Apache-2.0), run as ONNX, offline.

Why a second finder next to MegaDetector: MegaDetector is made for camera traps (one or two animals, close by). In a
herd it draws one box around several animals and misses the small ones. D-FINE separates animals that touch or overlap
and finds small ones. It is a finder only: its own words ("antelope", "deer", "giraffe") are never shown as a species;
the name always comes from the species model looking at the crop.

A tiny or blurred animal gets a low score here. Such weak boxes are not thrown away and not trusted either: they are
marked, and count only when the species model names an animal of the same broad kind in them (services/scene.py).
"""
from __future__ import annotations

import threading

import numpy as np

from ...config import MODELS

FILE = MODELS / "dfine" / "dfine_l_obj365.onnx"
SHA256 = "cd0dfa92a2e0e2ab3d4a7c2e6252ebc094aa77b67f2f9dc1a010dd350a9a2f3e"
URL = ("https://huggingface.co/onnx-community/dfine_l_obj365-ONNX/resolve/"
       "32323e9a0c74b22803a2ad5b315a8fed61801e6a/onnx/model.onnx")
PERSON = 1
BIRDS = {57: "wild bird", 137: "duck", 165: "pigeon", 222: "chicken", 242: "goose", 258: "penguin", 263: "swan", 320: "parrot"}
MAMMALS = {79: "horse", 93: "dog", 97: "cow", 100: "sheep", 140: "cat", 145: "elephant", 179: "zebra", 181: "giraffe",
           241: "deer", 296: "bear", 301: "pig", 308: "camel", 319: "antelope", 321: "seal", 324: "donkey", 325: "lion",
           342: "monkey", 343: "rabbit", 345: "yak"}
CLASSES = {PERSON: "person", **BIRDS, **MAMMALS}
IDS = np.array(sorted(CLASSES))


def available() -> bool:
    return FILE.exists()


def kind_of(class_id: int) -> str:
    return "bird" if class_id in BIRDS else "mammal"


class Finder:
    _inst = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "Finder":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Finder()
            return cls._inst

    def __init__(self):
        if not FILE.exists():
            from ..audio.perch import ModelUnavailable

            raise ModelUnavailable(f"animal finder missing at {FILE}; run scripts/setup.py")
        from ..onnx_session import session

        self.sess = session(FILE)
        self.version = f"d-fine-l-obj365-onnx-{SHA256[:12]}"

    def detect(self, im, min_score: float = 0.05, size: int = 640) -> list[dict]:
        """Animal and person boxes [x, y, w, h] normalised to [0, 1], best first. `size`: the longer side the picture is
        scaled to (its shape is kept). One box per thing: its best animal class, or person when that scores higher."""
        return self.detect_many([im], min_score, size)[0]

    def detect_many(self, ims: list, min_score: float = 0.05, size: int = 640) -> list[list[dict]]:
        """The same for several pictures of one shape (the enlarged pieces of a picture), in one go."""
        from PIL import Image

        W, H = ims[0].size
        k = size / max(W, H)
        w, h = (max(64, round(v * k / 32) * 32) for v in (W, H))
        x = np.stack([np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), np.float32).transpose(2, 0, 1) for im in ims]) / 255.0
        logits, boxes = self.sess.run(None, {self.sess.get_inputs()[0].name: x})
        return [self._read(l, b, min_score) for l, b in zip(logits, boxes)]

    @staticmethod
    def _read(logits, boxes, min_score):
        p = 1.0 / (1.0 + np.exp(-logits[:, IDS]))
        out = []
        for i in np.argsort(-p.max(1)):
            s = float(p[i].max())
            if s < min_score:
                break
            c = int(IDS[int(p[i].argmax())])
            cx, cy, bw, bh = (float(v) for v in boxes[i])
            x0, y0, x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(1.0, cx + bw / 2), min(1.0, cy + bh / 2)
            if x1 <= x0 or y1 <= y0:
                continue
            animal = c != PERSON
            out.append(dict(bbox=[x0, y0, x1 - x0, y1 - y0], score=s, group="animal" if animal else "person",
                            label=CLASSES[c], kind=kind_of(c) if animal else None))
        return out
