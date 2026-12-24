"""Outlines of animals: MobileSAM (Apache-2.0), run as two ONNX files made by scripts/export_mobilesam.py, offline.

It is asked with a box or with points and returns the exact shape of the thing there. It knows no species and finds no
animals by itself, so an outline never adds an animal to the count.
"""
from __future__ import annotations

import json
import threading

import numpy as np

from ...config import MODELS

DIR = MODELS / "mobilesam"
SIZE, LOW = 1024, 256
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CHUNK = 16  # prompts per decoder call (keeps memory small)


def available() -> bool:
    return (DIR / "encoder.onnx").exists() and (DIR / "decoder.onnx").exists()


class Outliner:
    _inst = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "Outliner":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Outliner()
            return cls._inst

    def __init__(self):
        if not available():
            from ..audio.perch import ModelUnavailable

            raise ModelUnavailable(f"outline model missing in {DIR}; run scripts/setup.py")
        from ..onnx_session import session

        self.enc, self.dec = session(DIR / "encoder.onnx"), session(DIR / "decoder.onnx", keep_memory=True)
        card = DIR / "mobilesam.json"
        sha = json.loads(card.read_text(encoding="utf8"))["encoder"]["sha256"][:12] if card.exists() else "unknown"
        self.version = f"mobilesam-onnx-{sha}"

    def look(self, im) -> "Picture":
        """Read one picture once; outlines can then be asked for any number of boxes."""
        from PIL import Image

        rgb = im.convert("RGB")
        W, H = rgb.size
        k = SIZE / max(W, H)
        w, h = max(1, int(W * k + 0.5)), max(1, int(H * k + 0.5))
        x = (np.asarray(rgb.resize((w, h), Image.BILINEAR), np.float32) - MEAN) / STD
        pad = np.zeros((1, 3, SIZE, SIZE), np.float32)
        pad[0, :, :h, :w] = x.transpose(2, 0, 1)
        return Picture(self, self.enc.run(None, {"image": pad})[0], W, H, k)

    def decode(self, emb, points, labels):
        m, q = [], []
        for i in range(0, len(points), CHUNK):
            a, b = self.dec.run(None, {"embedding": emb, "points": points[i:i + CHUNK].astype(np.float32),
                                       "labels": labels[i:i + CHUNK].astype(np.float32)})
            m.append(a)
            q.append(b)
        return np.concatenate(m), np.concatenate(q)


class Picture:
    """One picture the outline model has read. Boxes and points are in pixels of the original picture. Masks come back
    as raw scores on a grid of 256 cells along the longer side; `full` turns one into a true/false picture."""

    def __init__(self, model: Outliner, emb, W: int, H: int, k: float):
        self.model, self.emb, self.W, self.H, self.k = model, emb, W, H, k
        self.gw, self.gh = max(1, round(W * k * LOW / SIZE)), max(1, round(H * k * LOW / SIZE))

    def boxes(self, boxes) -> tuple[np.ndarray, np.ndarray]:
        """[x0, y0, x1, y1] per thing -> (scores [N, gh, gw], quality [N])"""
        if not len(boxes):
            return np.zeros((0, self.gh, self.gw), np.float32), np.zeros(0, np.float32)
        p = np.asarray(boxes, np.float32).reshape(-1, 2, 2) * self.k
        m, q = self.model.decode(self.emb, p, np.tile(np.array([[2, 3]], np.float32), (len(p), 1)))
        return m[:, 0, :self.gh, :self.gw], q[:, 0]

    def points(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """One point per thing -> (scores [N, 3, gh, gw] for part / larger part / whole, quality [N, 3])"""
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2) * self.k
        p = np.concatenate([p, np.zeros_like(p)], 1)
        m, q = self.model.decode(self.emb, p, np.tile(np.array([[1, -1]], np.float32), (len(p), 1)))
        return m[:, 1:, :self.gh, :self.gw], q[:, 1:]

    def hints(self, boxes, yes, no) -> tuple[np.ndarray, np.ndarray]:
        """Like boxes(), with points that are on the thing (yes) and points that are on something else (no) per box."""
        rows = [([[b[0], b[1]], [b[2], b[3]], *y, *n], [2, 3] + [1] * len(y) + [0] * len(n)) for b, y, n in zip(boxes, yes, no)]
        masks, quality = [None] * len(rows), np.zeros(len(rows), np.float32)
        for size in sorted({len(r[0]) for r in rows}):  # only rows of one length together: filling up with "no point" blurs the answer
            at = [i for i, r in enumerate(rows) if len(r[0]) == size]
            m, q = self.model.decode(self.emb, np.array([rows[i][0] for i in at], np.float32) * self.k,
                                     np.array([rows[i][1] for i in at], np.float32))
            for i, a, b in zip(at, m, q):
                masks[i], quality[i] = a[0, :self.gh, :self.gw], b[0]
        return np.stack(masks), quality

    def full(self, score: np.ndarray, size=None) -> np.ndarray:
        """One raw mask -> booleans at the picture's size (or `size`, width and height)."""
        from PIL import Image

        return np.asarray(Image.fromarray(score.astype(np.float32)).resize(size or (self.W, self.H), Image.BILINEAR)) > 0
