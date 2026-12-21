"""Perch 2 acoustic encoder (ONNX, CPU). Pretrained by Google on bird and wildlife sound; we never use its own
species outputs for decisions, only its embeddings, which our trained heads read."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

from ...config import MODELS
from .io import SR, WIN

PERCH_DIR = MODELS / "perch2"


class ModelUnavailable(RuntimeError):
    pass


class Perch:
    _lock = threading.Lock()
    _inst = None

    def __init__(self, threads: int | None = None):
        import onnxruntime as ort

        path = PERCH_DIR / "perch_v2.onnx"
        if not path.exists():
            raise ModelUnavailable(f"Perch 2 weights not found at {path}; run `make setup`")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or int(os.environ.get("ECHOES_ORT_THREADS", max(1, (os.cpu_count() or 4) - 2)))
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.labels = [l.strip() for l in open(PERCH_DIR / "labels.csv", encoding="utf8")][1:]

    @classmethod
    def get(cls) -> "Perch":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Perch()
            return cls._inst

    def run(self, wins: np.ndarray, batch: int = 16, spatial: bool = False, logits: bool = False, spec: bool = False):
        """wins: [n, 160000] float32 at 32 kHz. Returns embeddings [n,1536] (+ spatial [n,16,4,1536], + logits,
        + Perch's own log-mel spectrogram [n,500,128])."""
        embs, sps, lgs, sgs = [], [], [], []
        for i in range(0, len(wins), batch):
            e, sp, sg, lab = self.sess.run(None, {"inputs": wins[i:i + batch].astype(np.float32)})
            embs.append(e)
            if spatial:
                sps.append(sp)
            if logits:
                lgs.append(lab)
            if spec:
                sgs.append(sg)
        out = [np.concatenate(embs)]
        if spatial:
            out.append(np.concatenate(sps))
        if logits:
            out.append(np.concatenate(lgs))
        if spec:
            out.append(np.concatenate(sgs))
        return out if len(out) > 1 else out[0]
