"""The registered acoustic models (species, biological activity, environmental classes, quality), loaded together.

Per 5 s window of Perch 2 embeddings: species sigmoid scores (multi-label), activity probability and environmental
class scores. Recording-level species logits use the champion's trained pooling. Explanations are exact
time-frequency occlusions on Perch's 16 x 4 spatial grid (the embedding is the mean of the grid cells).
"""
from __future__ import annotations

import json
import threading

import joblib
import numpy as np

from ...config import CKPT
from ..data import ESC_GROUP_CLASSES, LabelSpace
from ..registry import champion
from ..training import load_checkpoint, make_head, pool_bag
from .perch import ModelUnavailable


def _head(st):
    m = make_head(st["d_in"], st["n_out"], st.get("hidden", 0))
    m.load_state_dict(st["state"])
    m.eval()
    return m


class AudioModel:
    _cache: dict = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "AudioModel":
        key = tuple(champion(n) for n in ("audio-species", "audio-activity", "audio-env", "audio-quality"))
        if not all(key[:3]):
            raise ModelUnavailable("acoustic models are not registered; run `make train-audio`")
        with cls._lock:
            if key not in cls._cache:
                cls._cache = {key: AudioModel(*key)}
            return cls._cache[key]

    def __init__(self, v_species, v_act, v_env, v_quality):
        import torch

        self.torch = torch
        sp, self.card_species = load_checkpoint("audio-species", v_species)
        act, self.card_activity = load_checkpoint("audio-activity", v_act)
        env, self.card_env = load_checkpoint("audio-env", v_env)
        self.versions = dict(species=v_species, activity=v_act, env=v_env, quality=v_quality)
        self.labels = LabelSpace.from_json(sp["labels"])
        self.n = len(self.labels.taxa)
        self.pool, self.T, self.qhat = sp["pool"], float(sp["temperature"]), float(sp["conformal_qhat"])
        self.species, self.activity, self.env = _head(sp), _head(act), _head(env)
        self.act_threshold = float(act["threshold"])
        self.env_classes = env.get("classes", ESC_GROUP_CLASSES)
        self.quality = None
        if v_quality and (CKPT / "audio-quality" / v_quality / "model.joblib").exists():
            self.quality = joblib.load(CKPT / "audio-quality" / v_quality / "model.joblib")

    def windows(self, emb: np.ndarray) -> dict:
        """Per-window outputs for window embeddings [n,1536]."""
        torch = self.torch
        with torch.inference_mode():
            e = torch.as_tensor(emb, dtype=torch.float32)
            sl = self.species(e)
            act = torch.softmax(self.activity(e), 1)[:, 1]
            env = torch.sigmoid(self.env(e))
            rec = pool_bag(sl, self.pool)
        return dict(species_logits=sl.numpy(), species_prob=torch.sigmoid(sl).numpy(), activity=act.numpy(),
                    env=env.numpy(), recording_logits=rec.numpy())

    def p_correct(self, q: dict, n_windows: int, max_db: float, conf: float) -> float | None:
        if self.quality is None:
            return None
        x = [[q.get("snr_db") or 0.0, q.get("silence_fraction") or 0.0, q.get("clipping_fraction") or 0.0,
              q.get("duration_s") or 0.0, n_windows, max_db, conf]]
        return float(self.quality.predict_proba(np.nan_to_num(np.array(x, float)))[0, 1])

    def explain_window(self, spatial: np.ndarray, cls: int) -> dict:
        """spatial [16,4,1536] for one window -> exact occlusion effect of each time-frequency cell on class `cls`."""
        torch = self.torch
        cells = spatial.reshape(64, -1).astype(np.float32)
        full = cells.mean(0, keepdims=True)
        loo = (cells.sum(0, keepdims=True) - cells) / 63.0  # embedding with one cell removed
        with torch.inference_mode():
            lf = float(self.species(torch.as_tensor(full))[0, cls])
            l = self.species(torch.as_tensor(loo))[:, cls].numpy()
        eff = (lf - l).reshape(16, 4)  # positive: the cell supports the class
        return dict(cell_effect=eff.tolist(), logit=lf, time_profile=eff.sum(1).tolist(), freq_profile=eff.sum(0).tolist(),
                    method="exact leave-one-cell-out occlusion on Perch 2 spatial embedding (16 time x 4 frequency)")
