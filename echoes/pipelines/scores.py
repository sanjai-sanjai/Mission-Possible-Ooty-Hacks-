"""Unimodal outputs of the registered champion models for every dataset observation, cached per model version.

Used by open-set fitting, fusion training, evaluation and discovery so each model runs once per observation.
Training-split outputs are kept only for fitting novelty references (embeddings), never for reporting metrics.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import EMB
from ..utils.logs import log

SC = EMB / "scores"


def vision_scores(force: bool = False) -> dict:
    from ..ml.data import vision_data
    from ..ml.vision.model import VisionModel
    from .embed import load_tokens

    vm = VisionModel.get()
    path = SC / f"vision_{vm.version}.npz"
    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files} | dict(version=vm.version, labels=vm.labels)
    vd = vision_data(min_train=1)
    idx = vm.labels.index
    y = np.array([idx.get(int(t), -1) if s in ("train", "val", "test", "xregion_test") else -1
                  for t, s in zip(vd.rows.taxon_id, vd.rows.split)])
    logits, emb, hier = [], [], {k: [] for k in ("species", "genus", "family", "order")}
    if vm.tail is not None:
        for k in range(0, len(vd.addr), 256):
            out = vm.from_tokens(load_tokens(vd.addr[k:k + 256]).astype(np.float32))
            logits.append(out["logits"])
            emb.append(out["emb"])
            for h in hier:
                hier[h].append(out["hier"][h])
            if k % 2048 == 0:
                log(f"vision scores {k}/{len(vd.addr)}")
    else:
        out = vm.from_frozen(vd.emb)
        logits, emb = [out["logits"]], [out["emb"]]
        for h in hier:
            hier[h].append(out["hier"][h])
    res = dict(observation_id=vd.rows.observation_id.values.astype(str), split=vd.rows.split.values.astype(str),
               taxon_id=vd.rows.taxon_id.values.astype(int), y=y, logits=np.concatenate(logits),
               emb=np.concatenate(emb).astype(np.float32), frozen=vd.emb.astype(np.float32),
               **{f"hier_{h}": np.concatenate(v) for h, v in hier.items()})
    SC.mkdir(parents=True, exist_ok=True)
    np.savez(path, **res)
    log(f"vision scores: {len(y)} observations with model {vm.version}")
    return res | dict(version=vm.version, labels=vm.labels)


def audio_scores(force: bool = False) -> dict:
    from ..ml.audio.model import AudioModel
    from ..ml.data import audio_data
    from .train import rec_embedding

    am = AudioModel.get()
    tag = "_".join(str(am.versions[k]) for k in ("species", "activity", "env"))
    path = SC / f"audio_{tag}.npz"
    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files} | dict(version=am.versions, labels=am.labels)
    ad = audio_data(min_train=1)
    idx = am.labels.index
    y = np.array([idx.get(int(t), -1) if s in ("train", "val", "test", "xregion_test") else -1
                  for t, s in zip(ad.rows.taxon_id, ad.rows.split)])
    rec_logits, rec_emb, act_max, act_mean, env_mean, n_win, max_db = [], [], [], [], [], [], []
    for b, d in zip(ad.bags, ad.win_db):
        w = am.windows(b)
        rec_logits.append(w["recording_logits"])
        rec_emb.append(rec_embedding(b, d, 3))
        act_max.append(float(w["activity"].max()))
        act_mean.append(float(w["activity"].mean()))
        env_mean.append(w["env"].mean(0))
        n_win.append(len(b))
        max_db.append(float(np.max(d)))
    res = dict(observation_id=ad.rows.observation_id.values.astype(str), split=ad.rows.split.values.astype(str),
               taxon_id=ad.rows.taxon_id.values.astype(int), y=y, logits=np.stack(rec_logits),
               emb=np.stack(rec_emb).astype(np.float32), activity_max=np.array(act_max), activity_mean=np.array(act_mean),
               env=np.stack(env_mean), n_windows=np.array(n_win), max_db=np.array(max_db),
               snr=ad.rows.audio_snr_db.fillna(0).values, silence=ad.rows.audio_silence.fillna(0).values,
               clipping=ad.rows.audio_clipping.fillna(0).values, duration=ad.rows.audio_duration_s.fillna(0).values)
    SC.mkdir(parents=True, exist_ok=True)
    np.savez(path, **res)
    log(f"audio scores: {len(y)} recordings with models {tag}")
    return res | dict(version=am.versions, labels=am.labels)


def esc_scores() -> dict:
    """Environmental sound clips through the acoustic models (noise validation and test)."""
    from ..ml.audio.model import AudioModel
    from ..ml.data import esc50_data

    am = AudioModel.get()
    sp, X, ygroup = esc50_data()
    w = am.windows(X)
    return dict(ids=sp.id.values, split=sp.split.values, group=sp.group.values, category=sp.category.values,
                logits=w["species_logits"], emb=X, activity=w["activity"], env=w["env"])


def audio_p_correct(am, s: dict, conf: np.ndarray) -> np.ndarray | None:
    if am.quality is None:
        return None
    X = np.c_[s["snr"], s["silence"], s["clipping"], s["duration"], s["n_windows"], s["max_db"], conf]
    return am.quality.predict_proba(np.nan_to_num(X.astype(float)))[:, 1]


def dump(obj, path):
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                    encoding="utf8")
