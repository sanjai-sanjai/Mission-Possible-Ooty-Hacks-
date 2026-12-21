"""Synthetic mixtures of REAL recordings, for augmentation and controlled robustness tests only.

Every mixture is flagged synthetic=True with its sources and SNR, and is never presented as a field observation.
Sources are drawn from the same split (train with train, test with test), so no test audio leaks into training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...config import EMB, RAW
from .io import SR, WIN, AudioDecodeError, decode, preprocess

MIX_DIR = EMB / "mixtures"


def loudest_window(path: str, max_seconds: float = 60.0) -> np.ndarray | None:
    try:
        x, _ = decode(path, max_seconds=max_seconds)
    except AudioDecodeError:
        return None
    x = preprocess(x)
    if x.size <= WIN:
        out = np.zeros(WIN, np.float32)
        out[:x.size] = x
        return out
    hop = SR // 2
    e = [float(np.mean(x[s:s + WIN] ** 2)) for s in range(0, x.size - WIN + 1, hop)]
    s = int(np.argmax(e)) * hop
    return x[s:s + WIN].copy()


def esc_clip(filename: str) -> np.ndarray | None:
    try:
        x, _ = decode(RAW / "esc50" / "audio" / filename)
    except AudioDecodeError:
        return None
    out = np.zeros(WIN, np.float32)
    out[:min(WIN, x.size)] = x[:WIN]
    return out - out.mean()


def power(x):
    return float(np.mean(x ** 2)) + 1e-12


def mix_at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    g = np.sqrt(power(sig) / (power(noise) * 10 ** (snr_db / 10)))
    y = sig + g * noise
    peak = np.abs(y).max()
    return (y / peak * 0.9 if peak > 0 else y).astype(np.float32)


def overlap(a: np.ndarray, b: np.ndarray, gain_db: float, shift_s: float) -> np.ndarray:
    s = int(shift_s * SR)
    bb = np.zeros_like(b)
    bb[s:] = b[:b.size - s] if s > 0 else b
    y = a + bb * np.sqrt(power(a) / power(bb if power(bb) > 1e-9 else b)) * 10 ** (gain_db / 20)
    peak = np.abs(y).max()
    return (y / peak * 0.9 if peak > 0 else y).astype(np.float32)


def build(kind: str, split: str, rec_rows, esc_rows, n: int, seed: int, snrs=None, perch=None, log=print) -> dict:
    """kind = 'noise' (animal + environmental/anthropogenic noise) or 'overlap' (two species).
    rec_rows: list of dicts with sound_path, label (int), taxon_id. esc_rows: list of dicts with id, group."""
    out_path = MIX_DIR / f"{kind}_{split}.npz"
    if out_path.exists():
        z = np.load(out_path, allow_pickle=True)
        return dict(emb=z["emb"], meta=[json.loads(m) for m in z["meta"]])
    rng = np.random.default_rng(seed)
    cache = {}

    def sig(r):
        if r["sound_path"] not in cache:
            cache[r["sound_path"]] = loudest_window(r["sound_path"])
        return cache[r["sound_path"]]

    wins, meta = [], []
    tries = 0
    while len(wins) < n and tries < n * 4:
        tries += 1
        a = rec_rows[rng.integers(len(rec_rows))]
        sa = sig(a)
        if sa is None:
            continue
        if kind == "noise":
            e = esc_rows[rng.integers(len(esc_rows))]
            ne = esc_clip(e["id"])
            if ne is None:
                continue
            snr = float(rng.choice(snrs)) if snrs is not None else float(rng.uniform(-5, 20))
            wins.append(mix_at_snr(sa, ne, snr))
            meta.append(dict(synthetic=True, kind=kind, split=split, signal=a["sound_path"], taxon_id=a["taxon_id"],
                             label=a["label"], noise=e["id"], noise_group=e["group"], snr_db=snr))
        else:
            b = rec_rows[rng.integers(len(rec_rows))]
            if b["taxon_id"] == a["taxon_id"]:
                continue
            sb = sig(b)
            if sb is None:
                continue
            g = float(rng.uniform(-6, 6))
            sh = float(rng.uniform(0, 2.5))
            wins.append(overlap(sa, sb, g, sh))
            meta.append(dict(synthetic=True, kind=kind, split=split, signal=a["sound_path"], taxon_id=a["taxon_id"],
                             label=a["label"], second=b["sound_path"], taxon_id_2=b["taxon_id"], label_2=b["label"],
                             gain_db=g, shift_s=sh))
    W = np.stack(wins)
    emb = perch.run(W)
    MIX_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, emb=emb.astype(np.float32), meta=np.array([json.dumps(m) for m in meta]))
    log(f"mixtures {kind}/{split}: {len(meta)} synthetic windows")
    return dict(emb=emb, meta=meta)
