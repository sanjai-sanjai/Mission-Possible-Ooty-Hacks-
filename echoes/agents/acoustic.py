"""Agent 3: acoustic intelligence.

Decode any FFmpeg-readable format -> mono 32 kHz; measure signal quality; cut 5 s Perch 2 windows (overlapping for
short clips); per window: biological-activity probability, environmental sound classes (geophony / human / machine /
wildlife / domestic animal) and multi-label species sigmoid scores; recording-level species logits by the trained
pooling; events = consecutive biological windows. Long field recordings are processed in chunks of windows.
Artefacts: log-mel spectrogram, spectral-subtraction denoised copy (for listening only; models read the original).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..ml.audio.io import SR, WIN, decode, frame_rms_db, preprocess, quality_dict, spectral_denoise
from .base import Agent

MAX_SECONDS = 600.0


class AcousticAgent(Agent):
    name = "acoustic_intelligence"
    timeout_s = 300.0

    def version(self):
        from ..ml.audio.model import AudioModel

        return str(AudioModel.get().versions)

    def analyze(self, path: str, artefacts: Path, hop_s: float | None = None) -> dict:
        import soundfile as sf

        from ..ml.audio.model import AudioModel
        from ..ml.audio.perch import Perch
        from ..ml.render import spectrogram_png
        from ..pipelines.train import rec_embedding

        am = AudioModel.get()
        perch = Perch.get()
        x, info = decode(path, max_seconds=MAX_SECONDS)
        q = quality_dict(x)
        xp = preprocess(x)
        dur = xp.size / SR
        hop = hop_s or (2.5 if dur <= 60 else 5.0)
        starts = list(np.arange(0, max(dur - 5.0, 0) + 1e-6, hop))
        if dur - (starts[-1] + 5.0) >= 1.0:
            starts.append(starts[-1] + hop)
        wins = np.zeros((len(starts), WIN), np.float32)
        for i, s in enumerate(starts):
            seg = xp[int(s * SR):int(s * SR) + WIN]
            wins[i, :seg.size] = seg
        emb = np.concatenate([perch.run(wins[k:k + 32]) for k in range(0, len(wins), 32)])
        w = am.windows(emb)
        db = np.array([float(np.percentile(frame_rms_db(wi), 90)) for wi in wins])
        names = am.labels.names
        windows = []
        for i, s in enumerate(starts):
            sp = np.argsort(-w["species_prob"][i])[:5]
            windows.append(dict(
                index=i, start=float(s), end=float(min(s + 5.0, dur)), activity=float(w["activity"][i]),
                biological=bool(w["activity"][i] >= am.act_threshold), loudness_db=float(db[i]),
                environment={c: float(v) for c, v in zip(am.env_classes, w["env"][i])},
                species=[dict(taxon_id=int(am.labels.taxa[j]), name=names[j], common=am.labels.commons[j],
                              probability=float(w["species_prob"][i, j])) for j in sp]))
        # recording-level: pooled logits over biological windows when any exist, otherwise all windows
        bio = np.array([wd["biological"] for wd in windows])
        sel = bio if bio.any() else np.ones(len(windows), bool)
        from ..ml.training import pool_bag
        import torch

        with torch.inference_mode():
            rec_logits = pool_bag(torch.as_tensor(w["species_logits"][sel]), am.pool).numpy()
        rec_emb = rec_embedding(emb[sel], db[sel], 3)
        # artefacts
        artefacts.mkdir(parents=True, exist_ok=True)
        spec = spectrogram_png(x, SR, artefacts / "spectrogram.png")
        den = artefacts / "denoised.wav"
        try:
            sf.write(den, spectral_denoise(x[: int(120 * SR)]), SR)
        except Exception:
            den = None
        top_win = int(np.argmax(w["activity"] * (w["species_prob"].max(1))))
        return dict(info=info, quality=q, duration_s=dur, hop_s=hop, act_threshold=am.act_threshold, windows=windows,
                    window_emb=emb, window_logits=w["species_logits"], recording_logits=rec_logits,
                    recording_emb=rec_emb, biological_windows=int(bio.sum()), top_window=top_win,
                    top_window_audio=wins[top_win], spectrogram=spec, denoised=str(den) if den else None,
                    labels=am.labels, temperature=am.T, versions=am.versions)

    def explain(self, out: dict, cls: int) -> dict:
        """Exact leave-one-cell-out occlusion on Perch's 16 x 4 time-frequency grid for the most active window."""
        from ..ml.audio.model import AudioModel
        from ..ml.audio.perch import Perch

        am = AudioModel.get()
        _, spatial = Perch.get().run(out["top_window_audio"][None], spatial=True)
        e = am.explain_window(spatial[0], cls)
        wd = out["windows"][out["top_window"]]
        e.update(window_start=wd["start"], window_end=wd["end"], frequency_bands_hz=[[0, 4000], [4000, 8000],
                                                                                     [8000, 12000], [12000, 16000]],
                 note="frequency bands are approximate quarters of Perch's 0-16 kHz mel front end")
        return e

    def p_correct(self, out: dict, conf: float) -> float | None:
        from ..ml.audio.model import AudioModel

        am = AudioModel.get()
        return am.p_correct(out["quality"], len(out["windows"]), float(max(w["loudness_db"] for w in out["windows"])), conf)
