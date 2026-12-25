"""Agent 10: scientific investigation prioritisation (a transparent heuristic, configurable in configs/priority.json).

There are not enough expert-reviewed outcomes to train a learned ranking model, so the score is an explicit,
documented weighted sum of measured factors, and every ranked item carries its factor values and reasons. It is a
triage order for experts, never a probability of discovery. Noise-like and low-quality evidence is penalised so that
"unusual because broken" does not outrank "unusual and well recorded".
"""
from __future__ import annotations

import json

import numpy as np

from ..config import CONFIGS
from ..ml.decision import KNOWN, NOISE, UNFAMILIAR
from .base import Agent


def weights() -> dict:
    return json.loads((CONFIGS / "priority.json").read_text(encoding="utf8"))


def clip01(x):
    return float(min(1.0, max(0.0, x)))


class InvestigationAgent(Agent):
    name = "scientific_investigation"
    timeout_s = 30.0

    def observation_priority(self, decision: str, mod: dict, eco: dict | None, species_tid: int | None,
                             cluster: dict | None = None, audio_out: dict | None = None) -> dict:
        w = weights()["observation"]
        f, reasons = {}, []
        bio_mods = {m: d for m, d in mod.items() if d and d["category"] != NOISE}
        f["novelty_strength"] = max([d["novelty"] for d in bio_mods.values()], default=0.0) if decision == UNFAMILIAR else 0.0
        acts = [d.get("biological_activity") for d in mod.values() if d and d.get("biological_activity") is not None]
        f["biological_confidence"] = clip01(max(acts)) if acts else (1.0 if bio_mods else 0.0)
        qs = [d.get("p_correct") for d in bio_mods.values() if d.get("p_correct") is not None]
        f["observation_quality"] = clip01(np.mean(qs)) if qs else 0.5
        f["cross_modal_support"] = 1.0 if len([d for d in bio_mods.values() if d["category"] == decision]) >= 2 else 0.0
        eu, cons = 0.0, 0.0
        if decision == KNOWN and eco and eco.get("available") and species_tid in (eco.get("plausibility") or {}):
            p = eco["plausibility"][species_tid]
            if p.get("available"):
                eu = clip01(1 - (p.get("overall") or 1))
                if p.get("range_anomaly"):
                    eu = 1.0
                    reasons.append("known species recorded outside its documented occurrence records (range anomaly)")
                from ..ml.datasets import taxonomy as tx

                if tx.is_threatened(species_tid):
                    cons = 1.0
                    reasons.append(f"species is threatened or near-threatened (IUCN {tx.iucn(species_tid)})")
        f["ecological_unusualness"] = eu
        f["conservation_relevance"] = cons
        rec = 0.0
        if cluster:
            rec = clip01(np.log1p(cluster.get("independent_sources", 1)) / np.log1p(10))
            reasons.append(f"belongs to recurring unfamiliar cluster {cluster.get('id')} ({cluster.get('size')} observations, "
                           f"{cluster.get('independent_sources')} independent sources)")
        f["recurrence"] = rec
        art = 0.0
        if audio_out:
            bw = [x for x in audio_out["windows"] if x["biological"]]
            if bw:
                env = np.mean([[x["environment"].get(k, 0) for k in ("geophony", "machine", "human")] for x in bw], 0)
                art = clip01(float(env.max()))
                if art > 0.5:
                    reasons.append(f"possible environmental artefact: strong {('geophony', 'machine', 'human')[int(env.argmax())]} "
                                   f"sound in the biological windows ({art:.2f})")
        if f["observation_quality"] < 0.3:
            art = max(art, 0.5)
            reasons.append("low observation quality: may be an artefact of the recording or photo")
        f["artefact_penalty"] = art
        score = sum(w[k] * f[k] for k in w if k != "artefact_penalty") - w["artefact_penalty"] * art
        if decision == UNFAMILIAR:
            reasons.insert(0, f"unfamiliar pattern with novelty {f['novelty_strength']:.2f}")
        if decision == NOISE:
            score = 0.0
            reasons = ["environmental noise or false detection: not prioritised"]
        return dict(score=clip01(score), factors=f, weights=w, reasons=reasons,
                    method="heuristic weighted sum (configs/priority.json); not a discovery probability")

    def cluster_priority(self, stats: dict) -> dict:
        w = weights()["cluster"]
        f = dict(size=clip01(np.log1p(stats["size"]) / np.log1p(30)),
                 independent_sources=clip01(np.log1p(stats.get("observers", 1)) / np.log1p(10)),
                 temporal_recurrence=clip01(np.log1p(stats.get("distinct_days", 1)) / np.log1p(10)),
                 stability=clip01(stats.get("stability") or 0), cohesion=clip01(stats.get("cohesion") or 0),
                 separation_from_known=clip01(stats.get("separation") or 0), quality=clip01(stats.get("quality", 0.5)),
                 artefact_penalty=clip01(stats.get("artefact_score") or 0))
        score = sum(w[k] * f[k] for k in w if k != "artefact_penalty") - w["artefact_penalty"] * f["artefact_penalty"]
        reasons = [f"{stats['size']} members from {stats.get('observers', '?')} independent sources over "
                   f"{stats.get('distinct_days', '?')} days", f"stability {f['stability']:.2f}, cohesion {f['cohesion']:.2f}"]
        if f["artefact_penalty"] > 0.4:
            reasons.append(f"artefact indicators {f['artefact_penalty']:.2f}: {', '.join(stats.get('artefact_flags', []))}")
        return dict(score=clip01(score), factors=f, weights=w, reasons=reasons,
                    method="heuristic weighted sum (configs/priority.json); not a discovery probability")
