"""Agents 5-7: ecological intelligence, multimodal fusion and novelty detection.

Ecology (5): covariates for the point (WorldClim climate, elevation, season, local hour, derived habitat zone, and the
submitted weather), plausibility of each candidate species, ecology-only candidates (never detections), a relative
prior over the shared label space. Disabled, with the reason, when the location is missing.

Novelty (7): per modality, novelty from learned embeddings and logits with the validated method, then the fitted
four-way decision for the modality and for each acoustic window / image region.

Fusion (6): coverage-aware evidence combination with learned reliability weights from calibrated confidence and
measured quality, the ecological prior, and explicit conflict handling (never silent averaging).
"""
from __future__ import annotations

import numpy as np

from ..ml.calibration import softmax
from ..ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR
from .base import Agent


class EcologicalAgent(Agent):
    name = "ecological_intelligence"
    timeout_s = 60.0

    def version(self):
        from ..pipelines.ecology import load_ecology

        return load_ecology()[1]

    def analyze(self, lat, lon, month=None, hour=None, candidates: list[int] | None = None, weather: dict | None = None) -> dict:
        from ..ml.datasets import environment as env
        from ..ml.datasets import taxonomy as tx
        from ..pipelines.ecology import load_ecology

        if not env.valid_coords(lat, lon):
            return dict(available=False, reason="no valid location: location-dependent reasoning disabled",
                        covariates=dict(month=month, hour=hour, season=env.season(month)))
        model, v = load_ecology()
        cov = env.covariates(lat, lon, month, hour)
        plaus = {}
        for t in candidates or []:
            p = model.plausibility(int(t), lat, lon, month, hour)
            lin = tx.lineage(int(t))
            p["name"], p["common"] = lin.get("species") or lin.get("genus"), lin.get("common")
            plaus[int(t)] = p
        cand = model.candidates(lat, lon, month, hour, top=8)
        for c in cand:
            lin = tx.lineage(c["species"])
            c["name"], c["common"] = lin.get("species"), lin.get("common")
        return dict(available=True, version=v, covariates=cov, observed_weather=weather or {}, plausibility=plaus,
                    candidates=cand, candidates_note="habitat-based suggestions only, not detections",
                    evidence_type="model-derived (presence-only SDM) + observed covariates")

    def prior(self, taxa: list[int], lat, lon, month=None, hour=None):
        from ..pipelines.ecology import load_ecology

        model, _ = load_ecology()
        return model.prior(taxa, lat, lon, month, hour)


class NoveltyAgent(Agent):
    name = "novelty_detection"
    timeout_s = 60.0

    def version(self):
        from ..ml import registry

        return registry.champion("novelty")

    def score(self, modality: str, logits: np.ndarray, emb: np.ndarray, T: float, bio=None, p_correct=None) -> list[dict]:
        from ..pipelines.openset import load_policy

        pol, scorers = load_policy()
        P, S = pol[modality], scorers[modality]
        logits = np.atleast_2d(logits)
        emb = np.atleast_2d(emb)
        raw = S.scores(logits, emb)
        nov = P.novelty(raw)
        probs = softmax(logits, T)
        idx, sims = S.nearest_known(emb, 3)
        out = []
        for i in range(len(logits)):
            b = None if bio is None else (bio[i] if np.ndim(bio) else bio)
            q = None if p_correct is None else (p_correct[i] if np.ndim(p_correct) else p_correct)
            cat, why = P.decide(float(nov[i]), float(probs[i].max()), None if b is None else float(b),
                                None if q is None else float(q))
            out.append(dict(category=cat, reasons=why, novelty=float(nov[i]), confidence=float(probs[i].max()),
                            raw_scores={m: float(raw[m][i]) for m in P.novelty_methods},
                            nearest_known_index=idx[i].tolist(), nearest_known_similarity=sims[i].tolist(),
                            thresholds=dict(t_unknown=P.t_unknown, c_known=P.c_known, bio=P.bio_threshold,
                                            p_correct_min=P.p_correct_min)))
        return out


def top_k(probs: np.ndarray, labels, k: int = 5) -> list[dict]:
    o = np.argsort(-probs)[:k]
    return [dict(taxon_id=int(labels.taxa[j]), name=labels.names[j], common=labels.commons[j],
                 probability=float(probs[j])) for j in o]


class FusionAgent(Agent):
    name = "multimodal_fusion"
    timeout_s = 60.0

    def version(self):
        from ..ml import registry

        return registry.champion("fusion")

    def fuse(self, image: dict | None, audio: dict | None, prior: np.ndarray | None, alignment: str) -> dict:
        """image/audio: dict(logits, T, confidence, quality, category) for the chosen region / recording."""
        from ..ml.datasets import taxonomy as tx
        from ..ml.fusion import conflict
        from ..pipelines.fusion import load_fusion

        F = load_fusion()
        rf, union = F["rf"], F["union"]
        E, Fe, P, avail = {}, {}, {}, []
        for m, d in (("image", image), ("audio", audio)):
            if d is None or d.get("category") == NOISE:
                continue
            E[m] = union.evidence(m, d["logits"], d["T"])
            P[m] = union.probs(m, d["logits"], d["T"])[0]
            Fe[m] = np.array([[d["confidence"], d.get("quality", 1.0) if d.get("quality") is not None else 1.0]])
            avail.append(m)
        if not avail:
            return dict(available=False, reason="no biological image or audio evidence to fuse")
        z = {m: E.get(m) for m in ("image", "audio")}
        pr = None if prior is None else np.asarray(prior)[None]
        fused, used = rf({m: v for m, v in z.items() if v is not None}, {m: Fe[m] for m in avail}, pr,
                         use_eco=prior is not None)
        fused = fused[0]
        weights = {m: float(np.atleast_1d(v)[0]) for m, v in used.items()}
        tot = sum(weights.values()) or 1.0
        c = conflict(P.get("audio"), P.get("image"), union, conf_thr=0.5,
                     qa=None if audio is None else audio.get("quality"), qi=None if image is None else image.get("quality"))
        o = np.argsort(-fused)[:5]
        top = []
        for j in o:
            t = int(union.taxa[j])
            lin = tx.lineage(t)
            top.append(dict(taxon_id=t, name=lin.get("species"), common=lin.get("common"), probability=float(fused[j]),
                            covered_by=[m for m in ("image", "audio") if union.cover[m][j]]))
        agree = None
        if "image" in P and "audio" in P:
            agree = int(P["image"].argmax()) == int(P["audio"].argmax())
        entropy = float(-(fused * np.log(fused + 1e-12)).sum())
        return dict(available=True, modalities=avail, missing=[m for m in ("image", "audio") if m not in avail],
                    weights=weights, contributions={m: w / tot for m, w in weights.items()}, top=top,
                    confidence=float(fused.max()), entropy=entropy, agreement=agree, conflict=c, alignment=alignment,
                    version=F["version"], ecology_used=prior is not None)


def final_decision(mod: dict, fused: dict | None) -> tuple[str, int | None, float | None, list[str]]:
    """Combine per-modality categories. A confident conflict yields two observations, never an average."""
    cats = {m: d["category"] for m, d in mod.items() if d}
    reasons = []
    if not cats:
        return AMBIGUOUS, None, None, ["no usable evidence: insufficient evidence"]
    bio = {m: c for m, c in cats.items() if c != NOISE}
    if not bio:
        return NOISE, None, None, [f"{m}: environmental noise or false detection" for m in cats]
    if fused and fused.get("available") and fused["conflict"].get("conflict") and fused["conflict"].get("kind") == "both_confident":
        reasons.append("both modalities confident about different species: " + fused["conflict"]["reason"])
        return AMBIGUOUS, None, None, reasons
    if any(c == KNOWN for c in bio.values()):
        if fused and fused.get("available"):
            t = fused["top"][0]
            if any(c == UNFAMILIAR for c in bio.values()):
                reasons.append("one modality recognises a known species while another finds an unfamiliar pattern: "
                               "reported as known with the unfamiliar evidence kept for review")
            reasons.append(f"fused evidence favours {t['name']} ({t['probability']:.2f}) using {', '.join(fused['modalities'])}")
            return KNOWN, t["taxon_id"], t["probability"], reasons
        m = next(m for m, c in bio.items() if c == KNOWN)
        return KNOWN, mod[m].get("taxon_id"), mod[m].get("confidence"), [f"{m} recognises a known species (fusion unavailable)"]
    if all(c == UNFAMILIAR for c in bio.values()):
        return UNFAMILIAR, None, None, [f"{m}: unlike every known species" for m in bio]
    if any(c == UNFAMILIAR for c in bio.values()) and all(c in (UNFAMILIAR, AMBIGUOUS) for c in bio.values()):
        return UNFAMILIAR, None, None, ["unfamiliar in at least one modality and not recognised in any other"]
    return AMBIGUOUS, None, None, ["evidence present but not decisive in any modality"]
