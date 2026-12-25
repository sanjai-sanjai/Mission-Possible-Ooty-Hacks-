"""Agent 11: continuous learning.

* feedback: expert actions on observations (confirm, correct label, confirm noise, mark uncertain), audited; an
  admin approves annotations before any of them can be used for training;
* drift: population stability index between the reference population (held-out observations processed at seeding)
  and recent uploads, for calibrated confidence, novelty, observation quality and the decision mix;
* champion-challenger: a challenger species head is fine-tuned in the champion's embedding space on the original
  training split plus approved annotations from uploads (never from evaluation-split observations), evaluated on the
  unchanged test split, registered as a candidate, and promoted only by an admin when the gate passes; rollback
  restores the previous champion.
"""
from __future__ import annotations

import time

import numpy as np
from sqlalchemy import select

from .. import db
from ..ml import registry
from .base import Agent

ACTIONS = {"confirm", "correct_label", "confirm_noise", "mark_uncertain", "mark_unfamiliar"}
PSI_THRESHOLD = 0.2   # conventional "significant shift" level for the population stability index
MIN_UPLOADS = 30


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


class ContinuousLearningAgent(Agent):
    name = "continuous_learning"
    timeout_s = 3600.0

    # ---- feedback ---------------------------------------------------------------------------------------------------
    def feedback(self, obs_id: str, user: str, action: str, taxon_id: int | None = None, note: str | None = None) -> dict:
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {sorted(ACTIONS)}")
        if action == "correct_label" and taxon_id is None:
            raise ValueError("correct_label requires taxon_id")
        with db.session() as s:
            o = s.get(db.Observation, obs_id)
            if o is None:
                raise KeyError(obs_id)
            a = db.Annotation(observation_id=obs_id, cluster_id=o.cluster_id, user=user, action=action,
                              taxon_id=taxon_id if action == "correct_label" else (o.decision_taxon_id if action == "confirm" else None),
                              note=note)
            s.add(a)
            o.review_status = {"confirm": "confirmed", "correct_label": "corrected", "confirm_noise": "confirmed_noise",
                               "mark_uncertain": "uncertain", "mark_unfamiliar": "expert_unfamiliar"}[action]
            inv = s.scalars(select(db.Investigation).where(db.Investigation.observation_id == obs_id)).first()
            if inv is not None:
                inv.status = "reviewed"
                inv.updated = db.now()
            s.flush()
            aid = a.id
        db.audit("annotation", user=user, target=obs_id, feedback=action, taxon_id=taxon_id)  # "action" is audit()'s own first parameter
        return dict(id=aid, observation_id=obs_id, action=action, taxon_id=taxon_id)

    def approve(self, annotation_id: int, user: str) -> dict:
        with db.session() as s:
            a = s.get(db.Annotation, annotation_id)
            if a is None:
                raise KeyError(annotation_id)
            a.approved = True
        db.audit("annotation_approved", user=user, target=str(annotation_id))
        return dict(id=annotation_id, approved=True)

    # ---- drift ------------------------------------------------------------------------------------------------------
    def drift(self) -> dict:
        with db.session() as s:
            rows = s.execute(select(db.Observation.origin, db.Observation.decision, db.Observation.decision_confidence,
                                    db.Observation.novelty, db.Observation.summary, db.Observation.processed)
                             .where(db.Observation.status == "done")).all()
        ref = [r for r in rows if (r.origin or "").startswith("held-out")]
        cur = sorted([r for r in rows if r.origin == "upload"], key=lambda r: r.processed or db.now())[-300:]
        if len(cur) < MIN_UPLOADS or len(ref) < MIN_UPLOADS:
            return dict(status="insufficient_data", reference=len(ref), recent_uploads=len(cur),
                        note=f"drift tests need at least {MIN_UPLOADS} processed uploads and reference observations")
        res, events = {}, []

        def col(rs, f):
            v = [f(r) for r in rs]
            return np.array([x for x in v if x is not None], float)

        feats = {"novelty": lambda r: r.novelty,
                 "quality": lambda r: (r.summary or {}).get("quality_score"),
                 "confidence": lambda r: ((r.summary or {}).get("fused") or {}).get("confidence")
                 or max([m.get("confidence") or 0 for m in ((r.summary or {}).get("modalities") or {}).values()], default=None)}
        for k, f in feats.items():
            a, b = col(ref, f), col(cur, f)
            if len(a) >= MIN_UPLOADS and len(b) >= MIN_UPLOADS:
                v = psi(a, b)
                res[k] = dict(psi=v, triggered=v > PSI_THRESHOLD, reference_mean=float(a.mean()), recent_mean=float(b.mean()))
        cats = ["KNOWN_SPECIES", "UNFAMILIAR_BIOLOGICAL_PATTERN", "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION",
                "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"]
        pr = np.array([sum(r.decision == c for r in ref) for c in cats], float) / len(ref) + 1e-4
        pc = np.array([sum(r.decision == c for r in cur) for c in cats], float) / len(cur) + 1e-4
        v = float(np.sum((pc - pr) * np.log(pc / pr)))
        res["decision_mix"] = dict(psi=v, triggered=v > PSI_THRESHOLD, reference=dict(zip(cats, pr.round(3).tolist())),
                                   recent=dict(zip(cats, pc.round(3).tolist())))
        with db.session() as s:
            for k, r in res.items():
                s.add(db.DriftEvent(kind=k, statistic="psi", value=r["psi"], threshold=PSI_THRESHOLD, triggered=r["triggered"],
                                    details={kk: vv for kk, vv in r.items() if kk not in ("psi", "triggered")}))
        return dict(status="ok", reference=len(ref), recent_uploads=len(cur), tests=res,
                    any_triggered=any(r["triggered"] for r in res.values()),
                    note="population stability index; > 0.2 is treated as a significant shift")

    # ---- champion / challenger -----------------------------------------------------------------------------------------
    def training_annotations(self) -> tuple[list, list]:
        """Approved label annotations usable for training (uploads only) and those excluded, with reasons.

        An upload can be a copy of a dataset photo (the demo samples are held-out test photos uploaded through the
        upload box). Training on such a photo would leak it into the challenger and inflate the unchanged test split
        that decides promotion, so uploads whose photo matches an evaluation-split photo (same SHA-256, or perceptual
        hash within 4 bits) are refused. Without the dataset that check is impossible, and every photo is refused."""
        use, skipped = [], []
        ev = None
        with db.session() as s:
            rows = s.execute(select(db.Annotation, db.Observation.origin).join(
                db.Observation, db.Observation.id == db.Annotation.observation_id).where(
                db.Annotation.action.in_(["confirm", "correct_label"]))).all()
            for a, origin in rows:
                if not a.approved:
                    skipped.append(dict(id=a.id, reason="not approved by an admin"))
                elif (origin or "").startswith("held-out"):
                    skipped.append(dict(id=a.id, reason="observation belongs to an evaluation split (kept out of training)"))
                elif origin != "upload":
                    skipped.append(dict(id=a.id, reason=f"only photo uploads are used for training (this is a {origin})"))
                elif a.taxon_id is None:
                    skipped.append(dict(id=a.id, reason="no taxon"))
                else:
                    e = s.scalars(select(db.Embedding).where(db.Embedding.observation_id == a.observation_id,
                                                             db.Embedding.space == "image-champion")).first()
                    if e is None:
                        skipped.append(dict(id=a.id, reason="no image embedding (audio-only retraining not implemented)"))
                        continue
                    if ev is None:
                        try:
                            ev = evaluation_photo_index()
                        except FileNotFoundError:
                            ev = {}
                    if not (ev.get("sha256") or ev.get("phash")):
                        skipped.append(dict(id=a.id, reason="the dataset evaluation photos are not on this computer, so a copy of "
                                                             "one cannot be ruled out; kept out of training"))
                    elif _is_evaluation_copy(s, a.observation_id, ev):
                        skipped.append(dict(id=a.id, reason="the photo is a copy of a dataset evaluation photo "
                                                             "(validation, test, unknown-species or cross-region); kept out of training"))
                    else:
                        use.append(dict(id=a.id, taxon_id=int(a.taxon_id), emb=db.from_blob(e.vector)))
        return use, skipped

    def retrain_challenger(self, min_annotations: int = 3, epochs: int = 30) -> dict:
        import copy

        import torch

        from ..ml.calibration import calibration_report, fit_temperature
        from ..ml.training import cls_metrics, load_checkpoint, make_head, save_checkpoint, seed_all
        from ..ml.vision.model import VisionModel
        from ..pipelines.scores import vision_scores

        use, skipped = self.training_annotations()
        vm = VisionModel.get()
        idx = vm.labels.index
        new_taxa = sorted({u["taxon_id"] for u in use if u["taxon_id"] not in idx})
        use_k = [u for u in use if u["taxon_id"] in idx]
        if len(use_k) < min_annotations:
            return dict(status="not_enough_annotations", usable=len(use_k), required=min_annotations, skipped=skipped,
                        new_taxa_pending=new_taxa,
                        note="new species need a full retrain with enough examples; they are listed, not silently added")
        seed_all(0)
        sc = vision_scores()
        y, split, E = sc["y"], sc["split"], sc["emb"]
        tr, va, te = (split == "train") & (y >= 0), (split == "val") & (y >= 0), (split == "test") & (y >= 0)
        Xa = np.stack([u["emb"] for u in use_k]).astype(np.float32)
        ya = np.array([idx[u["taxon_id"]] for u in use_k])
        st, card = load_checkpoint("vision-species", vm.version)
        if vm.tail is not None:
            head = copy.deepcopy(vm.tail.head)
        else:
            head = make_head(768, vm.n, st["probe_hidden"])
            head.load_state_dict(st["probe_state"])
        Xtr = torch.as_tensor(np.r_[E[tr], np.repeat(Xa, 5, 0)])  # annotations up-weighted x5
        ytr = torch.as_tensor(np.r_[y[tr], np.repeat(ya, 5)])
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
        Xv, yv = torch.as_tensor(E[va]), y[va]
        best, best_state = -1, None
        for ep in range(epochs):
            head.train()
            perm = torch.randperm(len(Xtr))
            for k in range(0, len(perm), 256):
                b = perm[k:k + 256]
                loss = torch.nn.functional.cross_entropy(head(Xtr[b]), ytr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                f1 = cls_metrics(yv, head(Xv).numpy(), vm.n)["macro_f1"]
            if f1 > best:
                best, best_state = f1, copy.deepcopy(head.state_dict())
        head.load_state_dict(best_state)
        head.eval()
        with torch.no_grad():
            lv, lt, la = head(Xv).numpy(), head(torch.as_tensor(E[te])).numpy(), head(torch.as_tensor(Xa)).numpy()
        T = fit_temperature(lv, yv)
        ch_test = cls_metrics(y[te], lt, vm.n)
        champ_test = cls_metrics(y[te], sc["logits"][te], vm.n)
        champ_ann = float((vm_head_logits(vm, Xa).argmax(1) == ya).mean())
        ch_ann = float((la.argmax(1) == ya).mean())
        gate = dict(test_macro_f1_not_worse=ch_test["macro_f1"] >= champ_test["macro_f1"] - 0.005,
                    annotation_accuracy_not_worse=ch_ann >= champ_ann)
        version = time.strftime("v%Y%m%d-%H%M%S") + "-cl"
        new = dict(st, temperature=float(T))
        if vm.tail is not None:
            new["tail_state"] = dict(st["tail_state"], head=head.state_dict())
        else:
            new["probe_state"] = head.state_dict()
        metrics = dict(test_top1=ch_test["top1"], test_macro_f1=ch_test["macro_f1"],
                       champion_test_macro_f1=champ_test["macro_f1"], annotation_accuracy=ch_ann,
                       champion_annotation_accuracy=champ_ann, annotations_used=len(use_k), gate=gate,
                       calibration=calibration_report(lt, y[te], T))
        c = save_checkpoint("vision-species", version, new, dict(parent=vm.version, kind=st["kind"], metrics=metrics,
                                                                 note="continuous-learning challenger (head fine-tuned)"))
        registry.register("vision-species", version, metrics, c, promote=False, note="continuous-learning challenger")
        db.audit("challenger_trained", target=version, gate=gate, annotations=len(use_k))
        return dict(status="candidate", version=version, gate=gate, gate_passed=all(gate.values()), metrics=metrics,
                    skipped=skipped, new_taxa_pending=new_taxa,
                    note="annotation accuracy is measured on the training annotations themselves (few examples); "
                         "the unchanged test split is the decisive check")

    def promote(self, version: str, user: str, reason: str) -> dict:
        m = registry._read().get("vision-species", {})
        v = m.get("versions", {}).get(version)
        if v is None:
            raise KeyError(version)
        if v.get("status") == "rejected":
            raise ValueError(f"challenger {version} was rejected ({v.get('rejection')}); not promoted")
        gate = (v.get("metrics") or {}).get("gate")
        if gate and not all(gate.values()):
            why = f"failed its gate {gate}"
            registry.reject("vision-species", version, why)  # the refusal is recorded, not only raised
            db.audit("model_rejected", user=user, target=version, reason=why)
            raise ValueError(f"challenger {version} {why}; not promoted (marked rejected)")
        out = registry.promote("vision-species", version, reason)
        db.audit("model_promoted", user=user, target=version, reason=reason)
        return out

    def reject(self, version: str, user: str, reason: str) -> dict:
        """An admin can reject a challenger even when it passed its gate (e.g. an expert prefers the current model)."""
        m = registry._read().get("vision-species", {})
        if version not in m.get("versions", {}):
            raise KeyError(version)
        if m.get("champion") == version:
            raise ValueError(f"{version} is the champion; roll back instead of rejecting it")
        registry.reject("vision-species", version, reason)
        db.audit("model_rejected", user=user, target=version, reason=reason)
        return dict(version=version, status="rejected", reason=reason)

    def rollback(self, name: str, user: str) -> dict:
        out = registry.rollback(name)
        db.audit("model_rollback", user=user, target=name, champion=out["champion"])
        return out


EVAL_SPLITS = ("val", "test", "unknown_val", "unknown_test", "xregion_test")


def evaluation_photo_index() -> dict:
    """SHA-256 and perceptual hashes of every dataset photo in an evaluation split (read from the files and the photo
    embedding cache)."""
    import hashlib

    from ..ml.data import observations
    from ..pipelines.embed import load_photo_embeddings

    df = observations()
    ev = df[df.split.isin(EVAL_SPLITS) & df.photo_path.notna()]
    sha = set()
    for path in ev.photo_path:
        try:
            sha.add(hashlib.sha256(open(path, "rb").read()).hexdigest())
        except OSError:
            pass
    ids = set(ev.photo_id.dropna().astype(np.int64).tolist())
    pe = load_photo_embeddings()
    ph = [int(h, 16) for i, h in zip(pe["ids"], pe["phash"]) if int(i) in ids and h]
    return dict(sha256=sha, phash=ph, photos=len(ev))


def _is_evaluation_copy(s, obs_id: str, ev: dict, max_bits: int = 4) -> bool:
    for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id == obs_id, db.MediaFile.kind == "image")).all():
        if m.sha256 and m.sha256 in ev["sha256"]:
            return True
        h = (m.derived or {}).get("phash")
        if h and any(bin(int(h, 16) ^ x).count("1") <= max_bits for x in ev["phash"]):
            return True
    return False


def vm_head_logits(vm, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        h = vm.tail.head if vm.tail is not None else vm.probe
        return h(torch.as_tensor(X)).numpy()
