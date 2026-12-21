"""Multimodal fusion training and evaluation (Agent 6).

Label space: the union of the image and audio label spaces; each modality only gives evidence about species it was
trained on (coverage-aware evidence, see ml/fusion.py). Ecology adds a relative habitat prior when a location exists.

Evaluation set for event-level fusion: genuine same-event test observations (one iNaturalist record with both a photo
and a recording). Every modality combination is evaluated on that same set by masking inputs, so the numbers are
directly comparable. Single-modality results on the full test sets are reported alongside.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, REPORTS
from ..ml import registry
from ..ml.calibration import softmax
from ..ml.datasets import environment as env
from ..ml.fusion import (LabelUnion, ReliabilityFusion, conflict, naive_average, product_of_experts,
                         train_embedding_fusion)
from ..utils.logs import log
from .scores import audio_p_correct, audio_scores, dump, vision_scores

ECO_COLS = ["lat", "lon", "elevation", "bio1_mean_temp", "bio4_temp_seasonality", "bio12_annual_precip",
            "bio15_precip_seasonality", "month", "hour_local"]


def eco_vector(df, mu=None, sd=None):
    X = df[ECO_COLS].astype(float).copy()
    X["month_sin"] = np.sin(2 * np.pi * X.month / 12)
    X["month_cos"] = np.cos(2 * np.pi * X.month / 12)
    X["hour_sin"] = np.sin(2 * np.pi * X.hour_local / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X.hour_local / 24)
    X = X.drop(columns=["month", "hour_local"])
    miss = X.isna().astype(float).values
    if mu is None:
        mu, sd = X.mean(), X.std() + 1e-6
    Z = ((X - mu) / sd).fillna(0).values
    return np.c_[Z, miss].astype(np.float32), mu, sd


def train_fusion(profile, args):
    import torch

    from ..ml.audio.model import AudioModel
    from ..ml.data import observations
    from ..ml.vision.model import VisionModel
    from .ecology import load_ecology

    t0 = time.time()
    version = time.strftime("v%Y%m%d-%H%M%S")
    vm, am = VisionModel.get(), AudioModel.get()
    vs, as_ = vision_scores(), audio_scores()
    eco, eco_v = load_ecology()
    union = LabelUnion({"image": vm.labels.taxa, "audio": am.labels.taxa})
    U = len(union)
    df = observations().set_index("observation_id")
    ids = sorted(set(vs["observation_id"]) | set(as_["observation_id"]))
    vi = {o: i for i, o in enumerate(vs["observation_id"])}
    ai = {o: i for i, o in enumerate(as_["observation_id"])}
    rows = df.reindex(ids)
    split = rows.split.values.astype(str)
    y = np.array([union.index.get(int(t), -1) for t in rows.taxon_id])
    keep = np.isin(split, ["train", "val", "test"]) & (y >= 0)
    ids = [o for o, k in zip(ids, keep) if k]
    rows, split, y = rows[keep], split[keep], y[keep]
    n = len(ids)
    has_i = np.array([o in vi for o in ids])
    has_a = np.array([o in ai for o in ids])
    log(f"fusion: union of {U} species; observations {n} (image {has_i.sum()}, audio {has_a.sum()}, both {(has_i & has_a).sum()})")

    # ---- per-observation evidence ----------------------------------------------------------------------------------
    Ei, Ea = np.zeros((n, U)), np.zeros((n, U))
    Pi, Pa = np.zeros((n, U)), np.zeros((n, U))
    Fi, Fa = np.zeros((n, 2)), np.zeros((n, 2))
    pa_all = softmax(as_["logits"], am.T)
    qa = audio_p_correct(am, as_, pa_all.max(1))
    for k, o in enumerate(ids):
        if o in vi:
            lg = vs["logits"][vi[o]]
            Ei[k], Pi[k] = union.evidence("image", lg, vm.T)[0], union.probs("image", lg, vm.T)[0]
            Fi[k] = [softmax(lg[None], vm.T).max(), 1.0]
        if o in ai:
            j = ai[o]
            lg = as_["logits"][j]
            Ea[k], Pa[k] = union.evidence("audio", lg, am.T)[0], union.probs("audio", lg, am.T)[0]
            Fa[k] = [pa_all[j].max(), qa[j] if qa is not None else 1.0]
    # quality for images: measured blur and exposure, mapped to [0,1] by validation percentiles
    blur = np.log1p(rows.img_blur.fillna(0).clip(lower=0).values)
    ref = np.sort(blur[(split == "val") & has_i])
    Fi[:, 1] = np.where(has_i, np.searchsorted(ref, blur) / max(1, len(ref)), 0)
    prior = np.ones((n, U)) / U
    has_e = np.zeros(n, bool)
    for k, r in enumerate(rows.itertuples()):
        if r.lat == r.lat and r.lat is not None:
            p = eco.prior(union.taxa, r.lat, r.lon, int(r.month) if r.month == r.month else None,
                          r.hour_local if r.hour_local == r.hour_local else None)
            if p is not None:
                prior[k], has_e[k] = p, True
    log(f"fusion: ecological prior for {has_e.sum()} observations")

    va, te = split == "val", split == "test"
    rf = ReliabilityFusion()
    fit_info = rf.fit({"image": Ei[va], "audio": Ea[va]}, {"image": Fi[va], "audio": Fa[va]}, prior[va], y[va])
    rf_noq = ReliabilityFusion()
    Fz = {"image": np.c_[Fi[:, :1], np.zeros(n)], "audio": np.c_[Fa[:, :1], np.zeros(n)]}
    rf_noq.fit({"image": Ei[va], "audio": Ea[va]}, {m: v[va] for m, v in Fz.items()}, prior[va], y[va])

    # ---- embedding-level fusion (trained on the training split with modality dropout) -------------------------------
    D_i, D_a = vs["emb"].shape[1], as_["emb"].shape[1]
    Xi, Xa = np.zeros((n, D_i), np.float32), np.zeros((n, D_a), np.float32)
    for k, o in enumerate(ids):
        if o in vi:
            Xi[k] = vs["emb"][vi[o]]
        if o in ai:
            Xa[k] = as_["emb"][ai[o]]
    tr = split == "train"
    Xe, mu, sd = eco_vector(rows[tr])
    Xe_all, _, _ = eco_vector(rows, mu, sd)
    mask = np.c_[has_i, has_a, has_e].astype(np.float32)
    nets = {}
    for kind in ("feature_concat", "attention"):
        net, hist = train_embedding_fusion(kind, dict(img=Xi[tr], aud=Xa[tr], eco=Xe_all[tr], mask=mask[tr]), y[tr],
                                           dict(img=Xi[va], aud=Xa[va], eco=Xe_all[va], mask=mask[va]), y[va], U,
                                           epochs=max(8, int(30 * profile.epochs_scale)), log=log)
        nets[kind] = (net, hist)

    def emb_probs(kind, idx, m):
        net = nets[kind][0]
        with torch.no_grad():
            z = net(torch.tensor(Xi[idx]), torch.tensor(Xa[idx]), torch.tensor(Xe_all[idx]), torch.tensor(m))
        return softmax(z.numpy())

    # ---- evaluation: every modality combination on the same-event test set ----------------------------------------
    both = te & has_i & has_a
    combos = {"image_only": (1, 0, 0), "audio_only": (0, 1, 0), "image+audio": (1, 1, 0), "image+ecology": (1, 0, 1),
              "audio+ecology": (0, 1, 1), "image+audio+ecology": (1, 1, 1)}

    def evaluate_set(sel):
        res = {}
        idx = np.where(sel)[0]
        if not len(idx):
            return res
        yt = y[idx]
        for cname, (ui, ua, ue) in combos.items():
            r = {}
            E = {"image": Ei[idx] * ui, "audio": Ea[idx] * ua}
            F = {"image": Fi[idx], "audio": Fa[idx]}
            pr = prior[idx] if ue else None
            if ui and ua and not ue:
                r["naive_average"] = float((naive_average([Pi[idx], Pa[idx]]).argmax(1) == yt).mean())
                r["product_of_experts"] = float((product_of_experts([Ei[idx], Ea[idx]]).argmax(1) == yt).mean())
            p, _ = rf(E, F, pr, use_eco=bool(ue))
            r["reliability_fusion"] = float((p.argmax(1) == yt).mean())
            p2, _ = rf_noq(E, {m: Fz[m][idx] for m in Fz}, pr, use_eco=bool(ue))
            r["reliability_without_quality"] = float((p2.argmax(1) == yt).mean())
            m = np.c_[np.full(len(idx), ui) * has_i[idx], np.full(len(idx), ua) * has_a[idx],
                      np.full(len(idx), ue) * has_e[idx]].astype(np.float32)
            for kind in nets:
                r[kind] = float((emb_probs(kind, idx, m).argmax(1) == yt).mean())
            res[cname] = r
        return res

    out = dict(version=version, union_species=U, image_species=len(vm.labels.taxa), audio_species=len(am.labels.taxa),
               reliability_params=fit_info, same_event_test=dict(n=int(both.sum()), results=evaluate_set(both)),
               single_modality_test={})
    for name, sel, comb in (("image_only_all_test", te & has_i, "image_only"), ("audio_only_all_test", te & has_a, "audio_only"),
                            ("image+ecology_all_test", te & has_i & has_e, "image+ecology"),
                            ("audio+ecology_all_test", te & has_a & has_e, "audio+ecology")):
        r = evaluate_set(sel)
        out["single_modality_test"][name] = dict(n=int(sel.sum()), results=r.get(comb))
    # ecology-only: candidate suggestion, never a detection
    eo = np.where(te & has_e)[0]
    if len(eo):
        rank = np.argsort(-prior[eo], 1)
        out["ecology_only_candidates"] = dict(n=len(eo), true_species_in_top5=float(np.mean([y[i] in rank[k, :5] for k, i in enumerate(eo)])),
                                              true_species_in_top10=float(np.mean([y[i] in rank[k, :10] for k, i in enumerate(eo)])),
                                              chance_top5=5 / U, note="ecology alone gives candidates, not identifications")
    # conflicts on same-event test observations
    kinds = {}
    for k in np.where(both)[0]:
        c = conflict(Pa[k], Pi[k], union, conf_thr=0.5, qa=Fa[k, 1], qi=Fi[k, 1])
        key = c.get("kind", "agree" if not c["conflict"] else "other")
        kinds[key] = kinds.get(key, 0) + 1
    out["same_event_conflicts"] = kinds
    out["training_history"] = {k: v[1] for k, v in nets.items()}
    sel = out["same_event_test"]["results"].get("image+audio+ecology", {})
    best = max(sel, key=sel.get) if sel else "reliability_fusion"
    out["selected"] = "reliability_fusion"
    out["selection_note"] = ("the deployed fusion is reliability_fusion: interpretable per-modality weights, coverage-aware, "
                             f"fitted on validation; the best method on the same-event test set was {best}")
    d = CKPT / "fusion" / version
    d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(reliability=rf.state(), union=union.to_dict(), image_version=vm.version, audio_versions=am.versions,
                    ecology_version=eco_v, img_quality_ref=ref.tolist(), eco_mu=mu.to_dict(), eco_sd=sd.to_dict(),
                    attention=nets["attention"][0].state_dict(), concat=nets["feature_concat"][0].state_dict(),
                    dims=dict(img=D_i, aud=D_a, eco=Xe_all.shape[1], n=U)), d / "model.pt")
    metrics = dict(same_event_n=int(both.sum()), **{f"{c}/{m}": v for c, r in out["same_event_test"]["results"].items()
                                                    for m, v in r.items()})
    registry.register("fusion", version, metrics, None, promote=True, note="train-fusion")
    out["seconds"] = round(time.time() - t0)
    (REPORTS / "training").mkdir(parents=True, exist_ok=True)
    dump(out, REPORTS / "training" / "fusion.json")
    log(f"fusion: same-event test n={both.sum()} {out['same_event_test']['results'].get('image+audio', {})}")
    return True


_fusion_cache: dict = {}


def load_fusion():
    import torch

    from ..ml.audio.perch import ModelUnavailable

    v = registry.champion("fusion")
    if not v:
        raise ModelUnavailable("no fusion model is registered; run `make train-fusion`")
    if v not in _fusion_cache:
        st = torch.load(CKPT / "fusion" / v / "model.pt", map_location="cpu", weights_only=False)
        u = st["union"]
        union = LabelUnion.__new__(LabelUnion)
        union.taxa = u["taxa"]
        union.index = {t: i for i, t in enumerate(union.taxa)}
        union.cover = {m: np.isin(np.arange(len(union.taxa)), c) for m, c in u["cover"].items()}
        union.maps = {m: np.array(c) for m, c in u["cover"].items()}
        _fusion_cache.clear()
        _fusion_cache[v] = dict(rf=ReliabilityFusion.from_state(st["reliability"]), union=union,
                                img_quality_ref=np.array(st["img_quality_ref"]), version=v, state=st)
    return _fusion_cache[v]
