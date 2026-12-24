"""Open-set recognition fitting (Agent 7) and confidence calibration comparison.

fit_open_set: novelty methods compared on validation (known validation vs unknown-validation species), the best
single method or rank ensemble selected on validation AUROC, thresholds fitted on validation, then evaluated once on
known test observations vs held-out unknown-test species (never used for any choice). Near-OOD (an unknown species
whose genus or family is known) and far-OOD are reported separately; environmental sound is a separate far set.

calibrate: temperature, Platt and isotonic calibration of top-1 confidence compared on test after fitting on
validation, plus reliability tables and risk-coverage curves.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, REPORTS
from ..ml import registry
from ..ml.calibration import Isotonic, Platt, ece, risk_coverage, softmax
from ..ml.decision import (AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR, ModalityPolicy, fit_confidence_threshold, fit_youden,
                           four_way_report)
from ..ml.openset import NoveltyScorer, auroc, evaluate
from ..utils.logs import log
from .scores import audio_p_correct, audio_scores, dump, esc_scores, vision_scores

OS_DIR = REPORTS / "openset"


def _version():
    return time.strftime("v%Y%m%d-%H%M%S")


def _near_far(rows_taxa, unk_mask, labels) -> np.ndarray:
    """True where an unknown species shares its genus or family with a known species (near out-of-distribution)."""
    from ..ml.datasets import taxonomy as tx

    gen, fam = set(labels.genus), set(labels.family)
    out = np.zeros(len(rows_taxa), bool)
    for i in np.where(unk_mask)[0]:
        lin = tx.lineage(int(rows_taxa[i]))
        out[i] = lin.get("genus") in gen or lin.get("family") in fam
    return out


def _select(scorer_scores: dict, kv: np.ndarray, uv: np.ndarray) -> tuple[list, dict]:
    per = {m: auroc(s[kv], s[uv]) for m, s in scorer_scores.items()}
    ranked = sorted(per, key=lambda m: -per[m])
    best, best_auc = [ranked[0]], per[ranked[0]]
    for k in (2, 3, 4):
        ms = ranked[:k]
        ref = {m: np.sort(scorer_scores[m][kv]) for m in ms}
        ens = np.mean([np.searchsorted(ref[m], scorer_scores[m]) / len(ref[m]) for m in ms], 0)
        a = auroc(ens[kv], ens[uv])
        if a > best_auc + 1e-4:
            best, best_auc = ms, a
    return best, dict(per_method_val_auroc=per, selected=best, selected_val_auroc=best_auc)


def _fit_modality(name, s, labels, T, extra_noise=None, bio=None, bio_thr=None, p_correct=None, qfit=None) -> dict:
    split, y = s["split"], s["y"]
    n = len(labels.taxa)
    tr = (split == "train") & (y >= 0)
    kv, kt = (split == "val") & (y >= 0), (split == "test") & (y >= 0)
    uv, ut = split == "unknown_val", split == "unknown_test"
    xr = (split == "xregion_test") & (y >= 0)
    sc = NoveltyScorer().fit(s["emb"][tr], y[tr], n, k=10, T=T)
    allsc = sc.scores(s["logits"], s["emb"])
    methods, sel = _select(allsc, kv, uv)
    pol = ModalityPolicy(modality=name, novelty_methods=methods,
                         novelty_ref={m: np.sort(allsc[m][kv]).tolist() for m in methods},
                         t_unknown=0.0, c_known=0.0, bio_threshold=bio_thr, p_correct_min=None)
    nov = pol.novelty(allsc)
    pol.t_unknown = fit_youden(nov[kv], nov[uv])
    p = softmax(s["logits"], T)
    conf, pred = p.max(1), p.argmax(1)
    correct = pred == y
    cthr = fit_confidence_threshold(conf[kv], correct[kv], 0.9)
    pol.c_known = cthr["threshold"]
    if p_correct is not None:
        ok = kv & correct
        pol.p_correct_min = float(np.percentile(p_correct[ok], 5)) if ok.sum() >= 20 else None
    pol.fitted_on = dict(known_val=int(kv.sum()), unknown_val=int(uv.sum()), train_reference=int(tr.sum()),
                         confidence_rule=cthr, temperature=T)

    # ---- evaluation on test (no choices made here) ------------------------------------------------------------------
    rep = dict(selection=sel, policy=dict(t_unknown=pol.t_unknown, c_known=pol.c_known, p_correct_min=pol.p_correct_min,
                                          bio_threshold=pol.bio_threshold, methods=methods))
    rep["test_per_method"] = {m: evaluate(v[kt], correct[kt], v[ut], float(np.quantile(v[kv], 0.95)))
                              for m, v in allsc.items()}
    rep["test_selected"] = evaluate(nov[kt], correct[kt], nov[ut], pol.t_unknown)
    near = _near_far(s["taxon_id"], ut, labels)
    if near.any():
        rep["test_near_ood_auroc"] = auroc(nov[kt], nov[ut & near])
        rep["test_near_ood_n"] = int((ut & near).sum())
    if (ut & ~near).any():
        rep["test_far_ood_auroc"] = auroc(nov[kt], nov[ut & ~near])
        rep["test_far_ood_n"] = int((ut & ~near).sum())
    if xr.any():
        rep["xregion_known_flagged_unknown_rate"] = float(np.mean(nov[xr] > pol.t_unknown))
        rep["xregion_top1"] = float(correct[xr].mean())
    # closed-set vs open-set on the mixed test pool
    pool = kt | ut
    closed_acc = float(np.mean(np.where(ut[pool], False, correct[pool])))
    dec = []
    for i in np.where(pool)[0]:
        b = None if bio is None else float(bio[i])
        q = None if p_correct is None else float(p_correct[i])
        dec.append(pol.decide(float(nov[i]), float(conf[i]), b, q)[0])
    dec = np.array(dec)
    truth = np.where(ut[pool], UNFAMILIAR, KNOWN)
    open_correct = ((truth == KNOWN) & (dec == KNOWN) & correct[pool]) | ((truth == UNFAMILIAR) & (dec == UNFAMILIAR))
    rep["closed_vs_open"] = dict(
        closed_set_accuracy_mixed_pool=closed_acc,
        open_set_accuracy_when_decided=float(open_correct[dec != AMBIGUOUS].mean()) if (dec != AMBIGUOUS).any() else None,
        open_set_abstention=float(np.mean(dec == AMBIGUOUS)),
        unknowns_forced_into_a_known_name_closed=1.0,  # a closed-set classifier always names a known species
        unknowns_named_as_known_open=float(np.mean(dec[truth == UNFAMILIAR] == KNOWN)) if (truth == UNFAMILIAR).any() else None,
        accepted_known_accuracy=float(correct[pool][(dec == KNOWN) & (truth == KNOWN)].mean())
        if ((dec == KNOWN) & (truth == KNOWN)).any() else None)
    true_l, pred_l = list(truth), list(dec)
    if extra_noise is not None:  # environmental sound clips as the noise class
        for nv, cf, b in zip(*extra_noise):
            true_l.append(NOISE)
            pred_l.append(pol.decide(float(nv), float(cf), b, None)[0])
    rep["four_way_test"] = four_way_report(true_l, pred_l)
    log(f"open-set {name}: selected {methods} val AUROC {sel['selected_val_auroc']:.3f}; test AUROC "
        f"{rep['test_selected']['auroc']:.3f} FPR95 {rep['test_selected']['fpr95']:.3f} "
        f"unknown F1 {rep['test_selected']['unknown_f1']:.3f}")
    return dict(policy=pol, scorer=sc, report=rep)


def _image_quality_model(vs, T):
    """P(top-1 correct | measured image quality, calibrated confidence), fitted on validation knowns."""
    from sklearn.linear_model import LogisticRegression

    from ..ml.data import observations

    df = observations().set_index("observation_id")
    cols = ["img_blur", "img_brightness", "img_contrast", "img_low_light", "img_monochrome"]
    q = df.reindex(vs["observation_id"])[cols].astype(float).fillna(0).values
    q[:, 0] = np.log1p(np.maximum(q[:, 0], 0))
    p = softmax(vs["logits"], T)
    X = np.c_[q, p.max(1)]
    kv = (vs["split"] == "val") & (vs["y"] >= 0)
    yv = (p.argmax(1) == vs["y"]).astype(int)
    if kv.sum() < 30 or len(set(yv[kv])) < 2:
        return None, None, cols
    m = LogisticRegression(max_iter=2000).fit(X[kv], yv[kv])
    return m, m.predict_proba(X)[:, 1], cols


def fit_open_set(profile, args):
    import joblib

    t0 = time.time()
    version = _version()
    out, saved = {}, {}
    d = CKPT / "novelty" / version
    d.mkdir(parents=True, exist_ok=True)
    # ---- images ------------------------------------------------------------------------------------------------------
    try:
        vs = vision_scores()
        from ..ml.vision.model import VisionModel

        vm = VisionModel.get()
        qm, pc, qcols = _image_quality_model(vs, vm.T)
        img_bio, img_bio_thr = None, None
        r = _fit_modality("image", vs, vm.labels, vm.T, bio=img_bio, bio_thr=img_bio_thr, p_correct=pc)
        if qm is not None:
            joblib.dump(dict(model=qm, features=qcols + ["calibrated_confidence"]), d / "image_quality.joblib")
            kt = (vs["split"] == "test") & (vs["y"] >= 0)
            corr = (softmax(vs["logits"], vm.T).argmax(1) == vs["y"])[kt]
            from sklearn.metrics import roc_auc_score

            r["report"]["image_quality_estimator_test_auroc"] = float(roc_auc_score(corr, pc[kt])) if len(set(corr)) > 1 else None
        out["image"] = r["report"]
        saved["image"] = r["policy"].to_dict()
        np.savez(d / "image_scorer.npz", train=r["scorer"].train, mu=r["scorer"].mu, prec=r["scorer"].prec,
                 k=r["scorer"].k, T=r["scorer"].T, n=r["scorer"].n, model_version=vm.version)
    except Exception as e:
        log(f"open-set image FAILED: {e!r}")
        out["image"] = dict(error=repr(e))
    # ---- audio -------------------------------------------------------------------------------------------------------
    try:
        from ..ml.audio.model import AudioModel

        am = AudioModel.get()
        s = audio_scores()
        p = softmax(s["logits"], am.T)
        pc = audio_p_correct(am, s, p.max(1))
        es = esc_scores()
        r = _fit_modality("audio", s, am.labels, am.T, bio=s["activity_max"], bio_thr=am.act_threshold, p_correct=pc)
        # environmental noise test clips (geophony, human, machine; test fold) as the noise class
        noise_t = (es["split"] == "test") & np.isin(es["group"], ["geophony", "human", "machine"])
        ns = r["scorer"].scores(es["logits"][noise_t], es["emb"][noise_t])
        nov = r["policy"].novelty(ns)
        conf = softmax(es["logits"][noise_t], am.T).max(1)
        true_l, pred_l = [], []
        for nv, cf, b in zip(nov, conf, es["activity"][noise_t]):
            true_l.append(NOISE)
            pred_l.append(r["policy"].decide(float(nv), float(cf), float(b), None)[0])
        # rebuild the four-way table with the noise clips included
        split, y = s["split"], s["y"]
        kt, ut = (split == "test") & (y >= 0), split == "unknown_test"
        nv_all = r["policy"].novelty(r["scorer"].scores(s["logits"], s["emb"]))
        for i in np.where(kt | ut)[0]:
            true_l.append(UNFAMILIAR if ut[i] else KNOWN)
            pred_l.append(r["policy"].decide(float(nv_all[i]), float(p.max(1)[i]), float(s["activity_max"][i]),
                                             None if pc is None else float(pc[i]))[0])
        r["report"]["four_way_test"] = four_way_report(true_l, pred_l)
        r["report"]["noise_test_clips"] = int(noise_t.sum())
        r["report"]["noise_far_ood_auroc_vs_known"] = auroc(nv_all[kt], nov)
        out["audio"] = r["report"]
        saved["audio"] = r["policy"].to_dict()
        np.savez(d / "audio_scorer.npz", train=r["scorer"].train, mu=r["scorer"].mu, prec=r["scorer"].prec,
                 k=r["scorer"].k, T=r["scorer"].T, n=r["scorer"].n, model_version=json.dumps(am.versions))
    except Exception as e:
        log(f"open-set audio FAILED: {e!r}")
        out["audio"] = dict(error=repr(e))
    (d / "policy.json").write_text(json.dumps(saved, indent=1), encoding="utf8")
    metrics = {m: {k: v for k, v in (out[m].get("test_selected") or {}).items()} for m in out}
    (d / "card.json").write_text(json.dumps(dict(name="novelty", version=version, metrics=metrics,
                                                 note="thresholds fitted on validation; metrics on held-out test species"),
                                            indent=1), encoding="utf8")
    registry.register("novelty", version, metrics, None, promote=True, note="fit-open-set")
    OS_DIR.mkdir(parents=True, exist_ok=True)
    dump(dict(version=version, seconds=round(time.time() - t0), **out), OS_DIR / "openset.json")
    return True


_policy: dict = {}  # the version in use, kept in memory: it is needed for every animal in every picture


def load_policy(version: str | None = None) -> tuple[dict, dict]:
    """Champion decision policies and novelty scorers per modality (raises if none is registered)."""
    from ..ml.audio.perch import ModelUnavailable

    version = version or registry.champion("novelty")
    if not version:
        raise ModelUnavailable("no open-set policy is registered; run `make fit-open-set`")
    d = CKPT / "novelty" / version
    key = (version, (d / "policy.json").stat().st_mtime_ns)
    if _policy.get("key") != key:
        _policy.update(key=key, value=_read_policy(d))
    return _policy["value"]


def _read_policy(d) -> tuple[dict, dict]:
    pol = {m: ModalityPolicy.from_dict(v) for m, v in json.loads((d / "policy.json").read_text(encoding="utf8")).items()}
    scorers = {}
    for m in pol:
        f = d / f"{m}_scorer.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            s = NoveltyScorer()
            s.train, s.mu, s.prec, s.k, s.T, s.n = z["train"], z["mu"], z["prec"], int(z["k"]), float(z["T"]), int(z["n"])
            s.proto = s.mu / (np.linalg.norm(s.mu, axis=1, keepdims=True) + 1e-9)
            scorers[m] = s
    return pol, scorers


# =============================================================== calibration =========================================
def _cal_compare(logits, y, T, kv, kt) -> dict:
    p_raw = softmax(logits, 1.0)
    p_t = softmax(logits, T)
    out = {}
    for name, conf_v, conf_t in (("uncalibrated", p_raw.max(1)[kv], p_raw.max(1)[kt]),
                                 ("temperature", p_t.max(1)[kv], p_t.max(1)[kt])):
        corr_t = (p_raw.argmax(1) == y)[kt].astype(float)
        e, table = ece(conf_t, corr_t)
        out[name] = dict(ece=e, brier_top1=float(np.mean((conf_t - corr_t) ** 2)), reliability=table)
    corr_v = (p_raw.argmax(1) == y)[kv].astype(int)
    corr_t = (p_raw.argmax(1) == y)[kt].astype(float)
    for name, cal in (("platt", Platt()), ("isotonic", Isotonic())):
        if len(set(corr_v)) < 2:
            continue
        cal.fit(p_raw.max(1)[kv], corr_v)
        c = np.clip(cal(p_raw.max(1)[kt]), 1e-6, 1 - 1e-6)
        e, table = ece(c, corr_t)
        out[name] = dict(ece=e, brier_top1=float(np.mean((c - corr_t) ** 2)), reliability=table)
    nll_t = float(-np.mean(np.log(np.clip(p_t[kt][np.arange(kt.sum()), y[kt]], 1e-12, 1))))
    nll_r = float(-np.mean(np.log(np.clip(p_raw[kt][np.arange(kt.sum()), y[kt]], 1e-12, 1))))
    out["nll"] = dict(uncalibrated=nll_r, temperature=nll_t, T=T)
    out["risk_coverage_temperature"] = risk_coverage(p_t.max(1)[kt], corr_t)
    out["selected"] = min((k for k in ("temperature", "platt", "isotonic") if k in out), key=lambda k: out[k]["ece"])
    out["note"] = ("fitted on validation, measured on test; Platt/isotonic recalibrate top-1 confidence only. 'selected' is the "
                   "lowest TEST ECE, a comparison label only: the live system uses temperature scaling (fitted on validation)")
    return out


def calibrate(profile, args):
    out = {}
    try:
        from ..ml.vision.model import VisionModel

        vm = VisionModel.get()
        vs = vision_scores()
        kv, kt = (vs["split"] == "val") & (vs["y"] >= 0), (vs["split"] == "test") & (vs["y"] >= 0)
        out["image"] = _cal_compare(vs["logits"], vs["y"], vm.T, kv, kt)
    except Exception as e:
        out["image"] = dict(error=repr(e))
    try:
        from ..ml.audio.model import AudioModel

        am = AudioModel.get()
        s = audio_scores()
        kv, kt = (s["split"] == "val") & (s["y"] >= 0), (s["split"] == "test") & (s["y"] >= 0)
        out["audio"] = _cal_compare(s["logits"], s["y"], am.T, kv, kt)
    except Exception as e:
        out["audio"] = dict(error=repr(e))
    REPORTS.mkdir(parents=True, exist_ok=True)
    dump(out, REPORTS / "calibration.json")
    for m, r in out.items():
        if "selected" in r:
            log(f"calibration {m}: ECE uncalibrated {r['uncalibrated']['ece']:.3f} -> temperature "
                f"{r['temperature']['ece']:.3f}; best {r['selected']}")
    return True
