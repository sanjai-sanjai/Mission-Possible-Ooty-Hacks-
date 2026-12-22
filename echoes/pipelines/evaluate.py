"""Evaluation beyond the per-model reports: confidence intervals, noise robustness, overlapping calls, image
degradation, decision behaviour under degraded input, and latency / memory benchmarks.

All inputs are held-out test data. Noise and overlap mixtures are synthetic combinations of REAL test recordings and
REAL ESC-50 test-fold clips, labelled synthetic in the report; image degradations are applied to real test photos.
Nothing here is used to choose a model or a threshold.
"""
from __future__ import annotations

import time

import numpy as np

from ..config import REPORTS
from ..ml.calibration import softmax
from ..ml.training import bootstrap_ci
from ..utils.logs import log
from .scores import dump

EV = REPORTS / "evaluation"
SNRS = [-5, 0, 5, 10, 20]
NOISE_GROUPS = ("geophony", "human", "machine")


def _groups(obs_ids) -> np.ndarray:
    from ..ml.data import observations

    df = observations()
    g = dict(zip(df.observation_id.astype(str), df.group.astype(str)))
    return np.array([g.get(o, o) for o in obs_ids])


def confidence_intervals() -> dict:
    from sklearn.metrics import f1_score

    from .scores import audio_scores, vision_scores

    out = {}
    for name, fn in (("image", vision_scores), ("audio", audio_scores)):
        try:
            s = fn()
        except Exception as e:
            out[name] = dict(error=repr(e))
            continue
        te = (s["split"] == "test") & (s["y"] >= 0)
        y, p = s["y"][te], s["logits"][te].argmax(1)
        g = _groups(s["observation_id"][te])
        n = s["logits"].shape[1]
        top1 = float((p == y).mean())
        f1 = float(f1_score(y, p, average="macro", labels=list(range(n)), zero_division=0))
        out[name] = dict(n=int(te.sum()), observer_groups=int(len(set(g))), top1=top1,
                         top1_ci95=bootstrap_ci(lambda i: float((p[i] == y[i]).mean()), g, 500),
                         macro_f1=f1, macro_f1_ci95=bootstrap_ci(
                             lambda i: float(f1_score(y[i], p[i], average="macro", labels=list(range(n)), zero_division=0)), g, 300),
                         method="group bootstrap over observer / near-duplicate groups (whole groups resampled)")
    return out


def _decide_many(modality, logits, emb, T, bio=None, p_correct=None):
    from ..pipelines.openset import load_policy

    pol, sc = load_policy()
    P, S = pol[modality], sc[modality]
    nov = P.novelty(S.scores(logits, emb))
    conf = softmax(logits, T).max(1)
    cats = [P.decide(float(nov[i]), float(conf[i]), None if bio is None else float(bio[i]),
                     None if p_correct is None else float(p_correct[i]))[0] for i in range(len(logits))]
    from collections import Counter

    c = Counter(cats)
    return {k: c.get(k, 0) / max(1, len(cats)) for k in
            ("KNOWN_SPECIES", "UNFAMILIAR_BIOLOGICAL_PATTERN", "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION",
             "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE")}


def audio_robustness(profile) -> dict:
    import torch

    from ..ml.audio import mixtures as mx
    from ..ml.audio.io import spectral_denoise
    from ..ml.audio.model import AudioModel
    from ..ml.audio.perch import Perch
    from ..ml.data import audio_data, esc50_data
    from ..ml.training import pool_bag

    am, perch = AudioModel.get(), Perch.get()
    ad = audio_data(min_train=1)
    idx = am.labels.index
    rows = ad.rows
    te = [i for i in range(len(rows)) if rows.split[i] == "test" and int(rows.taxon_id[i]) in idx]
    rng = np.random.default_rng(11)
    n_rec = int((profile.extra or {}).get("eval_audio_recordings", 120))
    te = list(rng.permutation(te)[:n_rec])
    esc, _, _ = esc50_data()
    noise = [r for r in esc.itertuples() if r.split == "test" and r.group in NOISE_GROUPS]
    t0 = time.time()
    sig = {i: mx.loudest_window(rows.sound_path[i]) for i in te}
    te = [i for i in te if sig[i] is not None]
    y = np.array([idx[int(rows.taxon_id[i])] for i in te])

    def species_top1(W):
        e = perch.run(np.stack(W))
        w = am.windows(e)
        return (w["species_logits"].argmax(1) == y).astype(float), w["activity"], e, w["species_logits"]

    clean_ok, clean_act, _, _ = species_top1([sig[i] for i in te])
    res = dict(n_recordings=len(te), snrs=SNRS, clean_top1=float(clean_ok.mean()),
               clean_activity_detected=float(np.mean(clean_act >= am.act_threshold)), by_noise={}, denoised={}, decisions={},
               synthetic=True, construction="loudest 5 s window of each test recording + one ESC-50 test-fold clip per mixture")
    grp_of = {}
    for snr in SNRS:
        W, Wd, G = [], [], []
        for k, i in enumerate(te):
            r = noise[int(rng.integers(len(noise)))]
            ne = mx.esc_clip(r.id)
            m = mx.mix_at_snr(sig[i], ne, snr)
            W.append(m)
            Wd.append(spectral_denoise(m).astype(np.float32))
            G.append(r.group)
        ok, act, e, lg = species_top1(W)
        okd, actd, _, _ = species_top1(Wd)
        G = np.array(G)
        for g in NOISE_GROUPS:
            sel = G == g
            res["by_noise"].setdefault(g, []).append(dict(snr=snr, top1=float(ok[sel].mean()) if sel.any() else None, n=int(sel.sum()),
                                                          activity_detected=float(np.mean(act[sel] >= am.act_threshold)) if sel.any() else None))
        res["by_noise"].setdefault("all", []).append(dict(snr=snr, top1=float(ok.mean()), n=len(ok),
                                                          activity_detected=float(np.mean(act >= am.act_threshold))))
        res["denoised"].setdefault("all", []).append(dict(snr=snr, top1=float(okd.mean()), activity_detected=float(np.mean(actd >= am.act_threshold))))
        try:
            res["decisions"][str(snr)] = _decide_many("audio", lg, e, am.T, bio=act)
        except Exception as ex:
            res["decisions"][str(snr)] = dict(error=repr(ex))
        log(f"eval audio SNR {snr:+d} dB: top-1 {ok.mean():.3f} (denoised {okd.mean():.3f}), clean {clean_ok.mean():.3f}")
    # pure noise clips: are they rejected as non-biological?
    NW = [mx.esc_clip(r.id) for r in noise]
    NW = [w for w in NW if w is not None]
    ne = perch.run(np.stack(NW))
    nw = am.windows(ne)
    res["pure_noise_clips"] = dict(n=len(NW), flagged_non_biological=float(np.mean(nw["activity"] < am.act_threshold)))
    # overlapping calls of two species (multi-label): are both found?
    pairs, hit_both, hit_a, hit_b = 0, 0, 0, 0
    over = []
    for _ in range(min(200, 2 * len(te))):
        a, b = rng.choice(len(te), 2, replace=False)
        if y[a] == y[b]:
            continue
        over.append((a, b, mx.overlap(sig[te[a]], sig[te[b]], float(rng.uniform(-6, 0)), float(rng.uniform(0, 2.5)))))
    if over:
        e = perch.run(np.stack([o[2] for o in over]))
        sp = am.windows(e)["species_prob"]
        for (a, b, _), s in zip(over, sp):
            top2 = set(np.argsort(-s)[:2])
            pairs += 1
            hit_a += y[a] in top2
            hit_b += y[b] in top2
            hit_both += (y[a] in top2) and (y[b] in top2)
    res["overlap"] = dict(pairs=pairs, both_species_in_top2=hit_both / max(1, pairs), louder_species_in_top2=hit_a / max(1, pairs),
                          quieter_species_in_top2=hit_b / max(1, pairs), synthetic=True,
                          construction="two different-species test windows, second one 0 to -6 dB and shifted 0-2.5 s")
    res["seconds"] = round(time.time() - t0)
    return res


def image_robustness(profile) -> dict:
    from ..ml.vision.model import VisionModel
    from ..ml.vision.quality import degrade, load, quality_dict
    from .scores import vision_scores

    vm = VisionModel.get()
    vs = vision_scores()
    from ..ml.data import observations

    df = observations()
    df = df.set_index(df.observation_id.astype(str))
    te = np.where((vs["split"] == "test") & (vs["y"] >= 0))[0]
    rng = np.random.default_rng(13)
    n_img = int((profile.extra or {}).get("eval_images", 120))
    te = rng.permutation(te)[:n_img]
    paths = [df.loc[str(vs["observation_id"][i]), "photo_path"] for i in te]
    y = vs["y"][te]
    ims = []
    for p in paths:
        try:
            im = load(open(p, "rb").read())
            im.thumbnail((640, 640))
            ims.append(im)
        except Exception:
            ims.append(None)
    keep = [k for k, im in enumerate(ims) if im is not None]
    ims, y, te = [ims[k] for k in keep], y[keep], te[keep]
    clean = float((vs["logits"][te].argmax(1) == y).mean())
    import joblib

    from ..ml import registry
    from ..config import CKPT

    qv = registry.champion("novelty")
    qm = joblib.load(CKPT / "novelty" / qv / "image_quality.joblib")["model"] if qv and (CKPT / "novelty" / qv / "image_quality.joblib").exists() else None
    kinds = {"blur": [2, 6], "dark": [0.35, 0.15], "infrared": [1.0, 0.5], "occlusion": [0.3, 0.5], "lowres": [0.25, 0.1], "noise": [0.08, 0.2]}
    out = dict(n_images=len(ims), clean_top1=clean, decisions={}, t0=time.time())
    clean_dec = _decide_many("image", vs["logits"][te], vs["emb"][te], vm.T)
    out["decisions"]["clean"] = clean_dec
    del df
    # each condition is saved as it finishes; a re-run (e.g. after the process was stopped for low memory) reuses
    # saved conditions only when the model version and the exact photo sample are the same
    import json

    part = EV / "image_degradation.partial.json"
    key = dict(version=vm.version, images=[str(vs["observation_id"][i]) for i in te])
    done = {}
    if part.exists():
        try:
            pj = json.loads(part.read_text(encoding="utf8"))
            done = pj["rows"] if pj.get("key") == key else {}
        except (ValueError, KeyError):
            done = {}
    out["resumed_conditions"] = sorted(done)
    for kind, levels in kinds.items():
        rows = []
        for lv in levels:
            if f"{kind}:{lv}" in done:
                rows.append(done[f"{kind}:{lv}"])
                log(f"eval image {kind} {lv}: saved result reused (same model and photos)")
                continue
            D = [degrade(im, kind, lv, seed=k) for k, im in enumerate(ims)]
            lg, em = [], []
            for b in range(0, len(D), 16):
                o = vm.from_tokens(vm.tokens(D[b:b + 16]))
                lg.append(o["logits"])
                em.append(o["emb"])
            lg, em = np.concatenate(lg), np.concatenate(em)
            pc = None
            if qm is not None:
                q = [quality_dict(d) for d in D]
                conf = softmax(lg, vm.T).max(1)
                X = np.array([[np.log1p(max(x["blur_laplacian_var"], 0)), x["brightness"], x["contrast"], float(x["low_light"]),
                               float(x["monochrome"]), c] for x, c in zip(q, conf)])
                pc = qm.predict_proba(X)[:, 1]
            top1 = float((lg.argmax(1) == y).mean())
            dec = _decide_many("image", lg, em, vm.T, p_correct=pc)
            rows.append(dict(level=lv, top1=top1, mean_p_correct=None if pc is None else float(pc.mean()), decisions=dec))
            done[f"{kind}:{lv}"] = rows[-1]
            dump(dict(key=key, rows=done), part)
            log(f"eval image {kind} {lv}: top-1 {top1:.3f} (clean {clean:.3f}); known {dec['KNOWN_SPECIES']:.2f} ambiguous {dec['AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE']:.2f}")
        out[kind] = rows
    out["seconds"] = round(time.time() - out.pop("t0"))
    out["construction"] = "degradations applied to real held-out test photos (resized to 640 px first)"
    part.unlink(missing_ok=True)  # complete: the next run starts from scratch
    return out


def evaluate_all(profile, args):
    EV.mkdir(parents=True, exist_ok=True)
    only = set((args.only or "ci,audio,image").split(","))
    path = EV / "evaluation.json"
    import json

    rep = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    rep["profile"] = profile.name
    rep["final_metrics_allowed"] = profile.final_metrics_allowed
    for key, fn in (("ci", lambda: confidence_intervals()), ("audio", lambda: audio_robustness(profile)),
                    ("image", lambda: image_robustness(profile))):
        if key not in only:
            continue
        name = {"ci": "confidence_intervals", "audio": "audio_noise_robustness", "image": "image_degradation"}[key]
        try:
            rep[name] = fn()
        except Exception as e:
            log(f"evaluate {name} FAILED: {e!r}")
            rep[name] = dict(error=repr(e))
        dump(rep, path)
    log(f"evaluation written to {path}")
    return True


def benchmark(profile, args):
    import psutil
    from sqlalchemy import func, select

    from .. import db
    from ..ml.audio.perch import Perch
    from ..ml.vision.detector import Detector
    from ..ml.vision.model import VisionModel
    from PIL import Image

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    lat = {}

    def timeit(name, fn, n):
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1000)
        lat[name] = dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), n=n)

    vm, det, perch = VisionModel.get(), Detector.get(), Perch.get()
    rng = np.random.default_rng(0)
    im = Image.fromarray((rng.random((768, 1024, 3)) * 255).astype(np.uint8))  # timing only: content irrelevant
    w = (rng.standard_normal((8, 160000)) * 0.05).astype(np.float32)
    timeit("image: BioCLIP forward + species head (1 image)", lambda: vm.from_tokens(vm.tokens([im])), 10)
    from ..ml.vision.detector import detect_for_app

    timeit("image: animal/person detector (1 image)", lambda: detect_for_app(im, det), 10)
    timeit("audio: Perch 2 (8 windows = 40 s)", lambda: perch.run(w), 10)
    rep = dict(latency=lat, rss_after_models_mb=proc.memory_info().rss / 2**20, rss_before_mb=rss0 / 2**20,
               note="synthetic inputs are used only to time computation; accuracy is never measured on them")
    try:
        db.init_db()
        with db.session() as s:
            runs = s.execute(select(db.AgentTrace.run_id, func.sum(db.AgentTrace.duration_ms)).group_by(db.AgentTrace.run_id)).all()
        tot = [r[1] for r in runs if r[1]]
        if tot:
            rep["latency"]["full observation (sum of agent time, from traces)"] = dict(
                median_ms=float(np.median(tot)), p95_ms=float(np.percentile(tot, 95)), n=len(tot))
    except Exception as e:
        rep["trace_error"] = repr(e)
    import platform

    rep["hardware"] = dict(cpu=platform.processor(), cores=psutil.cpu_count(), ram_gb=psutil.virtual_memory().total / 2**30, gpu=None)
    EV.mkdir(parents=True, exist_ok=True)
    dump(rep, EV / "benchmark.json")
    log(f"benchmark: {lat}")
    return True
