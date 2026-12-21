"""Training entry points. Every run writes a report (config, data versions, sample counts, hardware, loss history,
validation metrics) and registers checkpoints in the model registry. Nothing here is simulated."""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, MANIFESTS, REPORTS
from ..ml import registry
from ..ml.calibration import (binary_calibration_compare, calibration_report, conformal_report, conformal_threshold,
                              fit_temperature, risk_coverage, softmax)
from ..ml.data import ESC_GROUP_CLASSES, audio_data, esc50_data, vision_data
from ..ml.training import (FitResult, bag_logits, cls_metrics, confusion, fit_classifier, fit_mil, hardware, make_head,
                           make_loss, predict, save_checkpoint, seed_all)
from ..utils.logs import log

TR = REPORTS / "training"


def _version() -> str:
    return time.strftime("v%Y%m%d-%H%M%S")


def _report(name: str, d: dict):
    TR.mkdir(parents=True, exist_ok=True)
    d = dict(d, hardware=hardware(), split_manifest=json.loads((MANIFESTS / "splits.json").read_text(encoding="utf8"))["hashes"])
    (TR / f"{name}.json").write_text(json.dumps(d, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                     encoding="utf8")


def _state(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def rec_embedding(bag: np.ndarray, win_db: np.ndarray, k: int = 3) -> np.ndarray:
    """Recording embedding: mean of its k loudest windows (where the calls usually are)."""
    o = np.argsort(-win_db)[:k]
    return bag[o].mean(0)


def mean_ap(Y: np.ndarray, S: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    aps = [average_precision_score(Y[:, c], S[:, c]) for c in range(Y.shape[1]) if 0 < Y[:, c].sum() < len(Y)]
    return float(np.mean(aps)) if aps else float("nan")


def fit_multilabel(Xtr, Ytr, Xva, Yva, hidden=256, epochs=80, lr=2e-3, wd=1e-3, seed=0, patience=12) -> FitResult:
    import torch
    import torch.nn.functional as F

    seed_all(seed)
    t0 = time.time()
    model = make_head(Xtr.shape[1], Ytr.shape[1], hidden, 0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt, Yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    Xv = torch.tensor(Xva, dtype=torch.float32)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=128, shuffle=True)
    best, state, bad, hist, best_ep = -1, None, 0, [], 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            s = model(Xv).numpy()
        score = mean_ap(Yva, s)
        hist.append(dict(epoch=ep, val_map=score))
        if score > best + 1e-5:
            best, state, bad, best_ep = score, _state(model), 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return FitResult(model=model, history=hist, best_epoch=best_ep, seconds=time.time() - t0)


# =============================================================== AUDIO ==============================================
def train_audio(profile, args):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from ..ml.audio import mixtures
    from ..ml.audio.perch import Perch

    t0 = time.time()
    version = _version()
    ad = audio_data(min_train=8)
    ls, n = ad.ls, len(ad.ls.taxa)
    rows, split = ad.rows, ad.rows.split.values
    tr = np.where((split == "train") & (ad.y >= 0))[0]
    va = np.where((split == "val") & (ad.y >= 0))[0]
    te = np.where((split == "test") & (ad.y >= 0))[0]
    log(f"audio: {n} species; recordings train {len(tr)} val {len(va)} test {len(te)}")
    esc, Xe, ye = esc50_data()
    es = esc.split.values
    perch = Perch.get()

    def recs(idx):
        return [dict(sound_path=rows.sound_path[i], label=int(ad.y[i]), taxon_id=int(rows.taxon_id[i])) for i in idx]

    def noise_rows(s):
        return [dict(id=r.id, group=r.group) for r in esc.itertuples() if r.split == s and r.group in ("geophony", "human", "machine")]

    scale = 1.0 if profile.final_metrics_allowed else 0.1
    mix = {s: mixtures.build("noise", s, recs(idx), noise_rows(s), n=int(m * scale), seed=k + 1, perch=perch, log=log)
           for k, (s, idx, m) in enumerate((("train", tr, 1200), ("val", va, 300)))}

    # ---- environmental sound classifier: multi-label over wildlife / domestic / geophony / human / machine ----------
    G = len(ESC_GROUP_CLASSES)

    def onehot(idx):
        Y = np.zeros((len(idx), G))
        Y[np.arange(len(idx)), idx] = 1
        return Y

    loud = np.stack([rec_embedding(b, d, 1) for b, d in zip(ad.bags, ad.win_db)])

    def env_set(esc_split, rec_idx, mx):
        X = [Xe[es == esc_split], loud[rec_idx], mx["emb"]]
        Y = [onehot(ye[es == esc_split]), onehot(np.zeros(len(rec_idx), int))]
        Ym = np.zeros((len(mx["meta"]), G))
        for i, m in enumerate(mx["meta"]):
            Ym[i, 0] = 1
            Ym[i, ESC_GROUP_CLASSES.index(m["noise_group"])] = 1
        Y.append(Ym)
        return np.concatenate(X), np.concatenate(Y)

    Xtr_e, Ytr_e = env_set("train", tr, mix["train"])
    Xva_e, Yva_e = env_set("val", va, mix["val"])
    env_fit = fit_multilabel(Xtr_e, Ytr_e, Xva_e, Yva_e)
    st = es == "test"
    s_test = predict(env_fit.model, Xe[st])
    from sklearn.metrics import average_precision_score

    env_metrics = dict(
        esc50_test_clips=int(st.sum()), per_group_ap={g: float(average_precision_score((ye[st] == i).astype(int), s_test[:, i]))
                                                      for i, g in enumerate(ESC_GROUP_CLASSES) if (ye[st] == i).any()},
        esc50_test_group_accuracy=float((s_test.argmax(1) == ye[st]).mean()),
        val_map=float(max(h["val_map"] for h in env_fit.history)), epochs=len(env_fit.history), train_rows=len(Xtr_e),
        train_rows_synthetic=len(mix["train"]["meta"]))
    log(f"audio env classifier: ESC-50 test group accuracy {env_metrics['esc50_test_group_accuracy']:.3f}")

    # ---- biological activity detector (binary; animal sound present) -----------------------------------------------
    ybio_tr = (Ytr_e[:, 0] + Ytr_e[:, 1] > 0).astype(int)
    ybio_va = (Yva_e[:, 0] + Yva_e[:, 1] > 0).astype(int)
    act_fit = fit_classifier(Xtr_e, ybio_tr, Xva_e, ybio_va, 2, loss="ce_weighted", hidden=256, epochs=60)
    s_va = softmax(predict(act_fit.model, Xva_e))[:, 1]
    Xte_bio = np.concatenate([Xe[st], loud[te]])
    yte_bio = np.r_[(ye[st] <= 1).astype(int), np.ones(len(te), int)]
    s_te = softmax(predict(act_fit.model, Xte_bio))[:, 1]
    cand = np.linspace(0.05, 0.95, 91)
    j = [np.mean(s_va[ybio_va == 1] >= c) + np.mean(s_va[ybio_va == 0] < c) - 1 for c in cand]
    thr_bio = float(cand[int(np.argmax(j))])
    act_metrics = dict(test_auroc=float(roc_auc_score(yte_bio, s_te)), threshold=thr_bio,
                       test_recall_animal=float(np.mean(s_te[yte_bio == 1] >= thr_bio)),
                       test_specificity_noise=float(np.mean(s_te[yte_bio == 0] < thr_bio)),
                       calibration=binary_calibration_compare(s_va, ybio_va, s_te, yte_bio))
    log(f"audio activity detector: test AUROC {act_metrics['test_auroc']:.3f}")

    # ---- species recogniser: multi-label sigmoid heads, multiple-instance learning over 5 s windows -----------------
    def Y_of(idx):
        Y = np.zeros((len(idx), n))
        Y[np.arange(len(idx)), ad.y[idx]] = 1
        return Y

    esc_neg_tr = [Xe[i:i + 1] for i in np.where((es == "train") & (ye >= 2))[0]]
    bags_tr = [ad.bags[i] for i in tr] + esc_neg_tr
    Ytr = np.concatenate([Y_of(tr), np.zeros((len(esc_neg_tr), n))])
    bags_va = [ad.bags[i] for i in va]
    Yva = Y_of(va)
    results = {}
    for pool in ("lse", "max", "mean"):
        for loss in ("bce", "focal"):
            f = fit_mil(bags_tr, Ytr, bags_va, Yva, n, pool=pool, loss=loss, metric=mean_ap, epochs=40)
            rv, _ = bag_logits(f.model, bags_va, pool)
            results[(pool, loss)] = dict(fit=f, val_map=mean_ap(Yva, rv), val_top1=float((rv.argmax(1) == ad.y[va]).mean()))
            log(f"audio species MIL pool={pool} loss={loss}: val mAP {results[(pool, loss)]['val_map']:.3f} "
                f"top-1 {results[(pool, loss)]['val_top1']:.3f}")
    best_cfg = max(results, key=lambda k: results[k]["val_map"])
    sp_fit = results[best_cfg]["fit"]
    pool = best_cfg[0]
    rv, _ = bag_logits(sp_fit.model, bags_va, pool)
    rt, wins_t = bag_logits(sp_fit.model, [ad.bags[i] for i in te], pool)
    T = fit_temperature(rv, ad.y[va])
    pt = softmax(rt, T)
    sp_metrics = cls_metrics(ad.y[te], rt, n)
    sp_metrics.update(test_map=mean_ap(Y_of(te), rt), selected=dict(pool=pool, loss=best_cfg[1]),
                      comparison={f"{k[0]}/{k[1]}": dict(val_map=v["val_map"], val_top1=v["val_top1"]) for k, v in results.items()},
                      calibration=calibration_report(rt, ad.y[te], T),
                      risk_coverage=risk_coverage(pt.max(1), (pt.argmax(1) == ad.y[te]).astype(float)),
                      confusion=confusion(ad.y[te], rt.argmax(1), n))
    qhat = conformal_threshold(softmax(rv, T), ad.y[va], 0.1)
    sp_metrics["conformal_90"] = conformal_report(pt, ad.y[te], qhat)
    log(f"audio species: test top-1 {sp_metrics['top1']:.3f} macro-F1 {sp_metrics['macro_f1']:.3f} mAP {sp_metrics['test_map']:.3f}")

    # ---- quality estimator: P(top-1 correct | measured signal quality), fitted on validation ------------------------
    def qfeat(idx):
        out = []
        for i in idx:
            q = ad.rows.audio_snr_db[i], ad.rows.audio_silence[i], ad.rows.audio_clipping[i], ad.rows.audio_duration_s[i]
            out.append([np.nan_to_num(v, nan=0.0) for v in q] + [len(ad.bags[i]), float(np.max(ad.win_db[i]))])
        return np.array(out, float)

    pv = softmax(rv, T)
    qx_va, qy_va = qfeat(va), (pv.argmax(1) == ad.y[va]).astype(int)
    qx_va = np.c_[qx_va, pv.max(1)]
    qm = LogisticRegression(max_iter=1000).fit(qx_va, qy_va)
    qx_te = np.c_[qfeat(te), pt.max(1)]
    q_auc = float(roc_auc_score((pt.argmax(1) == ad.y[te]).astype(int), qm.predict_proba(qx_te)[:, 1])) \
        if len(set((pt.argmax(1) == ad.y[te]))) > 1 else None
    conf_only_auc = float(roc_auc_score((pt.argmax(1) == ad.y[te]).astype(int), pt.max(1))) \
        if len(set((pt.argmax(1) == ad.y[te]))) > 1 else None
    quality_metrics = dict(features=["snr_db", "silence_fraction", "clipping_fraction", "duration_s", "n_windows",
                                     "max_window_db", "calibrated_confidence"],
                           test_auroc_predicting_correctness=q_auc, confidence_only_auroc=conf_only_auc)

    # ---- save -------------------------------------------------------------------------------------------------------
    cards = {}
    cards["audio-env"] = save_checkpoint("audio-env", version, dict(state=_state(env_fit.model), d_in=1536, n_out=G,
                                                                    hidden=256, classes=ESC_GROUP_CLASSES),
                                         dict(task="environmental sound classes (multi-label)", metrics=env_metrics,
                                              data="ESC-50 folds 1-3 + iNat train recordings + synthetic mixtures (flagged)"))
    cards["audio-activity"] = save_checkpoint("audio-activity", version, dict(state=_state(act_fit.model), d_in=1536, n_out=2,
                                                                             hidden=256, threshold=thr_bio),
                                              dict(task="biological activity detector", metrics=act_metrics))
    cards["audio-species"] = save_checkpoint("audio-species", version, dict(
        state=_state(sp_fit.model), d_in=1536, n_out=n, hidden=0, pool=pool, temperature=T, conformal_qhat=qhat,
        labels=ls.to_json()), dict(task="multi-label species recognition (MIL over 5 s windows)", metrics={
            k: v for k, v in sp_metrics.items() if k not in ("per_class", "confusion")},
        data=dict(train_recordings=len(tr), val=len(va), test=len(te), species=n, negative_noise_clips=len(esc_neg_tr))))
    import joblib

    qd = CKPT / "audio-quality" / version
    qd.mkdir(parents=True, exist_ok=True)
    joblib.dump(qm, qd / "model.joblib")
    (qd / "card.json").write_text(json.dumps(dict(name="audio-quality", version=version, metrics=quality_metrics)), encoding="utf8")
    for name, card in cards.items():
        registry.register(name, version, card["metrics"] if "metrics" in card else {}, card, promote=True, note="train-audio")
    registry.register("audio-quality", version, quality_metrics, None, promote=True, note="train-audio")
    _report("audio", dict(version=version, seconds=round(time.time() - t0), env=env_metrics, activity=act_metrics,
                          species=sp_metrics, quality=quality_metrics, labels=ls.to_json(),
                          history=dict(env=env_fit.history, activity=act_fit.history, species=sp_fit.history)))
    return True


# =============================================================== VISION =============================================
def _vision_split(vd):
    s = vd.rows.split.values
    return (np.where((s == "train") & (vd.y >= 0))[0], np.where((s == "val") & (vd.y >= 0))[0],
            np.where((s == "test") & (vd.y >= 0))[0])


def zero_shot(vd, idx) -> dict:
    """BioCLIP 2 zero-shot baseline with full taxonomic names (no training on our data)."""
    import torch

    from ..ml.vision.bioclip import BioCLIP

    bc = BioCLIP.get()
    ls = vd.ls
    prompts = [f"a photo of Animalia Chordata {c} {o} {f} {n}." for c, o, f, n in zip(ls.klass, ls.order, ls.family, ls.names)]
    t = bc.encode_text(prompts).float().numpy()
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    z = vd.emb[idx] / np.linalg.norm(vd.emb[idx], axis=1, keepdims=True)
    logits = 100 * z @ t.T
    return dict(metrics=cls_metrics(vd.y[idx], logits, len(ls.taxa)), text=t)


def train_vision(profile, args):
    import torch

    t0 = time.time()
    version = _version()
    vd = vision_data(min_train=10)
    ls, n = vd.ls, len(vd.ls.taxa)
    tr, va, te = _vision_split(vd)
    X, y = vd.emb, vd.y
    log(f"vision: {n} species; images train {len(tr)} val {len(va)} test {len(te)}")
    out = dict(version=version, species=n, images=dict(train=len(tr), val=len(va), test=len(te)))

    zs = zero_shot(vd, te)
    out["zero_shot_test"] = {k: v for k, v in zs["metrics"].items() if k != "per_class"}
    log(f"vision zero-shot BioCLIP test top-1 {zs['metrics']['top1']:.3f}")

    # ---- linear and MLP probes on frozen embeddings: imbalance strategies compared on validation ------------------
    configs = [("ce", False, 0), ("ce_weighted", False, 0), ("focal", False, 0), ("class_balanced", False, 0),
               ("ce", True, 0), ("ce_weighted", False, 512)]
    probes = {}
    for loss, samp, hid in configs:
        f = fit_classifier(X[tr], y[tr], X[va], y[va], n, loss=loss, sampler=samp, hidden=hid, epochs=80)
        lv, lt = predict(f.model, X[va]), predict(f.model, X[te])
        key = f"{loss}{'+sampler' if samp else ''}{'+mlp' + str(hid) if hid else ''}"
        probes[key] = dict(fit=f, val=cls_metrics(y[va], lv, n), test=cls_metrics(y[te], lt, n))
        log(f"vision probe {key}: val macro-F1 {probes[key]['val']['macro_f1']:.3f} test top-1 {probes[key]['test']['top1']:.3f}")
    best_key = max(probes, key=lambda k: probes[k]["val"]["macro_f1"])
    best_loss = best_key.split("+")[0]
    out["probes"] = {k: dict(val={m: v["val"][m] for m in ("top1", "macro_f1", "balanced_accuracy")},
                             test={m: v["test"][m] for m in ("top1", "top5", "macro_f1", "micro_f1", "balanced_accuracy")},
                             epochs=len(v["fit"].history), best_epoch=v["fit"].best_epoch) for k, v in probes.items()}
    out["selected_probe"] = best_key

    # ---- hierarchical taxonomic heads (species, genus, family, order) on frozen embeddings ------------------------
    hier = train_hier(vd, tr, va, te, X)
    out["hierarchical"] = hier["metrics"]

    # ---- partial fine-tuning of the last transformer block on cached activations ---------------------------------
    ft_metrics, tail_state = None, None
    if not getattr(args, "only", None) or "finetune" in args.only:
        from ..ml.vision.bioclip import BioCLIP
        from ..ml.vision.finetune import Tail, embed_all, finetune_supervised
        from .embed import TokenView

        bc = BioCLIP.get()
        torch.set_num_threads(12)
        tok_tr = TokenView([vd.addr[i] for i in tr])  # lazy: one batch in memory at a time
        tok_va = TokenView([vd.addr[i] for i in va])
        blk, lnp, proj = bc.tail_modules()
        tail = Tail(blk, lnp, proj, n_classes=n)
        # start the head from the frozen-embedding probe so fine-tuning begins from a good classifier
        hist = finetune_supervised(tail, tok_tr, y[tr], tok_va, y[va], n, make_loss(best_loss, n, y[tr]),
                                   epochs=max(1, int(round(3 * profile.epochs_scale))), log=log)
        del tok_tr
        tok_te = TokenView([vd.addr[i] for i in te])
        et = embed_all(tail, tok_te)
        with torch.no_grad():
            lt = tail.head(torch.from_numpy(et)).numpy()
            lv = tail.head(torch.from_numpy(embed_all(tail, tok_va))).numpy()
        ft_metrics = dict(val=cls_metrics(y[va], lv, n), test=cls_metrics(y[te], lt, n), training=hist)
        tail_state = tail.state_dict()
        out["finetune_last_block"] = dict(val={m: ft_metrics["val"][m] for m in ("top1", "macro_f1")},
                                          test={m: ft_metrics["test"][m] for m in ("top1", "top5", "macro_f1", "balanced_accuracy")},
                                          training=hist)
        log(f"vision fine-tuned last block: val macro-F1 {ft_metrics['val']['macro_f1']:.3f} test top-1 {ft_metrics['test']['top1']:.3f}")
        del tok_va, tok_te

    # ---- champion: best validation macro-F1 ----------------------------------------------------------------------
    use_ft = ft_metrics is not None and ft_metrics["val"]["macro_f1"] > probes[best_key]["val"]["macro_f1"]
    if use_ft:
        champion_kind, lv_c, lt_c = "finetuned_tail", lv, lt
    else:
        champion_kind = "frozen_probe"
        lv_c, lt_c = predict(probes[best_key]["fit"].model, X[va]), predict(probes[best_key]["fit"].model, X[te])
    T = fit_temperature(lv_c, y[va])
    pt = softmax(lt_c, T)
    qhat = conformal_threshold(softmax(lv_c, T), y[va], 0.1)
    test_m = cls_metrics(y[te], lt_c, n)
    out["champion"] = dict(kind=champion_kind, probe=best_key, test={k: v for k, v in test_m.items()},
                           calibration=calibration_report(lt_c, y[te], T),
                           risk_coverage=risk_coverage(pt.max(1), (pt.argmax(1) == y[te]).astype(float)),
                           conformal_90=conformal_report(pt, y[te], qhat), confusion=confusion(y[te], lt_c.argmax(1), n))
    log(f"vision champion {champion_kind}: test top-1 {test_m['top1']:.3f} macro-F1 {test_m['macro_f1']:.3f}")
    state = dict(kind=champion_kind, labels=ls.to_json(), temperature=T, conformal_qhat=qhat, loss=best_loss,
                 probe_state=_state(probes[best_key]["fit"].model), probe_hidden=512 if "mlp" in best_key else 0,
                 tail_state=tail_state if use_ft else None, hier_state=hier["state"], hier_sizes=hier["sizes"],
                 hier_labels=hier["labels"], zero_shot_text=zs["text"])
    card = save_checkpoint("vision-species", version, state, dict(
        task="species recognition from images", metrics={k: v for k, v in test_m.items() if k != "per_class"},
        data=out["images"], selected=champion_kind))
    registry.register("vision-species", version, {k: v for k, v in test_m.items() if k != "per_class"}, card,
                      promote=True, note="train-vision")
    out["labels"] = ls.to_json()
    out["seconds"] = round(time.time() - t0)
    _report("vision", out)
    return True


def train_hier(vd, tr, va, te, X) -> dict:
    import torch
    import torch.nn.functional as F

    from ..ml.training import HierHead

    ls = vd.ls
    levels = dict(species=ls.names, genus=ls.genus, family=ls.family, order=ls.order)
    vocab = {k: sorted(set(v)) for k, v in levels.items()}
    maps = {k: np.array([vocab[k].index(v[i]) for i in range(len(ls.taxa))]) for k, v in levels.items()}
    sizes = {k: len(v) for k, v in vocab.items()}
    seed_all(0)
    m = HierHead.build(X.shape[1], sizes)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    Xt = torch.tensor(X[tr], dtype=torch.float32)
    Yt = {k: torch.tensor(maps[k][vd.y[tr]]) for k in sizes}
    best, state = -1, None
    for ep in range(80):
        m.train()
        perm = torch.randperm(len(Xt))
        for k in range(0, len(perm), 128):
            b = perm[k:k + 128]
            out = m(Xt[b])
            l = sum(F.cross_entropy(out[lv], Yt[lv][b]) * w for lv, w in
                    (("species", 1.0), ("genus", 0.5), ("family", 0.5), ("order", 0.5)))
            opt.zero_grad()
            l.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            o = m(torch.tensor(X[va], dtype=torch.float32))
        acc = float((o["species"].argmax(1).numpy() == maps["species"][vd.y[va]]).mean())
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        o = m(torch.tensor(X[te], dtype=torch.float32))
    metrics = {f"{k}_top1": float((o[k].argmax(1).numpy() == maps[k][vd.y[te]]).mean()) for k in sizes}
    # taxonomic placement of held-out unknown species: right genus/family/order when that rank is represented
    s = vd.rows.split.values
    ut = np.where(s == "unknown_test")[0]
    if len(ut):
        with torch.no_grad():
            ou = m(torch.tensor(X[ut], dtype=torch.float32))
        for lv in ("genus", "family", "order"):
            col = dict(genus="genus", family="family", order="order")[lv]
            truth = vd.rows[col].values[ut]
            ok = np.array([t in vocab[lv] for t in truth])
            if ok.any():
                pred = np.array(vocab[lv])[ou[lv].argmax(1).numpy()]
                metrics[f"unknown_test_{lv}_placement_accuracy"] = float((pred[ok] == truth[ok]).mean())
                metrics[f"unknown_test_{lv}_placeable"] = int(ok.sum())
    log(f"vision hierarchical heads: {metrics}")
    return dict(metrics=metrics, state={k: v.clone() for k, v in m.state_dict().items()}, sizes=sizes, labels=vocab)
