"""Self-supervised representation learning (no species labels used for training) and its evaluation.

Acoustic: contrastive adapter on frozen Perch 2 windows (two windows of the same recording are positives).
Visual: contrastive adaptation of BioCLIP 2's last block on cached tokens (two masked-token views of one image).
Cross-modal: image-audio projections from same-event pairs (one iNaturalist observation with both a photo and a
recording) and, separately, from species-level pairs (any photo and any recording of the same species).

Training data: training-split observations only. Evaluation compares each learned representation with the frozen
pretrained one on known test species (k-NN), unseen unknown-test species (5-shot prototypes, clustering ARI/NMI) and
unknown detection (k-NN distance AUROC). Which representation clusters unknown-validation species better is recorded
(`discovery_representation`); the discovery stage itself clusters the frozen embeddings, because live clustering needs
the same representation for every upload and the adapted block is not run at analysis time (`discovery_uses`).
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, REPORTS
from ..ml import registry
from ..ml.openset import auroc
from ..ml.ssl import AudioSSL, CrossModal, clustering_quality, few_shot_accuracy, knn_accuracy
from ..utils.logs import log
from .scores import dump


def _knn_dist(train, test, k=10):
    a = train / (np.linalg.norm(train, axis=1, keepdims=True) + 1e-9)
    b = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-9)
    s = b @ a.T
    return 1 - np.sort(s, 1)[:, -k:].mean(1)


def rep_eval(X, split, y, taxa) -> dict:
    tr, kt = (split == "train") & (y >= 0), (split == "test") & (y >= 0)
    uv, ut = split == "unknown_val", split == "unknown_test"
    out = dict(knn_top1_known_test=knn_accuracy(X[tr], y[tr], X[kt], y[kt]))
    for name, m in (("unknown_val", uv), ("unknown_test", ut)):
        if m.sum() >= 10:
            _, yy = np.unique(taxa[m], return_inverse=True)
            out[f"few_shot5_{name}"] = few_shot_accuracy(X[m], yy, 5)
            out[f"clustering_{name}"] = clustering_quality(X[m], yy)
            d_known = _knn_dist(X[tr], X[kt if name == "unknown_test" else (split == "val") & (y >= 0)])
            out[f"unknown_auroc_knn_{name}"] = auroc(d_known, _knn_dist(X[tr], X[m]))
    return out


def train_self_supervised(profile, args):
    import torch

    from ..ml.data import audio_data, vision_data
    from .train import rec_embedding

    t0 = time.time()
    version = time.strftime("v%Y%m%d-%H%M%S")
    torch.set_num_threads(10)
    rep = dict(version=version)
    only = (args.only or "audio,vision,crossmodal").split(",")
    d = CKPT / "ssl" / version
    d.mkdir(parents=True, exist_ok=True)

    # ---- acoustic ----------------------------------------------------------------------------------------------------
    ad = audio_data(min_train=1)
    a_split = ad.rows.split.values.astype(str)
    a_taxa = ad.rows.taxon_id.values.astype(int)
    a_y = np.unique(a_taxa, return_inverse=True)[1] * np.isin(a_split, ["train", "val", "test"]) - \
        (~np.isin(a_split, ["train", "val", "test"])).astype(int)
    A_frozen = np.stack([rec_embedding(b, w, 3) for b, w in zip(ad.bags, ad.win_db)])
    choose = {}
    if "audio" in only:
        ssl = AudioSSL()
        train_bags = [b for b, s in zip(ad.bags, a_split) if s == "train"]
        fit = ssl.fit(train_bags, epochs=max(5, int(30 * profile.epochs_scale)), log=log)
        A_ssl = np.stack([rec_embedding(ssl.transform(b), w, 3) for b, w in zip(ad.bags, ad.win_db)])
        rep["audio"] = dict(training=fit, frozen=rep_eval(A_frozen, a_split, a_y, a_taxa),
                            ssl=rep_eval(A_ssl, a_split, a_y, a_taxa))
        nf = rep["audio"]["frozen"].get("clustering_unknown_val", {}).get("nmi", 0)
        ns = rep["audio"]["ssl"].get("clustering_unknown_val", {}).get("nmi", 0)
        choose["audio"] = "ssl" if ns > nf else "frozen"
        torch.save(ssl.state(), d / "audio_ssl.pt")
        log(f"audio SSL: k-NN known {rep['audio']['frozen']['knn_top1_known_test']:.3f} -> "
            f"{rep['audio']['ssl']['knn_top1_known_test']:.3f}; better on unknown-validation clustering: {choose['audio']}")

    # ---- visual ------------------------------------------------------------------------------------------------------
    vd = vision_data(min_train=1)
    v_split = vd.rows.split.values.astype(str)
    v_taxa = vd.rows.taxon_id.values.astype(int)
    v_y = np.unique(v_taxa, return_inverse=True)[1] * np.isin(v_split, ["train", "val", "test"]) - \
        (~np.isin(v_split, ["train", "val", "test"])).astype(int)
    if "vision" in only:
        from ..ml.vision.bioclip import BioCLIP
        from ..ml.vision.finetune import Tail, embed_all, ssl_adapt
        from .embed import TokenView, load_tokens

        bc = BioCLIP.get()
        tr_idx = np.where(v_split == "train")[0]
        cap = int(profile.extra.get("ssl_vision_images", 4000))
        rng = np.random.default_rng(0)
        tr_idx = np.sort(rng.choice(tr_idx, min(cap, len(tr_idx)), replace=False))
        tok = TokenView([vd.addr[i] for i in tr_idx])  # lazy: one batch in memory at a time
        blk, lnp, proj = bc.tail_modules()
        tail = Tail(blk, lnp, proj, proj_dim=128)
        fit = ssl_adapt(tail, tok, epochs=max(1, int(round(1 * profile.epochs_scale))), log=log)
        del tok
        V_ssl = np.zeros_like(vd.emb)
        for k in range(0, len(vd.addr), 512):
            V_ssl[k:k + 512] = embed_all(tail, load_tokens(vd.addr[k:k + 512]))
        rep["vision"] = dict(training=fit, frozen=rep_eval(vd.emb, v_split, v_y, v_taxa),
                             ssl=rep_eval(V_ssl, v_split, v_y, v_taxa))
        nf = rep["vision"]["frozen"].get("clustering_unknown_val", {}).get("nmi", 0)
        ns = rep["vision"]["ssl"].get("clustering_unknown_val", {}).get("nmi", 0)
        choose["vision"] = "ssl" if ns > nf else "frozen"
        torch.save(tail.state_dict(), d / "vision_ssl_tail.pt")
        np.savez(d / "vision_ssl_embeddings.npz", observation_id=vd.rows.observation_id.values.astype(str), emb=V_ssl)
        log(f"vision SSL: k-NN known {rep['vision']['frozen']['knn_top1_known_test']:.3f} -> "
            f"{rep['vision']['ssl']['knn_top1_known_test']:.3f}; better on unknown-validation clustering: {choose['vision']}")

    # ---- cross-modal ---------------------------------------------------------------------------------------------------
    if "crossmodal" in only:
        vi = {o: i for i, o in enumerate(vd.rows.observation_id)}
        pairs = [(vi[o], j) for j, o in enumerate(ad.rows.observation_id) if o in vi]
        pi = np.array([p[0] for p in pairs])
        pa = np.array([p[1] for p in pairs])
        ps = a_split[pa]
        cm_rep = dict(same_event_pairs=dict(zip(*np.unique(ps, return_counts=True))))
        tr_m = ps == "train"
        te_m = np.isin(ps, ["test", "unknown_test", "val", "unknown_val"])

        def retrieval(cm, I, A, taxa):
            zi, za = cm.embed(I, A)
            s = zi @ za.T
            r = np.argsort(-s, 1)
            same = taxa[r] == taxa[:, None]
            return dict(n=int(len(I)), image_to_audio_species_r1=float(same[:, 0].mean()),
                        image_to_audio_species_r5=float(same[:, :5].any(1).mean()),
                        exact_pair_r1=float((r[:, 0] == np.arange(len(I))).mean()))

        if tr_m.sum() >= 16 and te_m.sum() >= 5:
            cm = CrossModal()
            f1 = cm.fit(vd.emb[pi[tr_m]], A_frozen[pa[tr_m]], epochs=150, groups=a_taxa[pa[tr_m]], log=log)
            cm_rep["same_event"] = dict(training=f1, held_out=retrieval(cm, vd.emb[pi[te_m]], A_frozen[pa[te_m]],
                                                                        a_taxa[pa[te_m]]))
            torch.save(cm.state(), d / "crossmodal_same_event.pt")
        # species-level associations (explicitly NOT same-event): random photo + recording of the same training species
        rng = np.random.default_rng(1)
        sp_pairs_i, sp_pairs_a = [], []
        v_tr = {t: np.where((v_split == "train") & (v_taxa == t))[0] for t in np.unique(a_taxa[a_split == "train"])}
        for j in np.where(a_split == "train")[0]:
            c = v_tr.get(a_taxa[j])
            if c is not None and len(c):
                sp_pairs_i.append(int(rng.choice(c)))
                sp_pairs_a.append(j)
        if len(sp_pairs_i) >= 32 and te_m.sum() >= 5:
            cm2 = CrossModal()
            f2 = cm2.fit(vd.emb[sp_pairs_i], A_frozen[sp_pairs_a], epochs=60, groups=a_taxa[sp_pairs_a], log=log)
            cm_rep["species_level"] = dict(training=f2, pairs=len(sp_pairs_i), association="species-level (not same event)",
                                           held_out_same_event=retrieval(cm2, vd.emb[pi[te_m]], A_frozen[pa[te_m]],
                                                                         a_taxa[pa[te_m]]))
            torch.save(cm2.state(), d / "crossmodal_species_level.pt")
        rep["crossmodal"] = cm_rep
    rep["discovery_representation"] = choose  # preferred on unknown-validation species
    rep["discovery_uses"] = dict(audio="frozen", vision="frozen",
                                 why="live clustering needs one representation for every upload; the adapted block is "
                                     "not run at analysis time, so discovery clusters the frozen embeddings")
    rep["seconds"] = round(time.time() - t0)
    (d / "card.json").write_text(json.dumps(dict(name="ssl", version=version, choose=choose), indent=1), encoding="utf8")
    metrics = {m: {k: v for k, v in rep[m]["ssl"].items() if not isinstance(v, dict)} for m in ("audio", "vision") if m in rep}
    registry.register("ssl", version, metrics, None, promote=True, note="train-self-supervised")
    (REPORTS / "training").mkdir(parents=True, exist_ok=True)
    dump(rep, REPORTS / "training" / "self_supervised.json")
    return True
