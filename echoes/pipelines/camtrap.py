"""Camera-trap components trained and measured on Caltech Camera Traps (real camera-trap frames with boxes):

* animal detector evaluation: class-agnostic animal boxes, AP@0.5, precision/recall at the fitted threshold,
  separately for day colour and night infrared frames;
* image biological-activity model (empty frame vs animal present): logistic regression on the BioCLIP embedding
  plus the detector's best animal score. Split by camera location (train / validation / test locations).
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, EMB, RAW, REPORTS
from ..ml import registry
from ..utils.logs import log
from .scores import dump

CCT_EMB = EMB / "cct.npz"


def embed_cct(force: bool = False) -> dict:
    import torch

    from ..ml.vision.bioclip import BioCLIP, to_tensor
    from ..ml.vision.detector import Detector, nms_groups
    from ..ml.vision.quality import load, quality_dict

    if CCT_EMB.exists() and not force:
        z = np.load(CCT_EMB, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import os

    torch.set_num_threads(int(os.environ.get("ECHOES_TORCH_THREADS", max(1, (os.cpu_count() or 4) - 2))))
    sel = json.loads((RAW / "cct" / "selection.json").read_text(encoding="utf8"))
    bc, det = BioCLIP.get(), Detector.get()
    ids, embs, dets, quals, ok = [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(sel):
        try:
            im = load(open(r["file"], "rb").read())
        except Exception as e:
            log(f"cct decode failed {r['file']}: {e}")
            continue
        quals.append(json.dumps(quality_dict(im)))
        with torch.inference_mode():
            embs.append(bc.embed(to_tensor(im)[None])[0].numpy())
        dets.append(json.dumps(nms_groups(det.detect(im))))
        ids.append(r["id"])
        if i % 50 == 0:
            log(f"cct embedded {i + 1}/{len(sel)} ({(time.time() - t0) / (i + 1):.2f} s/image)")
    res = dict(ids=np.array(ids), emb=np.stack(embs).astype(np.float32), dets=np.array(dets), quality=np.array(quals))
    np.savez(CCT_EMB, **res)
    return res


def location_split(locs) -> dict:
    """Camera locations -> train (60%) / val (20%) / test (20%); whole locations, fixed seed."""
    rng = np.random.default_rng(20261219)
    ul = rng.permutation(np.unique(np.asarray(locs)))
    n = len(ul)
    return {l: ("train" if k < 0.6 * n else "val" if k < 0.8 * n else "test") for k, l in enumerate(ul)}


def _iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def detection_eval(items: list[dict], thr: float) -> dict:
    """Class-agnostic animal detection. items: dict(gt=[boxes], pred=[(score, box)]). Boxes normalised xywh."""
    allp = []
    n_gt = sum(len(it["gt"]) for it in items)
    tp_thr = fp_thr = 0
    for k, it in enumerate(items):
        used = set()
        for s, b in sorted(it["pred"], key=lambda t: -t[0]):
            best, bj = 0, -1
            for j, g in enumerate(it["gt"]):
                if j in used:
                    continue
                v = _iou(b, g)
                if v > best:
                    best, bj = v, j
            hit = best >= 0.5
            if hit:
                used.add(bj)
            allp.append((s, hit))
            if s >= thr:
                tp_thr += hit
                fp_thr += not hit
    allp.sort(key=lambda t: -t[0])
    tp = np.cumsum([h for _, h in allp])
    fp = np.cumsum([not h for _, h in allp])
    rec = tp / max(1, n_gt)
    prec = tp / np.maximum(1, tp + fp)
    ap = 0.0
    for r in np.linspace(0, 1, 101):  # COCO-style 101-point interpolated AP at IoU 0.5
        p = prec[rec >= r]
        ap += (p.max() if p.size else 0) / 101
    return dict(ap50=float(ap), gt_boxes=int(n_gt), precision_at_thr=tp_thr / max(1, tp_thr + fp_thr),
                recall_at_thr=tp_thr / max(1, n_gt), threshold=thr)


def train_vision_activity(profile, args):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from ..ml.decision import fit_youden

    t0 = time.time()
    version = time.strftime("v%Y%m%d-%H%M%S")
    sel = {r["id"]: r for r in json.loads((RAW / "cct" / "selection.json").read_text(encoding="utf8"))}
    z = embed_cct()
    ids = z["ids"]
    locs = np.array([sel[i]["location"] for i in ids])
    part = location_split(locs)
    n = len(part)
    split = np.array([part[l] for l in locs])
    gt = [[a["bbox"] for a in sel[i]["annotations"] if a.get("bbox") and a["category"] not in ("empty", "car")]
          for i in ids]
    W = np.array([sel[i]["width"] for i in ids], float)
    H = np.array([sel[i]["height"] for i in ids], float)
    gt = [[[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in g] for g, w, h in zip(gt, W, H)]
    animal = np.array([len(g) > 0 or any(a["category"] not in ("empty", "car") for a in sel[i]["annotations"])
                       for g, i in zip(gt, ids)])
    dets = [json.loads(d) for d in z["dets"]]
    quals = [json.loads(q) for q in z["quality"]]
    night = np.array([q["monochrome"] for q in quals])
    pred = [[(d["score"], d["bbox"]) for d in ds if d["group"] == "animal"] for ds in dets]
    max_s = np.array([max([s for s, _ in p], default=0.0) for p in pred])
    # detector threshold: best F1 of box matching on validation locations
    va = split == "val"
    best = (0, 0.5)
    for t in np.linspace(0.1, 0.9, 17):
        r = detection_eval([dict(gt=g, pred=p) for g, p, v in zip(gt, pred, va) if v], float(t))
        f1 = 2 * r["precision_at_thr"] * r["recall_at_thr"] / max(1e-9, r["precision_at_thr"] + r["recall_at_thr"])
        if f1 > best[0]:
            best = (f1, float(t))
    det_thr = best[1]
    te = split == "test"
    det_rep = dict(threshold_fitted_on_validation_locations=det_thr,
                   test_all=detection_eval([dict(gt=g, pred=p) for g, p, v in zip(gt, pred, te) if v], det_thr),
                   test_day=detection_eval([dict(gt=g, pred=p) for g, p, v, nt in zip(gt, pred, te, night) if v and not nt], det_thr),
                   test_night_infrared=detection_eval([dict(gt=g, pred=p) for g, p, v, nt in zip(gt, pred, te, night) if v and nt], det_thr),
                   multi_animal_test_images=int(sum(1 for g, v in zip(gt, te) if v and len(g) >= 2)))
    # image biological activity model
    X = np.c_[z["emb"] / np.linalg.norm(z["emb"], axis=1, keepdims=True), max_s]
    tr = split == "train"
    m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(X[tr], animal[tr])
    p = m.predict_proba(X)[:, 1]
    thr = fit_youden(p[va & ~animal], p[va & animal])
    def rates(mask):
        return dict(n=int(mask.sum()), auroc=float(roc_auc_score(animal[mask], p[mask])) if len(set(animal[mask])) > 1 else None,
                    empty_frames_flagged_noise=float(np.mean(p[mask & ~animal] < thr)) if (mask & ~animal).any() else None,
                    animal_frames_kept=float(np.mean(p[mask & animal] >= thr)) if (mask & animal).any() else None)
    act_rep = dict(threshold=thr, test=rates(te), test_night=rates(te & night), test_day=rates(te & ~night),
                   detector_only_auroc_test=float(roc_auc_score(animal[te], max_s[te])) if len(set(animal[te])) > 1 else None,
                   counts=dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()), empty=int((~animal).sum()),
                               night=int(night.sum()), locations=int(n)))
    d = CKPT / "vision-activity" / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=m, threshold=thr, detector_threshold=det_thr, features="L2-normalised BioCLIP embedding + max animal score"),
                d / "model.joblib")
    metrics = dict(activity_test_auroc=act_rep["test"]["auroc"], detector_test_ap50=det_rep["test_all"]["ap50"],
                   detector_night_ap50=det_rep["test_night_infrared"]["ap50"])
    (d / "card.json").write_text(json.dumps(dict(name="vision-activity", version=version, metrics=metrics,
                                                 data="Caltech Camera Traps subset, split by camera location"), indent=1), encoding="utf8")
    registry.register("vision-activity", version, metrics, None, promote=True, note="train-vision-activity")
    (REPORTS / "training").mkdir(parents=True, exist_ok=True)
    dump(dict(version=version, seconds=round(time.time() - t0), detector=det_rep, activity=act_rep),
         REPORTS / "training" / "camera_traps.json")
    log(f"camera traps: detector test AP50 {det_rep['test_all']['ap50']:.3f}; activity test AUROC {act_rep['test']['auroc']}")
    return True
