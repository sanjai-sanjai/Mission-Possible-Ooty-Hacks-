"""Add species to the CURRENT vision species model. Nothing is trained from scratch and no existing class is dropped.

Commands (python -m echoes <command>; species and sources in the newest configs/extension_species*.json):
  extend-data    licensed iNaturalist photos of the added species, appended to the raw data with the rules of the
                 original acquisition (research grade, not captive, licence allow-list, at most `per_user_cap` photos
                 per observer). selection.json records the change. Then: `embed --only photos` and `preprocess`.
  extend-splits  train/val/test for the rows of the added species only, with the original method: groups of observer +
                 near-duplicate cluster, StratifiedGroupKFold(7), fold 0 test, fold 1 val, folds 2-6 train. No existing
                 row moves, except rows of an added species that were held out as an "unknown" species (they now belong
                 to a known class). A new row whose group already has rows in a split goes to that split.
                 `more_photos` in the list adds photos of a species the model already knows, from another place.
  extend-vision  the champion's head extended with one row per added species; the existing rows are copied by taxon
                 id. Stage 1 trains only the new rows (old rows and the normalisation frozen, checked bit for bit).
                 Stage 2 trains the whole head at a 20x lower learning rate with every original training example
                 replayed, and is kept only if it improves validation macro-F1. Same loss and sampler as the champion.
                 The taxonomy heads (species, genus, family, order) are extended the same way. The frozen BioCLIP 2
                 backbone is unchanged: fine-tuning its last block lost to the frozen probe on validation in the
                 original training (reports/training/vision.json). Registered as a new version; `--promote` makes it
                 champion and the previous champion stays in the registry for rollback.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict

import numpy as np

from ..config import CONFIGS, MANIFESTS, PROCESSED, REPORTS, SPLITS, added_species, extension_lists
from ..ml import registry
from ..ml.datasets import inat
from ..utils.logs import log

CFG = sorted(CONFIGS.glob("extension_species*.json"))[-1]  # the newest list: the one the extend commands work on
PLACES = {"india": inat.INDIA, "western_ghats": inat.WG, "global": None, "africa": 97392}
EXT_DIR = inat.ROOT / "extension"
TR = REPORTS / "training"


def config() -> dict:
    return json.loads(CFG.read_text(encoding="utf8"))


def dangerous_taxa() -> list[int]:
    """Dangerous species of the approved lists (added and existing), for evaluation and the Alerts setting."""
    return ([s["taxon_id"] for s in added_species() if s.get("dangerous")]
            + [s["taxon_id"] for c in extension_lists() for s in c.get("dangerous_existing", [])])


def _jsonl(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf8")]


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================ data ====================================================
FINER = ("subspecies", "variety", "form")


def _photo_observations(taxon_id: int, name: str, want: int, per_user: int, place: int | None, pages: int = 5) -> list[dict]:
    """inat._observations for photos (same query, filters, cache and per-observer cap), except that an identification
    below species level counts as its species: it is a species identification with more detail (e.g. Panthera tigris
    tigris), and for tigers, leopards and Asian elephants most records are identified that way. The finer name is kept
    in `identified_as`."""
    from ..utils.http import get_json

    got, users = [], {}
    tag = f"{taxon_id}_photos_{place}"
    for page in range(1, pages + 1):
        params = dict(taxon_id=taxon_id, place_id=place, quality_grade="research", per_page=200, page=page,
                      captive="false", order_by="created_at", order="desc", fields=inat.FIELDS, photos="true",
                      photo_license=inat.LICENSES)
        d = get_json(f"{inat.API2}/observations", params, inat.LIMIT, cache=inat.ROOT / "obs" / f"{tag}_p{page}.json")
        for o in d["results"]:
            u = (o.get("user") or {}).get("id")
            if users.get(u, 0) >= per_user:
                continue
            s = inat._slim(o, "photos")
            if s["taxon_id"] != taxon_id:
                if s["taxon_rank"] not in FINER:  # a coarser identification: not usable as a species label
                    continue
                s.update(identified_as=dict(taxon_id=s["taxon_id"], name=s["taxon_name"], rank=s["taxon_rank"]),
                         taxon_id=taxon_id, taxon_name=name, taxon_rank="species")
            if not s["photo"]:
                continue
            users[u] = users.get(u, 0) + 1
            got.append(s)
            if len(got) >= want:
                return got
        if page * 200 >= d["total_results"]:
            break
    return got


def extend_data(profile, args):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ..utils.http import download

    cfg = config()
    obs_path = inat.ROOT / "observations.jsonl"
    rows = _jsonl(obs_path)
    have = {(r["obs_id"], r["fetched_for"]) for r in rows}
    added, per = [], {}
    for sp in cfg["species"] + cfg.get("more_photos", []):  # more_photos: further photos of a species the model knows
        t, place = sp["taxon_id"], PLACES[sp["place"]]
        got = _photo_observations(t, sp["name"], cfg["photos_per_species"], profile.per_user_cap, place)
        new = [dict(o, role="known", query_place=place, extension=cfg["id"]) for o in got
               if (o["obs_id"], "photos") not in have]
        have |= {(o["obs_id"], "photos") for o in new}
        added += new
        per[sp["name"]] = dict(taxon_id=t, place=sp["place"], fetched=len(got), appended=len(new),
                               observers=len({o["user_id"] for o in got}),
                               identified_below_species=sum(1 for o in got if o.get("identified_as")))
        log(f"extend-data {sp['name']}: {len(got)} licensed photo observations from {per[sp['name']]['observers']} "
            f"observers ({per[sp['name']]['identified_below_species']} identified to subspecies), {len(new)} new")
    with open(obs_path, "a", encoding="utf8") as f:
        for o in added:
            f.write(json.dumps(o) + "\n")
    ids = [sp["taxon_id"] for sp in cfg["species"]]
    inat.fetch_taxa(ids)

    # photos of every row of this extension (also rows appended by an earlier, interrupted run)
    mine = [r for r in _jsonl(obs_path) if r.get("extension") == cfg["id"] and r.get("photo")]
    tasks = {p: u for u, p in (inat.media_path("photo", r) for r in mine)}
    status, failures = Counter(), []
    with ThreadPoolExecutor(12) as ex:
        futs = {ex.submit(download, u, p, limiter=inat.MEDIA_LIMIT): p for p, u in tasks.items()}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
                status["ok"] += 1
            except Exception as e:  # recorded, not hidden
                status["failed"] += 1
                failures.append(dict(path=str(futs[fu]), error=str(e)[:200]))
            if k % 250 == 0:
                log(f"extend-data photos {k}/{len(tasks)} {dict(status)}")

    # selection.json: the added species are known now; held-out unknown species among them leave the unknown lists
    sp_path = inat.ROOT / "selection.json"
    sel = json.loads(sp_path.read_text(encoding="utf8"))
    exts = sel.setdefault("extensions", [])
    prev = next((e for e in exts if e["id"] == cfg["id"]), None)
    moved = prev["moved_from_unknown"] if prev else {k: [t for t in sel[k] if t in ids] for k in ("unknown_val", "unknown_test")}
    taxa = json.loads((inat.ROOT / "taxa.json").read_text(encoding="utf8"))
    entry = dict(id=cfg["id"], created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), approved=cfg["approved"],
                 species=per, moved_from_unknown=moved, photo_downloads=dict(status), config=str(CFG.name))
    sel["extensions"] = [e for e in exts if e["id"] != cfg["id"]] + [entry]
    sel["known"] = sel["known"] + [t for t in ids if t not in sel["known"]]
    for k in ("unknown_val", "unknown_test"):
        sel[k] = [t for t in sel[k] if t not in ids]
    for t in ids:
        sel["names"][str(t)] = taxa.get(str(t), {}).get("name")
        sel["commons"][str(t)] = taxa.get(str(t), {}).get("common")
    sp_path.write_text(json.dumps(sel, indent=1), encoding="utf8")
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    rep = dict(entry, failures=failures[:200], rows_appended=len(added))
    (EXT_DIR / f"{cfg['id']}.json").write_text(json.dumps(rep, indent=1), encoding="utf8")
    log(f"extend-data: {len(added)} observations appended; photos {dict(status)}; moved from unknown {moved}")
    return rep


# ============================================================ splits ==================================================
def extend_splits(profile, args):
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold

    from .prepare import UnionFind, _hash_ids

    cfg = config()
    ext = {sp["taxon_id"] for sp in cfg["species"]}
    man_path, csv = MANIFESTS / "splits.json", SPLITS / "observations.csv"
    man = json.loads(man_path.read_text(encoding="utf8"))
    if any(e.get("id") == cfg["id"] for e in man.get("extensions", [])) and not args.force:
        log(f"splits already extended with {cfg['id']}; pass --force to redo")
        return man
    sp = pd.read_csv(csv)
    csv_before = _sha(csv)
    df = pd.read_parquet(PROCESSED / "observations.parquet")
    ok = df[df.qc_status == "ok"].copy()
    more = {(m["taxon_id"], PLACES[m["place"]]) for m in cfg.get("more_photos", [])}  # only these new rows join, nothing moves
    keep = sp[~sp.taxon_id.isin(ext)]
    moved = sp[sp.taxon_id.isin(ext)]
    lost = sorted(set(keep.observation_id) - set(ok.observation_id))  # an existing row no longer passing QC
    if lost:
        raise RuntimeError(f"{len(lost)} existing split rows no longer pass QC after preprocess (e.g. {lost[:3]}): stop")

    def roots(frame):
        uf = UnionFind()
        for r in frame.itertuples():
            uf.union(f"u{r.user_id}", f"d{r.dup_group}")
        return {o: uf.find(f"u{u}") for o, u in zip(frame.observation_id, frame.user_id)}

    cand = ok[ok.taxon_id.isin(ext) & ok.role.isin(["known", "unknown_val", "unknown_test"])]
    known = set(keep.observation_id)
    extra = [(t, p) in more and o not in known for t, p, o in zip(ok.taxon_id, ok.query_place, ok.observation_id)]
    cand = pd.concat([cand, ok[np.array(extra) & (ok.role == "known")]]).copy()
    root = roots(ok[ok.observation_id.isin(set(keep.observation_id) | set(cand.observation_id))])
    forced = defaultdict(set)
    for oid, s in zip(keep.observation_id, keep.split):
        if s in ("train", "val", "test"):
            forced[root[oid]].add(s)
        elif s == "xregion_test":  # the cross-region test excludes training observers
            forced[root[oid]].add("test")
    cand["group"] = [root[o] for o in cand.observation_id]
    f = [forced.get(g, set()) for g in cand.group]
    conflict = cand[[len(s) > 1 for s in f]]
    fixed = cand[[len(s) == 1 for s in f]].copy()
    fixed["split"] = [next(iter(forced[g])) for g in fixed.group]
    free = cand[[len(s) == 0 for s in f]].copy()
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=20261219)
    fold = np.zeros(len(free), int)
    for k, (_, te) in enumerate(sgkf.split(free, free.taxon_id, free.group)):
        fold[te] = k
    free["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    cols = ["observation_id", "obs_id", "taxon_id", "split", "group", "has_image", "has_audio"]
    new = pd.concat([fixed, free])[cols]
    out = pd.concat([keep[cols], new], ignore_index=True)

    # ---- audits over the final table, with groups recomputed on exactly its rows -----------------------------------------
    fr = ok.set_index("observation_id").loc[out.observation_id].reset_index()
    r2 = roots(fr)
    kn = out[out.split.isin(["train", "val", "test"])]
    leak_groups = int(pd.Series([r2[o] for o in kn.observation_id]).to_frame("g").assign(s=kn.split.values)
                      .groupby("g").s.nunique().gt(1).sum())
    dmap = dict(zip(fr.observation_id, fr.dup_group))
    leak_dups = int(kn.assign(d=[dmap[o] for o in kn.observation_id]).groupby("d").split.nunique().gt(1).sum())
    cov = new.groupby(["taxon_id", "split"]).size().unstack(fill_value=0)
    no_test = [int(t) for t in cov.index if cov.loc[t].get("test", 0) == 0]
    out.to_csv(csv, index=False)
    previous = {k: man.get(k) for k in ("counts", "image_counts", "audio_counts", "hashes", "known_species",
                                        "unknown_val_species", "unknown_test_species")}
    entry = dict(
        id=cfg["id"], created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        method="rows of the added species only: observer + near-duplicate groups; a group with existing rows keeps "
               "their split; other groups StratifiedGroupKFold(7) (fold0=test, fold1=val, folds2-6=train); "
               "groups linking existing rows of different splits are left out",
        species=sorted(ext), moved_from_unknown={s: int(n) for s, n in Counter(moved.split).items()},
        added_rows={s: int(n) for s, n in Counter(new.split).items()},
        added_per_species={int(t): {s: int(n) for s, n in r.items()} for t, r in cov.iterrows()},
        placed_by_existing_group=int(len(fixed)), left_out_conflicting_groups=int(len(conflict)),
        audits=dict(groups_in_more_than_one_split=leak_groups, near_duplicate_clusters_across_splits=leak_dups,
                    added_species_without_test_examples=no_test),
        csv_sha256_before=csv_before, csv_sha256_after=_sha(csv), previous=previous)
    man.setdefault("extensions", []).append(entry)
    man["counts"] = {s: int(n) for s, n in Counter(out.split).items()}
    man["image_counts"] = {s: int(n) for s, n in Counter(out[out.has_image].split).items()}
    man["audio_counts"] = {s: int(n) for s, n in Counter(out[out.has_audio].split).items()}
    man["hashes"] = {s: _hash_ids(out[out.split == s].observation_id) for s in sorted(set(out.split))}
    man["known_species"] = int(out[out.split.isin(["train", "val", "test"])].taxon_id.nunique())
    man["unknown_val_species"] = int(out[out.split == "unknown_val"].taxon_id.nunique())
    man["unknown_test_species"] = int(out[out.split == "unknown_test"].taxon_id.nunique())
    man_path.write_text(json.dumps(man, indent=1), encoding="utf8")
    log(f"extend-splits: added {entry['added_rows']}, moved from unknown {entry['moved_from_unknown']}, "
        f"audits {entry['audits']}")
    return entry


# ============================================================ vision ==================================================
def _fit_rows(model, forward, loss_fn, params, lr, wd, epochs, patience, Xtr, ytr, Xva, score, sampler_w=None,
              batch=128, start=None, seed=0):
    """Train `params` of `model`; keep the state with the best validation score (start: score to beat)."""
    import torch

    from ..ml.training import seed_all

    seed_all(seed)
    Xt, yt, Xv = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr), torch.tensor(Xva, dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(Xt, yt)
    if sampler_w is not None:
        s = torch.utils.data.WeightedRandomSampler(torch.tensor(sampler_w, dtype=torch.double), len(ytr), replacement=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, sampler=s)
    else:
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = -1.0 if start is None else start
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_state, best_ep, bad, hist = None, -1, 0, []
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            l = loss_fn(forward(xb), yb)
            l.backward()
            opt.step()
            tl += float(l) * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            sc = float(score(forward(Xv)))
        hist.append(dict(epoch=ep, train_loss=tl / len(ytr), val_score=sc))
        if sc > best + 1e-4:
            best, best_ep, bad = sc, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state if best_state is not None else initial)  # never the last epoch by accident
    model.eval()
    return dict(best=best, best_epoch=best_ep, improved=best_state is not None, history=hist)


def _warm_rows(old_w, old_b, old_names, new_names, protos, scale_ref=None):
    """New linear rows: copies of the old rows by name; added names start at their class prototype, scaled to the mean
    norm of the old rows, with the mean old bias."""
    import torch

    n, d = len(new_names), old_w.shape[1]
    W, b = torch.zeros(n, d), torch.zeros(n)
    oi = {k: i for i, k in enumerate(old_names)}
    is_new = np.array([k not in oi for k in new_names])
    norm = float(old_w.norm(dim=1).mean())
    for j, k in enumerate(new_names):
        if k in oi:
            W[j], b[j] = old_w[oi[k]], old_b[oi[k]]
        else:
            p = protos[k]
            W[j], b[j] = p / (p.norm() + 1e-8) * norm, float(old_b.mean())
    return W, b, is_new


def _mask_hooks(lin, is_new):
    import torch

    m = torch.tensor(is_new, dtype=torch.float32)
    return [lin.weight.register_hook(lambda g: g * m[:, None]), lin.bias.register_hook(lambda g: g * m)]


def _retrained(cfg, vd, te, y, new_lt, old_lt, old, ls) -> dict:
    """Test photos of the retrained species, by where they were taken: share named right before and after."""
    out = {}
    place = vd.rows.query_place.values[te]
    for t in cfg.get("retrain", []):
        for p in {None if p != p else p for p in place[y[te] == ls.index[t]]}:
            m = (y[te] == ls.index[t]) & (np.array([None if q != q else q for q in place]) == p)
            name = f"{ls.commons[ls.index[t]]} ({ {v: k for k, v in PLACES.items()}.get(p, p) })"
            out[name] = dict(n=int(m.sum()), before=float((old_lt[m].argmax(1) == old.index[t]).mean()),
                             after=float((new_lt[m].argmax(1) == ls.index[t]).mean()))
    return out


def extend_vision(profile, args):
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score

    from ..ml.calibration import (calibration_report, conformal_report, conformal_threshold, fit_temperature,
                                  risk_coverage, softmax)
    from ..ml.data import LabelSpace, vision_data
    from ..ml.training import HierHead, cls_metrics, confusion, load_checkpoint, make_head, make_loss, save_checkpoint
    from .train import _report, _state, _version, _vision_split, zero_shot

    t0 = time.time()
    torch.set_num_threads(8)
    cfg = config()
    base = registry.champion("vision-species")
    st, card0 = load_checkpoint("vision-species", base)
    if st["kind"] != "frozen_probe" or st["probe_hidden"]:
        raise RuntimeError(f"extend-vision expects a linear frozen-probe champion; {base} is {st['kind']}")
    old = LabelSpace.from_json(st["labels"])
    vd = vision_data(min_train=10)
    ls, n = vd.ls, len(vd.ls.taxa)
    missing = sorted(set(old.taxa) - set(ls.taxa))
    if missing:
        raise RuntimeError(f"existing classes missing from the extended label space: {missing}")
    added = [t for t in ls.taxa if t not in set(old.taxa)]
    want = {sp["taxon_id"] for sp in cfg["species"]}
    if set(added) != want:
        raise RuntimeError(f"added classes {sorted(added)} differ from the approved list {sorted(want)} "
                           f"(missing {sorted(want - set(added))}, unexpected {sorted(set(added) - want)})")
    tr, va, te = _vision_split(vd)
    X, y = vd.emb, vd.y
    version = _version()
    log(f"extend-vision from {base}: {len(old.taxa)} -> {n} classes; images train {len(tr)} val {len(va)} test {len(te)}")
    rep_v = json.loads((TR / "vision.json").read_text(encoding="utf8")) if (TR / "vision.json").exists() else {}
    probe_key = rep_v.get("selected_probe", "ce+sampler")
    loss_kind, use_sampler = st.get("loss", "ce"), "+sampler" in probe_key
    lf = make_loss(loss_kind, n, y[tr])
    sw = 1.0 / np.bincount(y[tr], minlength=n)[y[tr]] if use_sampler else None
    macro = lambda logits: f1_score(y[va], logits.argmax(1).numpy(), average="macro", labels=list(range(n)), zero_division=0)

    # ---- species head: warm start ----------------------------------------------------------------------------------------
    old_head = make_head(768, len(old.taxa), 0)
    old_head.load_state_dict(st["probe_state"])
    old_head.eval()
    head = make_head(768, n, 0)
    head[0].load_state_dict(old_head[0].state_dict())
    with torch.no_grad():
        H = old_head[0](torch.tensor(X[tr], dtype=torch.float32))
        mu = H.mean(0)
        again = np.isin(np.array(ls.taxa), cfg.get("retrain", []))  # existing rows that stage 1 may change as well
        protos = {t: H[torch.tensor(y[tr] == ls.index[t])].mean(0) - mu for t in added}
        W, b, is_new = _warm_rows(old_head[2].weight, old_head[2].bias, old.taxa, ls.taxa, protos)
        is_new = is_new | again
        head[2].weight.copy_(W)
        head[2].bias.copy_(b)
    old_rows = head[2].weight[~torch.tensor(is_new)].detach().clone(), head[2].bias[~torch.tensor(is_new)].detach().clone()
    ln0 = {k: v.clone() for k, v in head[0].state_dict().items()}

    for p in head[0].parameters():
        p.requires_grad_(False)
    hooks = _mask_hooks(head[2], is_new)
    s1 = _fit_rows(head, head, lf, [head[2].weight, head[2].bias], 2e-3, 0.0, 60, 10, X[tr], y[tr], X[va], macro, sw)
    for h in hooks:
        h.remove()
    same = (torch.equal(head[2].weight[~torch.tensor(is_new)], old_rows[0]) and torch.equal(head[2].bias[~torch.tensor(is_new)], old_rows[1])
            and all(torch.equal(head[0].state_dict()[k], v) for k, v in ln0.items()))
    if not same:
        raise RuntimeError("stage 1 changed an existing class row: stop")
    log(f"extend-vision stage 1 (new rows only): val macro-F1 {s1['best']:.4f} at epoch {s1['best_epoch']}; old rows unchanged")
    for p in head.parameters():
        p.requires_grad_(True)
    s2 = _fit_rows(head, head, lf, list(head.parameters()), 1e-4, 1e-3, 30, 8, X[tr], y[tr], X[va], macro, sw,
                   start=s1["best"], seed=1)
    log(f"extend-vision stage 2 (whole head, lr 1e-4, replay of all {len(tr)} training images): "
        f"val macro-F1 {s2['best']:.4f}; {'kept' if s2['improved'] else 'not better than stage 1: stage 1 kept'}")
    head.eval()

    # ---- taxonomy heads: warm start the same way -------------------------------------------------------------------------
    levels = dict(species=ls.names, genus=ls.genus, family=ls.family, order=ls.order)
    vocab = {k: sorted(set(v)) for k, v in levels.items()}
    maps = {k: np.array([vocab[k].index(v[i]) for i in range(n)]) for k, v in levels.items()}
    sizes = {k: len(v) for k, v in vocab.items()}
    oh = HierHead.build(768, st["hier_sizes"])
    oh.load_state_dict(st["hier_state"])
    hh = HierHead.build(768, sizes)
    hh.norm.load_state_dict(oh.norm.state_dict())
    new_masks = {}
    with torch.no_grad():
        Hh = oh.norm(torch.tensor(X[tr], dtype=torch.float32))
        mu_h = Hh.mean(0)
        for lv in sizes:
            lab = maps[lv][y[tr]]
            pr = {vocab[lv][j]: Hh[torch.tensor(lab == j)].mean(0) - mu_h for j in range(sizes[lv]) if (lab == j).any()}
            W, b, new_masks[lv] = _warm_rows(oh.heads[lv].weight, oh.heads[lv].bias, st["hier_labels"][lv], vocab[lv], pr)
            new_masks[lv] = new_masks[lv] | np.isin(vocab[lv], sorted({levels[lv][i] for i in np.flatnonzero(again)}))
            hh.heads[lv].weight.copy_(W)
            hh.heads[lv].bias.copy_(b)
    Yh = {k: torch.tensor(maps[k]) for k in sizes}
    wts = (("species", 1.0), ("genus", 0.5), ("family", 0.5), ("order", 0.5))
    h_loss = lambda out, yb: sum(F.cross_entropy(out[lv], Yh[lv][yb]) * w for lv, w in wts)
    h_acc = lambda out: (out["species"].argmax(1).numpy() == maps["species"][y[va]]).mean()
    for p in hh.norm.parameters():
        p.requires_grad_(False)
    hooks = [h for lv in sizes for h in _mask_hooks(hh.heads[lv], new_masks[lv])]
    h1 = _fit_rows(hh, hh, h_loss, [p for lv in sizes for p in hh.heads[lv].parameters()], 2e-3, 0.0, 60, 10,
                   X[tr], y[tr], X[va], h_acc)
    for h in hooks:
        h.remove()
    for p in hh.parameters():
        p.requires_grad_(True)
    h2 = _fit_rows(hh, hh, h_loss, list(hh.parameters()), 1e-4, 1e-3, 30, 8, X[tr], y[tr], X[va], h_acc,
                   start=h1["best"], seed=1)
    hh.eval()
    with torch.no_grad():
        o = hh(torch.tensor(X[te], dtype=torch.float32))
    hier_metrics = {f"{k}_top1": float((o[k].argmax(1).numpy() == maps[k][y[te]]).mean()) for k in sizes}
    log(f"extend-vision taxonomy heads: {hier_metrics}")

    # ---- calibration on validation, metrics on test ------------------------------------------------------------------------
    with torch.no_grad():
        lv_ = head(torch.tensor(X[va], dtype=torch.float32)).numpy()
        lt_ = head(torch.tensor(X[te], dtype=torch.float32)).numpy()
    T = fit_temperature(lv_, y[va])
    qhat = conformal_threshold(softmax(lv_, T), y[va], 0.1)
    pt = softmax(lt_, T)
    test_m = cls_metrics(y[te], lt_, n)
    new_idx = np.array([ls.index[t] for t in added])
    on_new = np.isin(y[te], new_idx)
    old_pos = np.array([ls.index[t] for t in old.taxa])  # new index of each old class
    with torch.no_grad():
        base_lt = old_head(torch.tensor(X[te][~on_new], dtype=torch.float32)).numpy()
    inv = {int(p): i for i, p in enumerate(old_pos)}
    y_old = np.array([inv[int(v)] for v in y[te][~on_new]])  # the same rows in the original model's label order
    from sklearn.metrics import f1_score

    def sub(m, yy=None, lg=None):
        """Headline metrics; for a subset of classes the macro-F1 averages over the classes present in it (averaging
        over all 83 would count every absent class as F1 0)."""
        m = {k: m[k] for k in ("n", "top1", "top5", "macro_f1", "balanced_accuracy")}
        if yy is not None:
            m["macro_f1"] = float(f1_score(yy, lg.argmax(1), labels=np.unique(yy), average="macro", zero_division=0))
        return m
    top3 = lambda yy, lg: float(np.mean([yy[i] in np.argsort(-lg[i])[:3] for i in range(len(yy))]))
    out = dict(
        version=version, parent=base, species_before=len(old.taxa), species=n,
        added=[dict(taxon_id=t, name=ls.names[ls.index[t]], common=ls.commons[ls.index[t]]) for t in added],
        images=dict(train=len(tr), val=len(va), test=len(te), test_added_species=int(on_new.sum())),
        method=dict(loss=loss_kind, sampler=use_sampler, stage1=dict(lr=2e-3, weight_decay=0.0, trained="new rows only"),
                    stage2=dict(lr=1e-4, weight_decay=1e-3, trained="whole head", replay=f"all {len(tr)} training images"),
                    backbone="frozen BioCLIP 2 (unchanged)"),
        stage1=dict(val_macro_f1=s1["best"], best_epoch=s1["best_epoch"], epochs=len(s1["history"]), old_rows_unchanged=same),
        stage2=dict(val_macro_f1=s2["best"], best_epoch=s2["best_epoch"], epochs=len(s2["history"]), kept=s2["improved"]),
        test_all=sub(test_m) | dict(top3=top3(y[te], lt_)),
        test_existing_classes=dict(
            extended=sub(cls_metrics(y[te][~on_new], lt_[~on_new], n), y[te][~on_new], lt_[~on_new]) | dict(top3=top3(y[te][~on_new], lt_[~on_new])),
            original=sub(cls_metrics(y_old, base_lt, len(old.taxa))) | dict(top3=top3(y_old, base_lt))),
        test_added_classes=(sub(cls_metrics(y[te][on_new], lt_[on_new], n), y[te][on_new], lt_[on_new])
                            | dict(top3=top3(y[te][on_new], lt_[on_new]))) if on_new.any() else None,
        retrained=_retrained(cfg, vd, te, y, lt_, base_lt, old, ls) if not added else None,
        hierarchical=hier_metrics | dict(stage1_val_species_acc=h1["best"], stage2_val_species_acc=h2["best"], stage2_kept=h2["improved"]),
        calibration=calibration_report(lt_, y[te], T), temperature=T, conformal_qhat=qhat,
        risk_coverage=risk_coverage(pt.max(1), (pt.argmax(1) == y[te]).astype(float)),
        conformal_90=conformal_report(pt, y[te], qhat), per_class=test_m["per_class"], confusion=confusion(y[te], lt_.argmax(1), n),
        history=dict(stage1=s1["history"], stage2=s2["history"], hier_stage1=h1["history"], hier_stage2=h2["history"]))
    log(f"extend-vision test: all top-1 {out['test_all']['top1']:.3f}; existing classes {out['test_existing_classes']['extended']['top1']:.3f} "
        f"(original {out['test_existing_classes']['original']['top1']:.3f}); added classes "
        f"{out['test_added_classes']['top1'] if out['test_added_classes'] else 'none'}; retrained {out['retrained']}")
    zs = zero_shot(vd, te)
    state = dict(kind="frozen_probe", labels=ls.to_json(), temperature=T, conformal_qhat=qhat, loss=loss_kind,
                 probe_state=_state(head), probe_hidden=0, tail_state=None, hier_state=_state(hh), hier_sizes=sizes,
                 hier_labels=vocab, zero_shot_text=zs["text"], parent=base, extension=cfg["id"], added_taxa=added)
    metrics = {k: v for k, v in test_m.items() if k != "per_class"}
    card = save_checkpoint("vision-species", version, state, dict(
        task="species recognition from images", metrics=metrics, data=out["images"], selected="frozen_probe (extended head)",
        parent=base, extension=cfg["id"], added_species=len(added),
        method="warm start from the parent's head: stage 1 new rows only, stage 2 whole head at lr 1e-4 with replay"))
    promote = "--promote" in (args.rest or [])
    registry.register("vision-species", version, metrics, card, promote=promote,
                      note=f"extend-vision from {base} (+{len(added)} species, {cfg['id']})")
    out["promoted"] = promote
    out["seconds"] = round(time.time() - t0)
    _report("vision_extension", out)
    log(f"extend-vision: registered {version} ({'champion' if promote else 'candidate'}); {out['seconds']} s")
    return out


# ============================================================ evaluation: original vs extended ==========================
EVAL = REPORTS / "evaluation"


def _novelty_for(model_version: str) -> str | None:
    """The newest open-set policy whose image scorer was fitted for this vision model."""
    from ..config import CKPT

    for d in sorted((CKPT / "novelty").iterdir(), reverse=True):
        f = d / "image_scorer.npz"
        if f.exists() and str(np.load(f, allow_pickle=True)["model_version"]) == model_version:
            return d.name
    return None


def _outputs(version: str, X: np.ndarray):
    import torch

    from ..ml.data import LabelSpace
    from ..ml.training import load_checkpoint, make_head

    st, _ = load_checkpoint("vision-species", version)
    ls = LabelSpace.from_json(st["labels"])
    head = make_head(768, len(ls.taxa), st["probe_hidden"])
    head.load_state_dict(st["probe_state"])
    head.eval()
    with torch.no_grad():
        logits = head(torch.tensor(X, dtype=torch.float32)).numpy()
    return ls, logits, float(st["temperature"])


def _decisions(nov_version: str, logits, emb, T, qfeat) -> np.ndarray:
    """The registered open-set decision for every row, exactly as at inference: quality gate, novelty, confidence."""
    import joblib

    from ..config import CKPT
    from ..ml.calibration import softmax
    from .openset import load_policy

    pol, sc = load_policy(nov_version)
    P, S = pol["image"], sc["image"]
    nov = P.novelty(S.scores(logits, emb))
    conf = softmax(logits, T).max(1)
    qf = CKPT / "novelty" / nov_version / "image_quality.joblib"
    pc = joblib.load(qf)["model"].predict_proba(np.c_[qfeat, conf])[:, 1] if qf.exists() else None
    return np.array([P.decide(float(nov[i]), float(conf[i]), None, None if pc is None else float(pc[i]))[0]
                     for i in range(len(logits))])


def _publish_champion_report(rep: dict):
    """The dashboard (Overview, Visual analysis) reads the champion's test figures from training/vision.json. When the
    extended model is the champion, its held-out figures go in that 'champion' section; the original section is kept
    unchanged under 'champion_before_extension' (and restored if the original model is the champion again)."""
    from ..ml import registry as reg

    p = TR / "vision.json"
    v = json.loads(p.read_text(encoding="utf8"))
    before = v.get("champion_before_extension")
    if reg.champion("vision-species") == rep["version"]:
        v.setdefault("champion_before_extension", v["champion"])
        t = rep["test_all"]
        v["champion"] = dict(kind=f"{v['champion_before_extension'].get('kind', 'frozen_probe')} (extended)",
                             probe=v["champion_before_extension"].get("probe"), version=rep["version"], parent=rep["parent"],
                             test=dict(n=t["n"], top1=t["top1"], top5=t["top5"], top3=t.get("top3"), macro_f1=t["macro_f1"],
                                       balanced_accuracy=t["balanced_accuracy"], per_class=rep["per_class"]),
                             calibration=rep["calibration"], risk_coverage=rep["risk_coverage"], conformal_90=rep["conformal_90"],
                             confusion=rep["confusion"], species=rep["species"],
                             note=f"extended head ({rep['species']} species); figures from reports/training/vision_extension.json")
        v["labels_extended"] = rep.get("added")
    elif before is not None:  # the original model is the champion again (e.g. after a rollback)
        v["champion"] = before
        v.pop("champion_before_extension", None)
        v.pop("labels_extended", None)
    else:
        return
    p.write_text(json.dumps(v, indent=1, default=float), encoding="utf8")


def compare_vision(profile, args):
    """Original vs extended model on the same held-out photos: classifier metrics, the full open-set decision with each
    model's own fitted policy, per-species precision/recall/F1, dangerous-species recall and a confusion matrix."""
    import pandas as pd
    from sklearn.metrics import precision_recall_fscore_support

    from ..ml.calibration import calibration_report, softmax
    from ..ml.data import vision_data
    from ..ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR

    rep = json.loads((TR / "vision_extension.json").read_text(encoding="utf8"))
    A, B = rep["parent"], rep["version"]
    vd = vision_data(min_train=1)
    rows, X = vd.rows, vd.emb
    split, truth = rows.split.values.astype(str), rows.taxon_id.values.astype(int)
    q = rows[["img_blur", "img_brightness", "img_contrast", "img_low_light", "img_monochrome"]].astype(float).fillna(0).values
    q[:, 0] = np.log1p(np.maximum(q[:, 0], 0))
    added = {s["taxon_id"] for s in config()["species"]}
    danger = set(dangerous_taxa())
    out = dict(original=A, extended=B, policies={}, sets={}, targets={})
    res = {}
    for name, v in (("original", A), ("extended", B)):
        ls, logits, T = _outputs(v, X)
        nv = _novelty_for(v)
        out["policies"][name] = nv
        order = np.argsort(-logits, 1)
        taxa = np.array(ls.taxa)
        cats = None
        if nv:  # the open-set decision only for the rows evaluated below (the distance step is heavy on CPU)
            ev = np.isin(split, ["test", "xregion_test", "unknown_test"])
            cats = np.full(len(X), "", dtype=object)
            cats[ev] = _decisions(nv, logits[ev], X[ev], T, q[ev])
        res[name] = dict(ls=ls, logits=logits, T=T, pred=taxa[order[:, 0]], top3=taxa[order[:, :3]], cats=cats)
    known_B = set(res["extended"]["ls"].taxa)
    known_A = set(res["original"]["ls"].taxa)
    sets = {"test_existing_species": (split == "test") & np.isin(truth, list(known_A)),
            "test_added_species": (split == "test") & np.isin(truth, list(added)),
            "test_all_species": (split == "test") & np.isin(truth, list(known_B)),
            "cross_region_test_existing_species": (split == "xregion_test") & np.isin(truth, list(known_A)),
            "unknown_test_species": (split == "unknown_test") & ~np.isin(truth, list(added))}
    for sname, m in sets.items():
        out["sets"][sname] = dict(n=int(m.sum()), species=int(len(set(truth[m]))))
        for name, r in res.items():
            d = dict(top1=float((r["pred"][m] == truth[m]).mean()) if m.any() else None,
                     top3=float(np.mean([truth[i] in r["top3"][i] for i in np.where(m)[0]])) if m.any() else None)
            if r["cats"] is not None and m.any():
                c, ok = r["cats"][m], r["pred"][m] == truth[m]
                d.update(named_correctly=float(((c == KNOWN) & ok).mean()), named_wrongly=float(((c == KNOWN) & ~ok).mean()),
                         withheld_uncertain=float((c == AMBIGUOUS).mean()), unfamiliar=float((c == UNFAMILIAR).mean()),
                         noise=float((c == NOISE).mean()))
                if sname == "unknown_test_species":
                    d = dict(false_known_rate=float((c == KNOWN).mean()), flagged_unfamiliar=float((c == UNFAMILIAR).mean()),
                             withheld_uncertain=float((c == AMBIGUOUS).mean()))
            out["sets"][sname][name] = d
    # per-species precision / recall / F1 on the test photos of all species (classifier top-1 and full decision)
    m = sets["test_all_species"]
    labels = sorted(known_B)
    names = {t: (res["extended"]["ls"].commons[i] or res["extended"]["ls"].names[i]) for i, t in enumerate(res["extended"]["ls"].taxa)}
    per = {}
    for name, r in res.items():
        pr, rc, f1, sup = precision_recall_fscore_support(truth[m], r["pred"][m], labels=labels, zero_division=0)
        named = (r["cats"][m] == KNOWN) & (r["pred"][m] == truth[m]) if r["cats"] is not None else None
        for i, t in enumerate(labels):
            sel = truth[m] == t
            per.setdefault(int(t), dict(species=names[t], test_photos=int(sup[i]), added=t in added, dangerous=t in danger))[name] = dict(
                precision=round(float(pr[i]), 4), recall=round(float(rc[i]), 4), f1=round(float(f1[i]), 4),
                named_correctly=None if named is None else round(float(named[sel].mean()), 4) if sel.any() else None,
                in_label_space=t in set(r["ls"].taxa))
    out["per_species"] = per
    # dangerous species: recall of the classifier (top-1) and of the full decision (named correctly), and how often a
    # photo of a dangerous species is named as ANY dangerous species (what an alert needs)
    dz = {}
    for t in sorted(danger):
        sel = m & (truth == t)
        if not sel.any():
            continue
        dz[int(t)] = dict(species=names.get(t, t), test_photos=int(sel.sum()))
        for name, r in res.items():
            c = r["cats"][sel] if r["cats"] is not None else None
            dz[int(t)][name] = dict(top1_recall=float((r["pred"][sel] == t).mean()),
                                    named_correctly=None if c is None else float(((c == KNOWN) & (r["pred"][sel] == t)).mean()),
                                    named_as_any_dangerous=None if c is None else float(((c == KNOWN) & np.isin(r["pred"][sel], list(danger))).mean()))
    out["dangerous_species"] = dz
    # confusion matrix of the extended model on every test photo (rows: true species, columns: predicted)
    cm = pd.crosstab(pd.Series([names[t] for t in truth[m]], name="true"),
                     pd.Series([names.get(t, str(t)) for t in res["extended"]["pred"][m]], name="predicted"))
    EVAL.mkdir(parents=True, exist_ok=True)
    cm.to_csv(EVAL / "confusion_extended_test.csv")
    off = [(i, j, int(cm.loc[i, j])) for i in cm.index for j in cm.columns if i != j and cm.loc[i, j] > 0]
    out["most_confused"] = [dict(true=i, predicted=j, photos=n) for i, j, n in sorted(off, key=lambda x: -x[2])[:15]]
    # calibration on test photos (temperature fitted on validation photos)
    for name, r in res.items():
        mm = sets["test_all_species"] if name == "extended" else sets["test_existing_species"]
        idx = r["ls"].index
        out.setdefault("calibration", {})[name] = calibration_report(r["logits"][mm], np.array([idx[t] for t in truth[mm]]), r["T"])
    e = out["sets"]["test_all_species"]["extended"]
    worst = {k: v["extended"] for k, v in dz.items()}
    out["targets"] = dict(
        top1_at_least_0_90=dict(value=e["top1"], met=e["top1"] >= 0.90),
        dangerous_recall_at_least_0_95=dict(
            per_species_named_correctly={dz[k]["species"]: v["named_correctly"] for k, v in worst.items()},
            per_species_top1={dz[k]["species"]: v["top1_recall"] for k, v in worst.items()},
            met_top1=all(v["top1_recall"] >= 0.95 for v in worst.values()),
            met_named_correctly=all((v["named_correctly"] or 0) >= 0.95 for v in worst.values())))
    # an OPTION, not deployed: "possible dangerous animal" when the calibrated probability summed over the dangerous
    # species reaches a threshold fitted on VALIDATION photos for 95% recall; measured once on test photos
    r = res["extended"]
    pb = softmax(r["logits"], r["T"])
    dmask = np.isin(np.array(r["ls"].taxa), list(danger))
    D = pb[:, dmask].sum(1)
    isd, knownB = np.isin(truth, list(danger)), np.isin(truth, list(known_B))
    va, te = split == "val", split == "test"
    tau = next(float(t) for t in np.sort(np.unique(D[va & isd]))[::-1] if (D[va & isd] >= t).mean() >= 0.95)
    top3d = dmask[np.argsort(-r["logits"], 1)[:, :3]].any(1)
    out["dangerous_group_option"] = dict(
        rule="sum of calibrated probabilities over the dangerous species >= threshold (threshold fitted on validation)",
        deployed=False, threshold=tau, val_recall=float((D[va & isd] >= tau).mean()),
        test_recall=float((D[te & isd] >= tau).mean()), test_dangerous_photos=int((te & isd).sum()),
        test_false_alarm_non_dangerous_known=float((D[te & knownB & ~isd] >= tau).mean()),
        test_false_alarm_unknown_species=float((D[split == "unknown_test"] >= tau).mean()),
        test_recall_per_species={names[t]: float((D[te & (truth == t)] >= tau).mean()) for t in sorted(danger) if (te & (truth == t)).any()},
        test_dangerous_in_top3=float(top3d[te & isd].mean()))
    out["targets"]["dangerous_recall_at_least_0_95"]["group_option_test_recall"] = out["dangerous_group_option"]["test_recall"]
    _publish_champion_report(rep)
    (EVAL / "vision_comparison.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf8")
    log(f"compare-vision: {json.dumps(out['sets'], default=float)}")
    log(f"compare-vision targets: {json.dumps(out['targets'], default=float)}")
    return out


def eval_scenes(profile, args):
    """Caltech Camera Traps frames through the same per-frame path as uploaded videos (media.analyze_image ->
    visits._frame_entry). The only camera-trap fitting in that path is the detector threshold, fitted on the VALIDATION
    camera locations, so those are left out: empty frames come from the training and test locations (false alarms, per
    frame and as short clips of consecutive empty frames of one camera through the whole-video summary); animal frames
    come from the test locations (detection by day and at night in infrared, and which names are given)."""
    from ..config import RAW
    from ..ml import registry as reg
    from ..ml.vision.quality import load, quality_dict
    from ..services import media, visits
    from .camtrap import location_split

    sel = json.loads((RAW / "cct" / "selection.json").read_text(encoding="utf8"))
    part = location_split([r["location"] for r in sel])
    # ground truth "no animal" needs an explicit label (empty, or only a car); frames with NO annotation at all are
    # unlabelled in the dataset (checked by eye: some contain animals), so they are reported apart, never as empty
    is_empty = lambda r: bool(r["annotations"]) and {a["category"] for a in r["annotations"]} <= {"empty", "car"}
    test = [r for r in sel if (part[r["location"]] == "test") or (part[r["location"]] == "train" and is_empty(r))]
    champ = reg.champion("vision-species")
    art = EVAL / "scenes" / champ
    frames = []
    for k, r in enumerate(sorted(test, key=lambda r: (r["location"], r["date"]))):
        cats = sorted({a["category"] for a in r["annotations"]})
        im = load(open(r["file"], "rb").read())
        night = bool(quality_dict(im)["monochrome"])
        res = media.analyze_image(r["file"], art / r["id"])
        e = visits._frame_entry(art, k, r["file"], res) if res.get("status") == "completed" else dict(status=res.get("status"))
        frames.append(dict(id=r["id"], location=r["location"], date=r["date"], truth=cats, night=night,
                           n_true_animals=sum(1 for a in r["annotations"] if a["category"] != "empty"),
                           status=res.get("status"), animal_boxes=int(res.get("animal_count") or 0) if res.get("status") == "completed" else None,
                           decision=res.get("decision"), named=res.get("common") or res.get("species") if res.get("decision") == "KNOWN_SPECIES" else None,
                           entry=e))
        if k % 20 == 0:
            log(f"eval-scenes {k + 1}/{len(test)}")
    ok = [f for f in frames if f["status"] == "completed"]
    empty = [f for f in ok if f["truth"] and set(f["truth"]) <= {"empty", "car"}]
    unlabelled = [f for f in ok if not f["truth"]]
    anim = [f for f in ok if f["truth"] and not set(f["truth"]) <= {"empty", "car"}]
    rate = lambda xs, p: float(np.mean([p(x) for x in xs])) if xs else None
    clips = defaultdict(list)
    for f in empty:  # consecutive empty frames of one camera, in time order, as short clips of up to 8 frames
        clips[f["location"]].append(f)
    summaries = []
    for loc, fs in clips.items():
        for c in range(0, len(fs), 8):
            tl = [dict(f["entry"], time_s=float(i)) for i, f in enumerate(fs[c:c + 8])]
            s = visits._video_summary(tl, 2)
            summaries.append(dict(location=loc, frames=len(tl), status=s["status"], message=s["message"],
                                  species=[x["common"] or x["species"] for x in s["species"]]))
    out = dict(model=champ, locations=sorted({f["location"] for f in ok}), frames=len(frames), analysed=len(ok),
               empty=dict(frames=len(empty), night=sum(f["night"] for f in empty),
                          frames_with_animal_box=rate(empty, lambda f: f["animal_boxes"] > 0),
                          frames_with_a_species_named=rate(empty, lambda f: f["named"] is not None),
                          clips=len(summaries), clips_not_no_animal=sum(s["status"] != "no_animal" for s in summaries),
                          clips_with_species_named=sum(bool(s["species"]) for s in summaries), clip_results=summaries),
               animals=dict(frames=len(anim), categories=dict(Counter(c for f in anim for c in f["truth"])),
                            day=dict(frames=sum(not f["night"] for f in anim), detected=rate([f for f in anim if not f["night"]], lambda f: f["animal_boxes"] > 0)),
                            night=dict(frames=sum(f["night"] for f in anim), detected=rate([f for f in anim if f["night"]], lambda f: f["animal_boxes"] > 0)),
                            named=dict(Counter(f"{'/'.join(f['truth'])} -> {f['named']}" for f in anim if f["named"]))),
               unlabelled=dict(frames=len(unlabelled), with_animal_box=rate(unlabelled, lambda f: f["animal_boxes"] > 0),
                               note="no annotation in the dataset: ground truth unknown, not counted as empty"),
               per_frame=frames)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"scenes_{champ}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf8")
    log(f"eval-scenes ({champ}): empty {json.dumps({k: v for k, v in out['empty'].items() if k != 'clip_results'})}; "
        f"animals day {out['animals']['day']} night {out['animals']['night']}; named {out['animals']['named']}")
    return out


# ============================================================ ecology =================================================
def extend_ecology(profile, args):
    """Habitat (species distribution) models for added species that have none, without changing any existing species.

    Presence records come from the original acquisition query (research grade, not captive, the ecology bounding box,
    newest first, profile.gbif_per_species per species), cached per page, and are appended to
    raw/occurrences/inat_occurrences.jsonl (the previous file is kept as a copy). The new species are fitted with the
    original method and settings (EcologyModel.fit: LightGBM presence vs the same target-group background plus every
    other species' presences, spatial-block cross-validation), then copied into a copy of the champion. Existing
    species' boosters and profiles and the effort profiles are not touched (checked on sample points); the new species'
    season and hour ratios are re-expressed against the champion's effort profiles. Registered as a new ecology version
    and promoted; the previous version stays in the registry for rollback.
    """
    import copy
    import shutil

    import joblib

    from ..config import CKPT, ECO_BBOX
    from ..ml.datasets.sources import INAT2, INAT_LIMIT, OCC_FIELDS, OCC_ROOT, _occ_rows
    from ..ml.ecology import EcologyModel, load_points
    from ..utils.http import get_json
    from .ecology import _media_obs_ids
    from .scores import dump

    import os

    # LightGBM training hung once here (2026-12-21) with two copies of the MSVC OpenMP runtime loaded: its parallel
    # section waited forever for worker threads. Single-threaded training avoids that and takes minutes for a few species.
    os.environ.setdefault("ECHOES_LGB_THREADS", "1")
    t0 = time.time()
    champ = registry.champion("ecology")
    if not champ:
        raise RuntimeError("no ecology champion to extend")
    base = joblib.load(CKPT / "ecology" / champ / "model.joblib")
    added = [s for s in config()["species"] if int(s["taxon_id"]) not in base.models]
    if not added:
        log("extend-ecology: every added species already has a habitat model")
        return True
    bb = dict(swlat=ECO_BBOX["lat"][0], swlng=ECO_BBOX["lon"][0], nelat=ECO_BBOX["lat"][1], nelng=ECO_BBOX["lon"][1])
    pages = max(1, profile.gbif_per_species // 200)
    occ = OCC_ROOT / "inat_occurrences.jsonl"
    keep = OCC_ROOT / f"inat_occurrences.before-{config()['id']}.jsonl"
    if not keep.exists():
        shutil.copy2(occ, keep)
    have = {(r["obs_id"], r.get("query_taxon")) for r in _jsonl(occ)}
    new_rows, fetched = [], {}
    for s in added:
        t = int(s["taxon_id"])
        fetched[t] = 0
        for page in range(1, pages + 1):
            d = get_json(INAT2, dict(taxon_id=t, quality_grade="research", captive="false", per_page=200, page=page,
                                     order_by="id", order="desc", fields=OCC_FIELDS, **bb), INAT_LIMIT,
                         cache=OCC_ROOT / "species" / f"{t}_p{page}.json")
            got = [dict(r, kind="presence", query_taxon=t) for r in _occ_rows(d)]
            fetched[t] += len(got)
            new_rows += [r for r in got if (r["obs_id"], t) not in have]  # a re-run appends nothing twice
            if page * 200 >= d.get("total_results", 0):
                break
        log(f"extend-ecology: {s['name']}: {fetched[t]} presence records in the study region")
    with open(occ, "a", encoding="utf8") as f:
        for r in new_rows:
            f.write(json.dumps(r) + "\n")
    appended = sum(1 for _ in open(occ, encoding="utf8")) - sum(1 for _ in open(keep, encoding="utf8"))
    points, stats = load_points(_media_obs_ids())
    log(f"extend-ecology: {stats}; fitting {len(added)} species (features for every point are computed, ~30 min on CPU)")
    fresh = EcologyModel()
    fit = fresh.fit(points, [int(s["taxon_id"]) for s in added], log=log)
    ext = copy.deepcopy(base)
    for t, m in fresh.models.items():
        prof = dict(fresh.profiles[t])
        mr, hr = np.asarray(prof["month_ratio"]), np.asarray(prof["hour_ratio"])
        prof["month_ratio"] = (mr * fresh.effort_month / base.effort_month).tolist()  # same counts, champion's effort
        prof["hour_ratio"] = (hr * fresh.effort_hour / base.effort_hour).tolist()
        ext.models[t], ext.profiles[t], ext.cv[t] = m, prof, fresh.cv[t]
    # existing species unchanged: identical predictions on sample points, identical effort profiles
    from ..ml.ecology import featurize

    Xs, _ = featurize(points[:: max(1, len(points) // 300)][:300])
    same = all(np.array_equal(base.models[t].predict(Xs), ext.models[t].predict(Xs)) for t in base.models) and \
        np.array_equal(base.effort_month, ext.effort_month) and np.array_equal(base.effort_hour, ext.effort_hour)
    if not same:
        raise RuntimeError("existing species changed during the extension; nothing registered")
    version = time.strftime("v%Y%m%d-%H%M%S")
    d = CKPT / "ecology" / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(ext, d / "model.joblib")
    per = {str(t): dict(name=next(s["name"] for s in added if int(s["taxon_id"]) == t), **fresh.cv[t]) for t in fresh.models}
    aucs = [v["spatial_block_auc"] for v in per.values() if v.get("spatial_block_auc") is not None]
    skipped = [s["name"] for s in added if int(s["taxon_id"]) not in fresh.models]
    metrics = dict(added_species_models=len(fresh.models), added_mean_spatial_block_auc=float(np.mean(aucs)) if aucs else None,
                   species_models=len(ext.models), existing_species_unchanged=True)
    card = dict(name="ecology", version=version, parent=champ, task="presence-only species distribution (relative suitability)",
                method="champion plus LightGBM models for added species, same settings and background; spatial-block CV",
                data=dict(stats, presence_rows_appended=appended, fetched_per_species=fetched), metrics=metrics,
                skipped_too_few_records=skipped)
    (d / "card.json").write_text(json.dumps(card, indent=1), encoding="utf8")
    registry.register("ecology", version, metrics, card, promote=True, note=f"extend-ecology ({config()['id']})")
    dump(dict(version=version, parent=champ, seconds=round(time.time() - t0), points=stats, added=per, skipped=skipped,
              fetched_per_species=fetched, existing_species_unchanged=True), REPORTS / "training" / "ecology_extension.json")
    log(f"extend-ecology: {len(fresh.models)} species added (mean spatial-block AUC {metrics['added_mean_spatial_block_auc']}), "
        f"{len(skipped)} skipped for too few records; registered {version} (parent {champ})")
    return True
