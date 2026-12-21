"""Agent 2 (data quality): cleaning, canonical observation table, imputation and leakage-safe splits.

Outputs
  processed/observations.parquet      canonical schema, one row per observation event
  processed/preprocessing_report.json before/after statistics for every cleaning rule
  data/splits/*.csv                   frozen split manifests (ids only), hashes in data/manifests/splits.json
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import MANIFESTS, PROCESSED, RAW, SPLITS
from ..ml.datasets import environment as env
from ..ml.datasets import taxonomy as tx
from ..utils.logs import log

SCHEMA_VERSION = "1.0.0"


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _load_raw() -> list[dict]:
    rows = [json.loads(l) for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8")]
    merged = {}
    for r in rows:
        m = merged.get(r["obs_id"])
        if m is None:
            merged[r["obs_id"]] = dict(r, roles=[r["role"]], fetched_modes=[r["fetched_for"]])
            continue
        m["roles"].append(r["role"])
        m["fetched_modes"].append(r["fetched_for"])
        for k in ("photo", "sound"):
            if not m.get(k) and r.get(k):
                m[k] = r[k]
    out = []
    for m in merged.values():
        roles = set(m["roles"])
        m["role"] = ("known" if "known" in roles else "unknown_val" if "unknown_val" in roles else
                     "unknown_test" if "unknown_test" in roles else "known_xregion")
        out.append(m)
    return out, len(rows)


def _media_status(kind: str, obs: dict) -> dict:
    from ..ml.datasets.inat import media_path

    if not obs.get(kind) or not obs[kind].get("url"):
        return dict(status="absent")
    _, p = media_path(kind, obs)
    meta = Path(str(p) + ".meta.json")
    if Path(str(p) + ".skip").exists():
        return dict(status="too_large", path=str(p))
    if not p.exists() or not meta.exists():
        return dict(status="not_downloaded", path=str(p))
    m = json.loads(meta.read_text(encoding="utf8"))
    if m.get("bytes", 0) == 0:
        return dict(status="empty", path=str(p))
    return dict(status="ok", path=str(p), sha256=m["sha256"], bytes=m["bytes"], truncated=m.get("truncated", False))


def _hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def preprocess(profile, args):
    import pandas as pd

    from .embed import PHOTO_DIR, SOUND_DIR, load_photo_embeddings, load_sound_embeddings

    t0 = time.time()
    report = dict(schema_version=SCHEMA_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rules={})
    obs, raw_n = _load_raw()
    report["raw_records"] = raw_n
    report["merged_observations"] = len(obs)
    report["rules"]["merge_same_observation_across_queries"] = dict(before=raw_n, after=len(obs))

    # ---- media status, decode failures, quality -----------------------------------------------------------------
    pe = load_photo_embeddings()
    p_idx = {int(i): k for k, i in enumerate(pe["ids"])}
    se = load_sound_embeddings()
    s_idx = {int(i): k for k, i in enumerate(se["ids"])}
    fails = {}
    for d in (PHOTO_DIR, SOUND_DIR):
        f = d / "failures.jsonl"
        if f.exists():
            for l in open(f, encoding="utf8"):
                j = json.loads(l)
                fails[(d.name, int(j["id"]))] = j["error"]
    stat = Counter()
    for o in obs:
        for kind, emb_idx, dname in (("photo", p_idx, "photos"), ("sound", s_idx, "sounds")):
            ms = _media_status(kind, o)
            mid = (o.get(kind) or {}).get("id")
            if ms["status"] == "ok" and (dname, mid) in fails:
                ms = dict(ms, status="corrupt", error=fails[(dname, mid)])
            elif ms["status"] == "ok" and mid not in emb_idx:
                ms = dict(ms, status="not_embedded")
            o[f"{kind}_status"] = ms
            stat[f"{kind}:{ms['status']}"] += 1
    report["media_status"] = dict(stat)

    # ---- exact duplicates (sha256) ----------------------------------------------------------------------------
    dup = 0
    for kind in ("photo", "sound"):
        first = {}
        for o in obs:
            ms = o[f"{kind}_status"]
            if ms["status"] != "ok":
                continue
            h = ms["sha256"]
            if h in first and first[h] != o["obs_id"]:
                o[f"{kind}_status"] = dict(ms, status="exact_duplicate", duplicate_of=first[h])
                dup += 1
            else:
                first[h] = o["obs_id"]
    report["rules"]["exact_duplicate_media_sha256"] = dict(removed=dup)

    # ---- near duplicates: perceptual hash for photos, embedding similarity for sounds -------------------------------
    uf = UnionFind()
    ph = [(o["obs_id"], pe["phash"][p_idx[o["photo"]["id"]]]) for o in obs if o["photo_status"]["status"] == "ok"]
    near_p = 0
    by_prefix = defaultdict(list)  # bucket by 4 hex chars of 4 hash slices: any pair within distance 4 shares one slice
    for oid, h in ph:
        for s in range(4):
            by_prefix[(s, h[s * 4:(s + 1) * 4])].append((oid, h))
    seen_pairs = set()
    for bucket in by_prefix.values():
        if len(bucket) > 200:
            continue
        for i in range(len(bucket)):
            for j in range(i + 1, len(bucket)):
                a, b = bucket[i], bucket[j]
                key = (min(a[0], b[0]), max(a[0], b[0]))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                if _hamming(a[1], b[1]) <= 4:
                    uf.union(f"o{a[0]}", f"o{b[0]}")
                    near_p += 1
    sound_obs = [o for o in obs if o["sound_status"]["status"] == "ok"]
    near_s = 0
    if sound_obs:
        M = np.stack([se["emb"][se["offsets"][s_idx[o["sound"]["id"]]]:se["offsets"][s_idx[o["sound"]["id"]] + 1]].mean(0)
                      for o in sound_obs])
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
        S = M @ M.T
        ii, jj = np.where(np.triu(S, 1) >= 0.995)
        for i, j in zip(ii, jj):
            uf.union(f"o{sound_obs[i]['obs_id']}", f"o{sound_obs[j]['obs_id']}")
            near_s += 1
    report["rules"]["near_duplicates"] = dict(photo_pairs_phash_le4=near_p, sound_pairs_cos_ge_0995=near_s,
                                              note="near-duplicates are forced into the same split (leakage control)")

    # ---- taxonomy, annotations, coordinates, time, environment ---------------------------------------------------
    weather = {}
    wf = RAW / "environment" / "weather.json"
    if wf.exists():
        weather = json.loads(wf.read_text(encoding="utf8"))
    rows = []
    for o in obs:
        lin = tx.lineage(o["taxon_id"])
        nc = tx.name_check(o["taxon_id"])
        agree, dis = o.get("agreements") or 0, o.get("disagreements") or 0
        ann_conf = (agree + 1) / (agree + dis + 2)  # Laplace-smoothed agreement rate
        coords_ok = env.valid_coords(o.get("lat"), o.get("lon"))
        acc = o.get("positional_accuracy")
        precision = ("missing" if not coords_ok else "obscured" if o.get("obscured") else
                     "imprecise" if (acc or 0) > 5000 else "unknown_accuracy" if acc is None else "precise")
        t = env.parse_time(o.get("observed_on"), o.get("time_observed_at"))
        cov = env.covariates(o.get("lat") if coords_ok else None, o.get("lon") if coords_ok else None,
                             t["month"], t["hour"], online=False)
        w = weather.get(f"{t['date']}|{round(o['lat'], 2):.2f},{round(o['lon'], 2):.2f}") if (coords_ok and t["date"]) else None
        ps, ss = o["photo_status"], o["sound_status"]
        pq = pe["quality"][p_idx[o["photo"]["id"]]] if ps["status"] == "ok" else {}
        sq = se["quality"][s_idx[o["sound"]["id"]]] if ss["status"] == "ok" else {}
        label_status = ("species" if o.get("taxon_rank") == "species" else "coarser_rank")
        contested = dis > 0 and dis >= agree
        rows.append(dict(
            observation_id=f"inat:{o['obs_id']}", obs_id=o["obs_id"], source_dataset="iNaturalist",
            source_url=f"https://www.inaturalist.org/observations/{o['obs_id']}", licence=o.get("license"),
            photo_id=(o.get("photo") or {}).get("id"), photo_path=ps.get("path"), photo_status=ps["status"],
            photo_licence=(o.get("photo") or {}).get("license"), photo_attribution=(o.get("photo") or {}).get("attribution"),
            sound_id=(o.get("sound") or {}).get("id"), sound_path=ss.get("path"), sound_status=ss["status"],
            sound_licence=(o.get("sound") or {}).get("license"), sound_attribution=(o.get("sound") or {}).get("attribution"),
            sound_truncated=bool(ss.get("truncated")),
            taxon_id=o["taxon_id"], original_label=o.get("taxon_name"), scientific_name=lin.get("species") or o.get("taxon_name"),
            common_name=lin.get("common"), taxon_rank=o.get("taxon_rank"), klass=lin.get("class"), order=lin.get("order"),
            family=lin.get("family"), genus=lin.get("genus"), gbif_key=nc.get("gbif_key"), gbif_name=nc.get("gbif_name"),
            gbif_status=nc.get("gbif_status"), name_differs_from_gbif=nc.get("differs"), label_status=label_status,
            annotation_confidence=round(ann_conf, 4), agreements=agree, disagreements=dis, contested_label=contested,
            iucn=tx.iucn(o["taxon_id"]), sensitive=tx.is_sensitive(o["taxon_id"]) or bool(o.get("obscured")),
            lat=o.get("lat") if coords_ok else None, lon=o.get("lon") if coords_ok else None, positional_accuracy=acc,
            coordinate_precision=precision, geoprivacy=o.get("geoprivacy"),
            observed_on=t["date"], month=t["month"], year=t["year"], hour_local=t["hour"], timezone=o.get("tz"),
            season=cov["season"], elevation=cov["elevation"], habitat_zone=cov["habitat_zone"],
            **{k: cov[k] for k in env.BIOS.values()},
            temp_c=(w or {}).get("temp"), humidity_pct=(w or {}).get("rh"), precip_mm=(w or {}).get("precip"),
            img_blur=pq.get("blur_laplacian_var"), img_brightness=pq.get("brightness"), img_contrast=pq.get("contrast"),
            img_monochrome=pq.get("monochrome"), img_low_light=pq.get("low_light"), img_width=pq.get("width"),
            img_height=pq.get("height"), audio_snr_db=sq.get("snr_db"), audio_duration_s=sq.get("duration_s"),
            audio_clipping=sq.get("clipping_fraction"), audio_silence=sq.get("silence_fraction"),
            user_id=o.get("user_id"), role=o["role"], query_place=o.get("query_place"),
            dup_group=uf.find(f"o{o['obs_id']}"), fetched_modes=",".join(sorted(set(o["fetched_modes"]))),
            has_image=ps["status"] == "ok", has_audio=ss["status"] == "ok",
            has_env=cov["bio1_mean_temp"] is not None or cov["elevation"] is not None,
            missing_coordinates=not coords_ok, missing_time=t["hour"] is None, missing_date=t["date"] is None,
            missing_weather=w is None, missing_elevation=cov["elevation"] is None,
            processing_history=json.dumps(["merged", "media_checked", "dedup_sha256", "dedup_near", "taxonomy_gbif",
                                           "coords_validated", "time_parsed", "covariates_joined"]),
        ))
    df = pd.DataFrame(rows)
    usable = df["has_image"] | df["has_audio"]
    df["qc_status"] = np.where(~usable, "no_usable_media",
                               np.where(df["label_status"] != "species", "coarser_rank",
                                        np.where(df["contested_label"], "contested_label", "ok")))
    report["rules"].update(
        taxonomy=dict(species_rank=int((df.label_status == "species").sum()), coarser=int((df.label_status != "species").sum()),
                      names_differing_from_gbif_backbone=int(df.drop_duplicates("taxon_id").name_differs_from_gbif.fillna(False).sum()),
                      gbif_synonyms=int((df.drop_duplicates("taxon_id").gbif_status == "SYNONYM").sum())),
        annotations=dict(contested_excluded_from_training=int(df.contested_label.sum()),
                         mean_annotation_confidence=float(df.annotation_confidence.mean())),
        coordinates=dict(Counter(df.coordinate_precision)), time=dict(missing_date=int(df.missing_date.sum()),
                                                                     missing_time_of_day=int(df.missing_time.sum())),
        environment=dict(missing_elevation=int(df.missing_elevation.sum()), missing_weather=int(df.missing_weather.sum()),
                         missing_climate=int(df.bio1_mean_temp.isna().sum())),
        modality=dict(image_only=int((df.has_image & ~df.has_audio).sum()), audio_only=int((~df.has_image & df.has_audio).sum()),
                      both=int((df.has_image & df.has_audio).sum()), none=int((~usable).sum())),
        qc_status=dict(Counter(df.qc_status)))
    report["missing_value_rates"] = {c: round(float(df[c].isna().mean()), 4) for c in
                                     ["lat", "observed_on", "hour_local", "elevation", "bio1_mean_temp", "temp_c",
                                      "humidity_pct", "precip_mm", "img_blur", "audio_snr_db"]}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "observations.parquet", index=False)
    report["after"] = dict(rows=len(df), usable=int((df.qc_status == "ok").sum()), species=int(df[df.qc_status == "ok"].taxon_id.nunique()))
    report["seconds"] = round(time.time() - t0, 1)
    (PROCESSED / "preprocessing_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf8")
    log(f"preprocess: {len(df)} observations, {report['after']}")
    return report


def _hash_ids(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def create_splits(profile, args):
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold

    frozen = MANIFESTS / "splits.json"
    if frozen.exists() and not args.force:
        log("splits are frozen (data/manifests/splits.json); pass --force to rebuild")
        return json.loads(frozen.read_text(encoding="utf8"))
    df = pd.read_parquet(PROCESSED / "observations.parquet")
    ok = df[df.qc_status == "ok"].copy()
    # Group = observer joined with near-duplicate clusters (person, device, site and possibly the same animal).
    uf = UnionFind()
    for r in ok.itertuples():
        uf.union(f"u{r.user_id}", f"d{r.dup_group}")
    ok["group"] = [uf.find(f"u{u}") for u in ok.user_id]
    known = ok[ok.role == "known"].copy()
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=20261219)
    fold = np.zeros(len(known), int)
    for k, (_, te) in enumerate(sgkf.split(known, known.taxon_id, known.group)):
        fold[te] = k
    known["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    train_groups = set(known[known.split == "train"].group)
    xr = ok[ok.role == "known_xregion"].copy()
    xr_before = len(xr)
    xr = xr[~xr.group.isin(train_groups)]
    xr["split"] = "xregion_test"
    unk = ok[ok.role.isin(["unknown_val", "unknown_test"])].copy()
    unk["split"] = unk.role
    allsplit = pd.concat([known, xr, unk])

    # ---- audits -----------------------------------------------------------------------------------------------
    g = allsplit[allsplit.split.isin(["train", "val", "test"])].groupby("group").split.nunique()
    leak_groups = int((g > 1).sum())
    dupg = allsplit.groupby("dup_group").split.nunique()
    leak_dups = int((dupg > 1).sum())
    cov = known.groupby(["taxon_id", "split"]).size().unstack(fill_value=0)
    species_missing_test = [int(t) for t in cov.index if cov.loc[t].get("test", 0) == 0]
    known_species = set(known.taxon_id)
    unknown_overlap = sorted(set(unk.taxon_id) & known_species)
    val_test_overlap = sorted(set(unk[unk.split == "unknown_val"].taxon_id) & set(unk[unk.split == "unknown_test"].taxon_id))

    # ---- ESC-50: dataset folds keep clips from one source recording together ------------------------------------
    esc = json.loads((RAW / "esc50" / "selection.json").read_text(encoding="utf8")) if (RAW / "esc50" / "selection.json").exists() else []
    esc_rows = [dict(id=r["filename"], category=r["category"], group=r["group"], fold=int(r["fold"]),
                     split="train" if int(r["fold"]) <= 3 else "val" if int(r["fold"]) == 4 else "test") for r in esc]

    SPLITS.mkdir(parents=True, exist_ok=True)
    cols = ["observation_id", "obs_id", "taxon_id", "split", "group", "has_image", "has_audio"]
    allsplit[cols].to_csv(SPLITS / "observations.csv", index=False)
    pd.DataFrame(esc_rows).to_csv(SPLITS / "esc50.csv", index=False)
    manifest = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), frozen=True, method=
        "StratifiedGroupKFold(7) over observer+near-duplicate groups: fold0=test, fold1=val, folds2-6=train; "
        "unknown species are whole held-out species; cross-region test excludes training observers",
        counts={s: int(n) for s, n in Counter(allsplit.split).items()},
        image_counts={s: int(n) for s, n in Counter(allsplit[allsplit.has_image].split).items()},
        audio_counts={s: int(n) for s, n in Counter(allsplit[allsplit.has_audio].split).items()},
        esc50_counts=dict(Counter(r["split"] for r in esc_rows)),
        known_species=len(known_species), unknown_val_species=int(unk[unk.split == "unknown_val"].taxon_id.nunique()),
        unknown_test_species=int(unk[unk.split == "unknown_test"].taxon_id.nunique()),
        audits=dict(groups_in_more_than_one_split=leak_groups, near_duplicate_clusters_across_splits=leak_dups,
                    unknown_species_also_known=unknown_overlap, unknown_val_test_species_overlap=val_test_overlap,
                    known_species_without_test_examples=species_missing_test,
                    xregion_removed_for_training_observers=int(xr_before - len(xr))),
        hashes={s: _hash_ids(allsplit[allsplit.split == s].observation_id) for s in sorted(set(allsplit.split))},
        esc50_hash=_hash_ids([r["id"] for r in esc_rows]))
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    frozen.write_text(json.dumps(manifest, indent=1), encoding="utf8")
    log(f"splits: {manifest['counts']} audits={manifest['audits']}")
    fit_imputers(df.merge(allsplit[["observation_id", "split"]], on="observation_id", how="left"))
    return manifest


IMPUTE_COLS = ["elevation", "bio1_mean_temp", "bio12_annual_precip", "bio4_temp_seasonality", "temp_c", "humidity_pct",
               "precip_mm"]


def fit_imputers(df):
    """Fit median, KNN and iterative imputers on the training split only; compare on validation rows by masking
    20% of observed values; keep the best and the missing-value indicators."""
    import joblib
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

    from ..config import CKPT

    feats = ["lat", "lon", "month_sin", "month_cos"] + IMPUTE_COLS
    df = df.copy()
    df["month_sin"] = np.sin(2 * np.pi * df.month.fillna(0) / 12).where(df.month.notna())
    df["month_cos"] = np.cos(2 * np.pi * df.month.fillna(0) / 12).where(df.month.notna())
    tr = df[df.split == "train"][feats].astype(float)
    va = df[df.split == "val"][feats].astype(float)
    rng = np.random.default_rng(0)
    full = va.dropna()
    res = {}
    if len(full) < 20 or len(tr) < 50:
        log("imputers: not enough complete rows to evaluate")
        return
    mask = rng.random(full[IMPUTE_COLS].shape) < 0.2
    corrupted = full.copy()
    vals = corrupted[IMPUTE_COLS].to_numpy()
    vals[mask] = np.nan
    corrupted[IMPUTE_COLS] = vals
    scale = tr[IMPUTE_COLS].std().to_numpy() + 1e-9
    methods = dict(median=SimpleImputer(strategy="median"), knn=KNNImputer(n_neighbors=5),
                   iterative=IterativeImputer(max_iter=10, random_state=0))
    for name, imp in methods.items():
        mu, sd = tr.mean(), tr.std() + 1e-9
        imp.fit(((tr - mu) / sd).to_numpy())
        out = imp.transform(((corrupted - mu) / sd).to_numpy()) * sd.to_numpy() + mu.to_numpy()
        out = out[:, [feats.index(c) for c in IMPUTE_COLS]]
        err = (out - full[IMPUTE_COLS].to_numpy()) / scale
        res[name] = dict(nrmse=float(np.sqrt(np.mean(err[mask] ** 2))),
                         per_column={c: float(np.sqrt(np.mean(err[:, i][mask[:, i]] ** 2))) if mask[:, i].any() else None
                                     for i, c in enumerate(IMPUTE_COLS)})
    best = min(res, key=lambda k: res[k]["nrmse"])
    mu, sd = tr.mean(), tr.std() + 1e-9
    imp = methods[best].fit(((tr - mu) / sd).to_numpy())
    CKPT.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(imputer=imp, mean=mu, std=sd, features=feats, method=best), CKPT / "imputer.joblib")
    out = dict(train_rows=len(tr), validation_rows=len(full), masked_fraction=0.2, results=res, selected=best,
               note="fit on the training split only; normalised RMSE on masked validation values")
    (PROCESSED / "imputation_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    log(f"imputers: selected {best}; nrmse {({k: round(v['nrmse'], 3) for k, v in res.items()})}")
