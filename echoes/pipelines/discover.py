"""Pattern discovery and system seeding.

discover_patterns: choose the clustering method and parameters on validation unknown species (never on test), then
measure it on the disjoint unknown-test species (ARI, NMI, purity, coverage, silhouette, Davies-Bouldin, stability)
and, for audio, how well environmental noise is kept out of clusters. Then re-cluster the live unfamiliar
observations in the database with the selected configuration.

seed_observations: put genuine held-out records into the database and run each through the full agent pipeline, so
the dashboard shows real inference on data the models never trained on: known-species test observations (including
same-event photo + sound pairs), held-out unknown-test species, cross-region records, ESC-50 test-fold environmental
noise and Caltech Camera Traps frames from test camera locations. The dataset label is stored as a hidden reference
for evaluation display only; no model reads it.

refresh_observations (`refresh-demo`): after a model is replaced, re-analyse the stored records whose results came from
an older model, add held-out test records of newly added species, and remove any seeded record that a model has since
trained on (see reconcile_seeded). Records are never re-picked by their results.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
from sqlalchemy import select

from .. import db
from ..config import CKPT, RAW, REPORTS, SPLITS
from ..ml import clustering as cl
from ..ml import registry
from ..utils.logs import log
from .scores import dump

NOISE_GROUPS = ("geophony", "human", "machine")


# ------------------------------------------------------------------------------------------------ method selection
def _evaluate(X_val, y_val, X_test, y_test, noise_val=None, noise_test=None) -> dict:
    sel = cl.select(X_val, y_val, noise_val)
    m, p = sel["selected"]["method"], sel["selected"]["params"]
    lab = cl.run(m, X_test, p)
    ext = cl.external(y_test, lab)
    inn = cl.internal(X_test, lab)
    stab = cl.stability(X_test, lab, m, p, reps=10)
    test = dict(ext, **inn, mean_stability=float(np.mean(list(stab.values()))) if stab else None,
                n=int(len(y_test)), species=int(len(set(y_test))))
    if noise_test is not None and len(noise_test):
        lab2 = cl.run(m, np.r_[X_test, noise_test], p)
        bio = set(lab2[:len(X_test)][lab2[:len(X_test)] >= 0])
        nl = lab2[len(X_test):]
        test["noise_rejection"] = float(np.mean([(l < 0) or (l not in bio) for l in nl]))
        test["noise_clips"] = int(len(noise_test))
    # per-method comparison on test, each with its own validation-selected parameters
    comp = {}
    for meth, r in sel["per_method_best"].items():
        l = cl.run(meth, X_test, r["params"])
        comp[meth] = dict(params=r["params"], validation_nmi=r["nmi"], **cl.external(y_test, l), **cl.internal(X_test, l))
    return dict(selected=sel["selected"], validation=sel["best"], test=test, methods_on_test=comp,
                selection_rule="max NMI x (0.5 + 0.5 coverage) on unknown-validation species; test species are disjoint")


def discover_patterns(profile, args):
    from .scores import audio_scores, esc_scores, vision_scores

    t0 = time.time()
    rep = {}
    try:
        vs = vision_scores()
        uv, ut = vs["split"] == "unknown_val", vs["split"] == "unknown_test"
        r = _evaluate(vs["emb"][uv], vs["taxon_id"][uv], vs["emb"][ut], vs["taxon_id"][ut])
        # representation comparison: frozen BioCLIP vs champion embedding
        r["representations"] = dict(champion=r["test"]["nmi"])
        if not np.allclose(vs["frozen"][:5], vs["emb"][:5]):
            fr = _evaluate(vs["frozen"][uv], vs["taxon_id"][uv], vs["frozen"][ut], vs["taxon_id"][ut])
            r["representations"]["frozen_bioclip"] = fr["test"]["nmi"]
        rep["image"] = r
        log(f"discovery image: {r['selected']} test NMI {r['test']['nmi']:.3f} ARI {r['test']['ari']:.3f}")
    except Exception as e:
        log(f"discovery image FAILED: {e!r}")
        rep["image"] = dict(error=repr(e))
    try:
        s = audio_scores()
        es = esc_scores()
        uv, ut = s["split"] == "unknown_val", s["split"] == "unknown_test"
        noise = np.isin(es["group"], NOISE_GROUPS)
        r = _evaluate(s["emb"][uv], s["taxon_id"][uv], s["emb"][ut], s["taxon_id"][ut],
                      es["emb"][noise & (es["split"] == "val")], es["emb"][noise & (es["split"] == "test")])
        rep["audio"] = r
        log(f"discovery audio: {r['selected']} test NMI {r['test']['nmi']:.3f} noise rejection {r['test'].get('noise_rejection')}")
    except Exception as e:
        log(f"discovery audio FAILED: {e!r}")
        rep["audio"] = dict(error=repr(e))
    ssl = REPORTS / "training" / "self_supervised.json"
    if ssl.exists():
        rep["self_supervised_reference"] = "see training/self_supervised.json for SSL-representation clustering results"
    rep["seconds"] = round(time.time() - t0)
    (REPORTS / "discovery").mkdir(parents=True, exist_ok=True)
    dump(rep, REPORTS / "discovery" / "selection.json")
    # live re-clustering of unfamiliar observations in the database
    try:
        from ..agents.discovery import DiscoveryAgent

        db.init_db()
        a = DiscoveryAgent()
        live = dict(image=a.recluster("image"), audio=a.recluster("audio"))
        dump(live, REPORTS / "discovery" / "live_clusters.json")
        log(f"discovery live: {live['image'].get('clusters')} image clusters, {live['audio'].get('clusters')} audio clusters")
    except Exception as e:
        log(f"discovery live re-clustering skipped: {e!r}")
    return True


# ---------------------------------------------------------------------------------------------------------- seeding
def _label_space(name: str):
    import torch

    v = registry.champion(name)
    if not v:
        return []
    st = torch.load(CKPT / name / v / "model.pt", map_location="cpu", weights_only=False)
    return st["labels"]["taxa"]


def seed_reference_tables():
    from ..ml.data import selection
    from ..ml.datasets import taxonomy as tx

    sel = selection()
    img, aud = set(_label_space("vision-species")), set(_label_space("audio-species"))
    with db.session() as s:
        for role in ("known", "unknown_val", "unknown_test"):
            for t in sel[role]:
                t = int(t)
                lin = tx.lineage(t)
                nc = tx.name_check(t)
                r = s.get(db.Species, t) or db.Species(taxon_id=t)
                r.scientific_name, r.common_name = lin.get("species") or lin.get("genus"), lin.get("common")
                r.rank, r.klass, r.order, r.family, r.genus = "species", lin.get("class"), lin.get("order"), lin.get("family"), lin.get("genus")
                r.iucn, r.sensitive = tx.iucn(t), tx.is_sensitive(t)
                r.gbif_key, r.gbif_name = nc.get("gbif_key"), nc.get("gbif_name")
                r.in_image_model, r.in_audio_model, r.role = t in img, t in aud, role
                s.merge(r)
        acq = json.loads((RAW / "acquisition_log.json").read_text(encoding="utf8")) if (RAW / "acquisition_log.json").exists() else {}
        for name, url, lic, attr, redis in DATASETS:
            d = s.scalars(select(db.Dataset).where(db.Dataset.name == name)).first() or db.Dataset(name=name)
            d.source_url, d.licence, d.attribution, d.redistributable = url, lic, attr, redis
            step = DATASET_STEP.get(name)
            if step and step in acq:
                d.status = acq[step]["status"]
                d.meta = dict(acquisition=acq[step])
            elif step is None:
                d.status = "model weights" if "model" in name.lower() or "detector" in name.lower() else d.status
            s.add(d)


DATASETS = [
    ("iNaturalist research-grade observations (Western Ghats)", "https://api.inaturalist.org/v2",
     "per record: CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA (no-derivatives media excluded)",
     "observers credited per record (photo/sound attribution strings kept)", "per record licence"),
    ("ESC-50 environmental sound clips", "https://github.com/karoldvl/ESC-50", "CC BY-NC 3.0 (ESC-10 subset CC BY 3.0)",
     "Piczak, K. J. ESC: Dataset for Environmental Sound Classification. ACM MM 2015", "non-commercial"),
    ("WorldClim 2.1 bioclimatic variables and elevation", "https://www.worldclim.org/data/worldclim21.html",
     "free for non-commercial use; cite the source", "Fick, S.E. and Hijmans, R.J. (2017) Int. J. Climatology 37:4302-4315",
     "not redistributed; downloaded by make data-download"),
    ("Caltech Camera Traps (subset)", "https://lila.science/datasets/caltech-camera-traps", "CDLA-Permissive-1.0",
     "Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018", "yes (permissive)"),
    ("iNaturalist occurrence records for species distribution models", "https://api.inaturalist.org/v2",
     "per record CC licences", "iNaturalist observers", "coordinates only; not redistributed"),
    ("GBIF backbone taxonomy matches", "https://api.gbif.org/v1/species/match", "CC BY 4.0", "GBIF Secretariat",
     "yes with attribution"),
    ("eBird records via GBIF (independent ecological test)", "https://api.gbif.org/v1/occurrence/search",
     "CC BY 4.0 (eBird Observation Dataset)", "Cornell Lab of Ornithology via GBIF", "not redistributed"),
    ("Open-Meteo historical weather", "https://open-meteo.com", "CC BY 4.0", "Open-Meteo.com", "values cached locally"),
    ("Perch 2 bioacoustic model (pretrained weights)", "https://www.kaggle.com/models/google/bird-vocalization-classifier",
     "Apache 2.0", "Google Research", "weights not committed"),
    ("BioCLIP 2 vision model (pretrained weights)", "https://huggingface.co/imageomics/bioclip-2", "MIT", "Imageomics Institute",
     "weights not committed"),
    ("torchvision Faster R-CNN MobileNetV3 detector (COCO weights)", "https://pytorch.org/vision/stable/models.html",
     "BSD-3-Clause (code); COCO-trained weights", "PyTorch / torchvision", "weights not committed"),
    ("MegaDetector V6 MDV6-apa-rtdetr-c animal detector (pretrained weights, exported to ONNX)",
     "https://zenodo.org/records/15398270", "Apache-2.0 (PytorchWildlife model zoo; Zenodo record lists CC BY 4.0); "
     "RT-DETRv2 code Apache-2.0", "Microsoft AI for Good Lab (Pytorch-Wildlife); RT-DETRv2 by W. Lv et al.",
     "weights not committed"),
]
DATASET_STEP = {DATASETS[0][0]: "inat", DATASETS[1][0]: "esc50", DATASETS[2][0]: "worldclim", DATASETS[3][0]: "camera_traps",
                DATASETS[4][0]: "occurrences", DATASETS[5][0]: "gbif_taxonomy", DATASETS[6][0]: "gbif_ebird",
                DATASETS[7][0]: "weather"}


def _pick(profile):
    from ..ml.data import observations

    ex = (profile.extra or {}).get("seed", {})
    known_per, unk_per = ex.get("known_per_species", 3), ex.get("unknown_per_species", 6)
    n_xr, n_esc, n_cct = ex.get("xregion", 30), ex.get("esc50", 40), ex.get("camera_traps", 40)
    rng = np.random.default_rng(7)
    df = observations()
    df = df[(df.qc_status == "ok") & (df.has_image | df.has_audio)]
    picks = []
    for split, per, role in (("test", known_per, "known_test"), ("unknown_test", unk_per, "unknown_test")):
        d = df[df.split == split]
        paired = d[d.has_image & d.has_audio]
        chosen = set(paired.observation_id)
        for _, g in d[~d.observation_id.isin(chosen)].groupby("taxon_id"):
            for m in ("has_image", "has_audio"):
                gg = g[g[m] & ~g.observation_id.isin(chosen)]
                k = min(len(gg), max(1, per // 2) if m == "has_audio" else per)
                chosen |= set(gg.sample(k, random_state=int(rng.integers(1e9))).observation_id) if k else set()
        picks += [(r, role) for r in d[d.observation_id.isin(chosen)].itertuples()]
    xr = df[df.split == "xregion_test"]
    picks += [(r, "xregion_test") for r in xr.sample(min(n_xr, len(xr)), random_state=3).itertuples()]
    esc = []
    escf = SPLITS / "esc50.csv"
    if escf.exists():
        import pandas as pd

        e = pd.read_csv(escf)
        e = e[(e.split == "test") & e.group.isin(NOISE_GROUPS)]
        esc = list(e.groupby("group", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, n_esc // 3)), random_state=5)).itertuples())
    cct = []
    cf = RAW / "cct" / "selection.json"
    if cf.exists():
        from .camtrap import location_split

        sel = json.loads(cf.read_text(encoding="utf8"))
        part = location_split([r["location"] for r in sel])
        test = [r for r in sel if part[r["location"]] == "test"]
        rng.shuffle(test)
        empty = [r for r in test if all(a["category"] == "empty" for a in r["annotations"])]
        animal = [r for r in test if r not in empty]
        cct = empty[: n_cct // 2] + animal[: n_cct - n_cct // 2]
    return picks, esc, cct


def _dt(observed_on, hour):
    if not isinstance(observed_on, str):
        return None
    try:
        d = datetime.fromisoformat(observed_on)
        if hour == hour and hour is not None:
            d = d.replace(hour=int(hour), minute=int((hour % 1) * 60))
        return d
    except ValueError:
        return None


ROLE_ORIGIN = {"known_test": "held-out test split", "unknown_test": "held-out unknown-test species",
               "xregion_test": "held-out cross-region"}
SPLIT_ROLE = {"test": "known_test", "unknown_test": "unknown_test", "xregion_test": "xregion_test"}


def _register_inat(s, r, role) -> str:
    """One held-out iNaturalist record as a queued observation (shared by seeding and refresh)."""
    oid = r.observation_id.replace(":", "-")
    nan = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    hour = nan(r.hour_local)
    lat, lon = nan(r.lat), nan(r.lon)
    sens = bool(r.sensitive)
    o = db.Observation(id=oid, source="iNaturalist", origin=ROLE_ORIGIN[role], source_url=r.source_url, licence=r.licence,
                       attribution=r.photo_attribution if r.has_image else r.sound_attribution,
                       reference_taxon_id=int(r.taxon_id), reference_role=role, lat=lat, lon=lon,
                       coordinate_precision=r.coordinate_precision, sensitive=sens,
                       observed_at=_dt(r.observed_on, hour), month=nan(r.month) and int(r.month), hour=hour,
                       temp_c=nan(r.temp_c), humidity_pct=nan(r.humidity_pct), precip_mm=nan(r.precip_mm),
                       has_audio=bool(r.has_audio), has_image=bool(r.has_image), status="queued",
                       summary=dict(observer=f"inat-user-{r.user_id}", dataset_observation_id=r.observation_id))
    o.lat_public, o.lon_public = db.public_coords(lat, lon, sens)
    s.add(o)
    s.flush()
    if r.has_image:
        s.add(db.MediaFile(observation_id=oid, kind="image", path=str(r.photo_path), original_name=f"photo-{r.photo_id}",
                           mime="image/jpeg"))
    if r.has_audio:
        s.add(db.MediaFile(observation_id=oid, kind="audio", path=str(r.sound_path), original_name=f"sound-{r.sound_id}"))
    return oid


def _analyse_all(todo: list, label: str) -> tuple[int, int, float]:
    """Run each observation through the full agent pipeline, logging progress; failures are counted, never hidden."""
    from ..agents.orchestrator import analyze_observation

    t0, ok, bad = time.time(), 0, 0
    for k, oid in enumerate(todo):
        try:
            analyze_observation(oid)
            ok += 1
        except Exception as e:
            bad += 1
            log(f"{label} analysis failed for {oid}: {e!r}")
        if k % 10 == 0:
            el = time.time() - t0
            log(f"{label} analysed {k + 1}/{len(todo)} ({el / (k + 1):.1f} s each, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left)")
    log(f"{label}: {ok} analysed, {bad} failed in {time.time() - t0:.0f} s")
    return ok, bad, time.time() - t0


def seed_observations(profile, args):
    db.init_db()
    seed_reference_tables()
    picks, esc, cct = _pick(profile)
    created = 0
    with db.session() as s:
        have = set(s.scalars(select(db.Observation.id)).all())
        for r, role in picks:
            if r.observation_id.replace(":", "-") in have:
                continue
            _register_inat(s, r, role)
            created += 1
        for e in esc:
            oid = f"esc50-{e.id.replace('.wav', '')}"
            if oid in have:
                continue
            s.add(db.Observation(id=oid, source="ESC-50", origin="held-out ESC-50 fold 5", has_audio=True, status="queued",
                                 licence="CC BY-NC 3.0", attribution="ESC-50 (Piczak 2015), Freesound contributors",
                                 source_url="https://github.com/karoldvl/ESC-50", reference_role=f"noise:{e.group}:{e.category}",
                                 summary=dict(observer=f"esc50-{e.group}", dataset_observation_id=e.id)))
            s.flush()
            s.add(db.MediaFile(observation_id=oid, kind="audio", path=str(RAW / "esc50" / "audio" / e.id), original_name=e.id))
            created += 1
        for c in cct:
            oid = f"cct-{c['id'][:18]}"
            if oid in have:
                continue
            cats = sorted({a["category"] for a in c["annotations"]})
            t = _dt(c["date"][:10], float(c["date"][11:13]) if len(c["date"]) >= 13 else None)
            s.add(db.Observation(id=oid, source="Caltech Camera Traps", origin="held-out camera-trap test locations",
                                 has_image=True, status="queued", licence="CDLA-Permissive-1.0",
                                 attribution="Caltech Camera Traps (Beery et al. 2018)",
                                 source_url="https://lila.science/datasets/caltech-camera-traps",
                                 reference_role="camera_trap:" + ",".join(cats), observed_at=t,
                                 summary=dict(observer=f"cct-location-{c['location']}", dataset_observation_id=c["id"],
                                              note="south-western USA camera traps: outside the Western Ghats species list; "
                                                   "used for empty-frame and detection behaviour")))
            s.flush()
            s.add(db.MediaFile(observation_id=oid, kind="image", path=c["file"], original_name=c["id"] + ".jpg", mime="image/jpeg"))
            created += 1
    log(f"seed: {created} new held-out observations registered ({len(picks)} iNaturalist, {len(esc)} ESC-50, {len(cct)} camera-trap)")
    with db.session() as s:
        todo = [o.id for o in s.scalars(select(db.Observation).where(db.Observation.status.in_(["queued", "failed"]),
                                                                    db.Observation.origin != "upload")).all()]
    ok, bad, _ = _analyse_all(todo, "seed")
    _recluster("seed")
    return bad == 0 or ok > 0


def _recluster(label: str) -> dict:
    try:
        from ..agents.discovery import DiscoveryAgent

        a = DiscoveryAgent()
        res = dict(image=a.recluster("image").get("clusters"), audio=a.recluster("audio").get("clusters"))
        log(f"{label} clusters: image {res['image']}, audio {res['audio']}")
        return res
    except Exception as e:
        log(f"{label} re-clustering failed: {e!r}")
        return dict(error=repr(e))


def _current_versions() -> dict:
    return {n: registry.champion(n) for n in ("vision-species", "novelty", "fusion", "ecology", "audio-species")}


def _stale_observations(s, cur: dict) -> dict:
    """Finished observations whose stored result did not come from the current champion models: photo result from an
    older vision-species model, unknown-species check from an older novelty policy, or a photo + sound record without a
    fused result although a fusion model is active. Returns {observation_id: reason}."""
    rows = s.execute(select(db.AgentTrace.observation_id, db.AgentTrace.agent, db.AgentTrace.model_version,
                            db.AgentTrace.started)).all()
    last = {}
    for oid, agent, ver, started in rows:
        k = (oid, agent)
        if k not in last or (started and last[k][1] and started > last[k][1]):
            last[k] = (ver, started)
    stale = {}
    for (oid, agent), (ver, _) in last.items():
        if agent == "visual_intelligence" and cur["vision-species"] and str(ver) != cur["vision-species"]:
            stale.setdefault(oid, f"photo model {ver}")
        if agent == "novelty_detection" and cur["novelty"] and str(ver) != cur["novelty"]:
            stale.setdefault(oid, f"novelty policy {ver}")
    # records of species added to the models after they were analysed: their habitat check was "no model" then
    from ..config import CONFIGS

    cfg = CONFIGS / "extension_species.json"
    added = {int(x["taxon_id"]) for x in json.loads(cfg.read_text(encoding="utf8")).get("species", [])} if cfg.exists() else set()
    if added and cur["ecology"]:
        eco_old = {oid for (oid, agent), (ver, _) in last.items() if agent == "ecological_intelligence" and str(ver) != cur["ecology"]}
        for o in s.scalars(select(db.Observation).where(db.Observation.id.in_(eco_old))).all():
            if o.decision_taxon_id in added or o.reference_taxon_id in added:
                stale.setdefault(o.id, f"habitat model {cur['ecology']} now covers this species")
    if cur["fusion"]:
        fused = set(s.scalars(select(db.Prediction.observation_id).where(db.Prediction.modality == "fused")).all())
        for o in s.scalars(select(db.Observation).where(db.Observation.has_image, db.Observation.has_audio)).all():
            if o.id not in fused:
                stale.setdefault(o.id, "photo + sound without a fused result")
    # only the held-out records seeded for the dashboard; uploads and live visits keep the results their owner saw
    # (their History folders hold those results; they can be re-run from History with Retry)
    done = set(s.scalars(select(db.Observation.id).where(db.Observation.status == "done",
                                                         db.Observation.origin.like("held-out%"))).all())
    return {k: v for k, v in stale.items() if k in done}


def _stale_any(s, cur: dict) -> set:
    """Uploads and live visits whose latest photo result came from an older photo model (reported only)."""
    rows = s.execute(select(db.AgentTrace.observation_id, db.AgentTrace.model_version, db.AgentTrace.started)
                     .where(db.AgentTrace.agent == "visual_intelligence")).all()
    last = {}
    for oid, ver, started in rows:
        if oid not in last or (started and last[oid][1] and started > last[oid][1]):
            last[oid] = (ver, started)
    own = set(s.scalars(select(db.Observation.id).where(db.Observation.origin.notlike("held-out%"))).all())
    return {oid for oid, (ver, _) in last.items() if oid in own and str(ver) != cur["vision-species"]}


def reconcile_seeded(s) -> dict:
    """Seeded iNaturalist records must still be held out under the CURRENT splits. extend-splits moves the rows of an
    added species that were held out as an "unknown" species into that species' train / val / test folds, so a record
    seeded as an unknown-test example can now be a training photo. Such a record (now in train or val) is removed from
    the demo database, because a model trained or was tuned on it; a record whose held-out split changed keeps its
    results but gets the new role, and is re-analysed by the refresh."""
    from ..ml.data import observations

    df = observations()
    split = dict(zip(df.observation_id.astype(str), df.split.astype(str)))
    removed, relabelled = [], []
    for o in s.scalars(select(db.Observation).where(db.Observation.source == "iNaturalist",
                                                    db.Observation.reference_role.in_(list(ROLE_ORIGIN)))).all():
        ds = (o.summary or {}).get("dataset_observation_id")
        now = split.get(str(ds))
        if now is None:
            continue
        if now in ("train", "val"):
            removed.append(dict(id=o.id, dataset_observation_id=ds, was=o.reference_role, now=now, taxon_id=o.reference_taxon_id))
        elif SPLIT_ROLE.get(now) and SPLIT_ROLE[now] != o.reference_role:
            relabelled.append(dict(id=o.id, dataset_observation_id=ds, was=o.reference_role, now=SPLIT_ROLE[now],
                                   taxon_id=o.reference_taxon_id))
            o.reference_role, o.origin = SPLIT_ROLE[now], ROLE_ORIGIN[SPLIT_ROLE[now]]
            o.summary = dict(o.summary or {}, split_change=f"{relabelled[-1]['was']} -> {SPLIT_ROLE[now]} (species extension)")
            o.status = "queued"
    if removed:
        ids = [r["id"] for r in removed]
        from sqlalchemy import delete

        s.execute(delete(db.AgentTrace).where(db.AgentTrace.observation_id.in_(ids)))
        s.execute(delete(db.Observation).where(db.Observation.id.in_(ids)))  # media, predictions, members: ON DELETE CASCADE
        import shutil

        from ..agents.orchestrator import ARTEFACTS

        for i in ids:
            shutil.rmtree(ARTEFACTS / i, ignore_errors=True)
    for r in removed:
        log(f"refresh: removed {r['id']} (was {r['was']}, its photo is now in the {r['now']} split of the extended model)")
    for r in relabelled:
        log(f"refresh: {r['id']} is now {r['now']} (was {r['was']})")
    return dict(removed=removed, relabelled=relabelled)


def refresh_observations(profile, args):
    """Bring the dashboard's stored results up to the CURRENT champion models without changing how records are chosen.

    1. reconcile_seeded: drop seeded records that a model has since trained on; relabel records whose split changed.
    2. Register held-out test records of species added to the vision model after seeding (extension config), chosen by
       the same fixed-seed random rule as seeding (_pick), so none is picked by its result.
    3. Re-analyse every stale observation (see _stale_observations) through the same agent pipeline as uploads.
    4. Re-cluster. A report is written to reports/discovery/refresh.json.
    """
    db.init_db()
    seed_reference_tables()
    cur = _current_versions()
    t0 = time.time()
    with db.session() as s:
        rec = reconcile_seeded(s)
    added_taxa = set()
    from ..config import CONFIGS

    cfg = CONFIGS / "extension_species.json"
    if cfg.exists():
        added_taxa = {int(x["taxon_id"]) for x in json.loads(cfg.read_text(encoding="utf8")).get("species", [])}
    new = []
    if added_taxa:
        picks, _, _ = _pick(profile)
        with db.session() as s:
            have = set(s.scalars(select(db.Observation.id)).all())
            for r, role in picks:
                if role == "known_test" and int(r.taxon_id) in added_taxa and r.observation_id.replace(":", "-") not in have:
                    new.append(_register_inat(s, r, role))
    log(f"refresh: {len(new)} held-out test records registered for {len(added_taxa)} added species")
    with db.session() as s:
        stale = _stale_observations(s, cur)
        for oid in stale:
            s.get(db.Observation, oid).status = "queued"
        todo = [o.id for o in s.scalars(select(db.Observation).where(db.Observation.status.in_(["queued", "failed"]),
                                                                     db.Observation.origin.like("held-out%"))).all()]
        kept_old = sum(1 for k in _stale_any(s, cur) if k not in stale)
    reasons = {}
    for v in stale.values():
        key = v.split(" v2")[0] if " v2" in v else v
        reasons[key] = reasons.get(key, 0) + 1
    log(f"refresh: {len(stale)} stale observations ({reasons}); {len(todo)} to analyse with {cur}; "
        f"{kept_old} uploads/visits with an older photo result left unchanged")
    ok, bad, secs = _analyse_all(todo, "refresh")
    clusters = _recluster("refresh")
    rep = dict(versions=cur, removed=rec["removed"], relabelled=rec["relabelled"], added_species_records=new,
               stale=len(stale), stale_reasons=reasons, analysed=ok, failed=bad, analysis_seconds=round(secs),
               uploads_and_visits_left_with_older_photo_model=kept_old,
               clusters=clusters, seconds=round(time.time() - t0), finished=datetime.now().isoformat(timespec="seconds"))
    (REPORTS / "discovery").mkdir(parents=True, exist_ok=True)
    dump(rep, REPORTS / "discovery" / "refresh.json")
    return bad == 0 or ok > 0
