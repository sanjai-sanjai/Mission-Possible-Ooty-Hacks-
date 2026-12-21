"""Raw data validation and inventory (Agent 1 / Agent 2 boundary).

For every acquired source: files present, non-empty, checksum matches the download record, media decodable;
licence mix, class distribution, geographic and temporal coverage, and missing fields. Writes
data/manifests/raw_inventory.json (small, committed) so the inventory is reproducible and reviewable.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ...config import MANIFESTS, RAW
from ...utils.http import sha256_file
from ...utils.logs import log


def _check_image(p: Path) -> str | None:
    from PIL import Image

    try:
        with Image.open(p) as im:
            im.verify()
        return None
    except Exception as e:
        return f"image decode failed: {e}"[:160]


def _check_audio(p: Path) -> str | None:
    import av

    try:
        with av.open(str(p)) as c:
            st = [s for s in c.streams if s.type == "audio"]
            if not st:
                return "no audio stream"
            for i, _ in enumerate(c.decode(st[0])):
                if i >= 3:
                    break
        return None
    except Exception as e:
        return f"audio decode failed: {e}"[:160]


def _media_check(path: Path, kind: str, verify_hash: bool) -> dict:
    meta = Path(str(path) + ".meta.json")
    if Path(str(path) + ".skip").exists():
        return dict(status="skipped_too_large")
    if not path.exists() or not meta.exists():
        return dict(status="missing")
    m = json.loads(meta.read_text(encoding="utf8"))
    size = path.stat().st_size
    if size == 0:
        return dict(status="empty")
    if size != m.get("bytes"):
        return dict(status="size_mismatch")
    if verify_hash and sha256_file(path) != m.get("sha256"):
        return dict(status="checksum_mismatch")
    err = _check_image(path) if kind == "photo" else _check_audio(path)
    if err:
        return dict(status="corrupt", error=err)
    return dict(status="ok", bytes=size, truncated=bool(m.get("truncated")))


def validate_all(profile, verify_hash: bool = True) -> dict:
    from .inat import media_path

    t0 = time.time()
    inv = dict(created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), profile=profile.name, sources={})

    # ---- iNaturalist observations and media -----------------------------------------------------------------------
    rows = [json.loads(l) for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8")]
    tasks = {}
    for o in rows:
        for kind in ("photo", "sound"):
            if o.get(kind) and o[kind].get("url"):
                _, p = media_path(kind, o)
                tasks[p] = kind
    with ThreadPoolExecutor(8) as ex:
        res = dict(zip(tasks, ex.map(lambda kv: _media_check(kv[0], kv[1], verify_hash), tasks.items())))
    status = Counter(f"{tasks[p]}:{r['status']}" for p, r in res.items())
    corrupt = [dict(path=str(p), error=r.get("error")) for p, r in res.items() if r["status"] == "corrupt"][:50]
    sizes = Counter()
    for p, r in res.items():
        sizes[tasks[p]] += r.get("bytes", 0)
    uniq = {o["obs_id"]: o for o in rows}
    lic_p = Counter((o.get("photo") or {}).get("license") for o in uniq.values() if o.get("photo"))
    lic_s = Counter((o.get("sound") or {}).get("license") for o in uniq.values() if o.get("sound"))
    roles = Counter(o["role"] for o in rows)
    lats = [o["lat"] for o in uniq.values() if o.get("lat") is not None]
    lons = [o["lon"] for o in uniq.values() if o.get("lon") is not None]
    dates = sorted(o["observed_on"] for o in uniq.values() if o.get("observed_on"))
    species = Counter(o["taxon_id"] for o in uniq.values())
    missing = {f: sum(1 for o in uniq.values() if o.get(f) in (None, "")) for f in
               ("lat", "observed_on", "time_observed_at", "positional_accuracy", "tz", "photo", "sound")}
    inv["sources"]["iNaturalist"] = dict(
        url="https://api.inaturalist.org/v1 (API) + iNaturalist Open Data (photos)",
        terms="per-media Creative Commons licence; CC0, CC-BY, CC-BY-NC, CC-BY-SA, CC-BY-NC-SA kept; ND excluded",
        redistributable="media redistributable only under each item's own licence, with attribution",
        records=len(rows), unique_observations=len(uniq), roles=dict(roles), species=len(species),
        species_count_min_median_max=[min(species.values()), sorted(species.values())[len(species) // 2], max(species.values())],
        media_status=dict(status), media_bytes=dict(sizes), corrupt_examples=corrupt,
        photo_licences=dict(lic_p), sound_licences=dict(lic_s),
        bbox=dict(lat=[min(lats), max(lats)], lon=[min(lons), max(lons)]) if lats else None,
        date_range=[dates[0], dates[-1]] if dates else None, missing_fields=missing,
        annotation_quality="research grade (community agreement); per-observation agreement counts kept")
    log(f"validate iNat: {dict(status)}")

    # ---- ESC-50 ---------------------------------------------------------------------------------------------------
    sel = RAW / "esc50" / "selection.json"
    if sel.exists():
        esc = json.loads(sel.read_text(encoding="utf8"))
        st = Counter()
        bad = []
        for r in esc:
            p = RAW / "esc50" / "audio" / r["filename"]
            e = None if p.exists() and p.stat().st_size > 0 else "missing"
            e = e or _check_audio(p)
            st["ok" if e is None else "bad"] += 1
            if e:
                bad.append(dict(file=r["filename"], error=e))
        inv["sources"]["ESC-50"] = dict(
            url="https://github.com/karolpiczak/ESC-50", licence="CC BY-NC 3.0 (clips from freesound.org)",
            redistributable="non-commercial, with attribution", clips=len(esc), status=dict(st), problems=bad[:20],
            classes=dict(Counter(r["category"] for r in esc)), groups=dict(Counter(r["group"] for r in esc)),
            folds=dict(Counter(str(r["fold"]) for r in esc)))

    # ---- camera traps -------------------------------------------------------------------------------------------------
    sel = RAW / "cct" / "selection.json"
    if sel.exists():
        cct = json.loads(sel.read_text(encoding="utf8"))
        st = Counter()
        for r in cct:
            st["ok" if _check_image(Path(r["file"])) is None else "corrupt"] += 1
        cats = Counter(a["category"] for r in cct for a in r["annotations"])
        inv["sources"]["Caltech Camera Traps (LILA BC)"] = dict(
            url="https://lila.science/datasets/caltech-camera-traps", licence="CDLA-Permissive-1.0",
            citation="Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018", images=len(cct),
            status=dict(st), categories=dict(cats), locations=len({r["location"] for r in cct}),
            boxes=sum(1 for r in cct for a in r["annotations"] if a.get("bbox")),
            region="south-western USA (used for detector evaluation and camera-trap robustness only)")

    # ---- occurrences, taxonomy, environment ----------------------------------------------------------------------
    occ = RAW / "occurrences" / "inat_occurrences.jsonl"
    if occ.exists():
        kinds, taxa = Counter(), set()
        n = 0
        for l in open(occ, encoding="utf8"):
            r = json.loads(l)
            kinds[r["kind"]] += 1
            taxa.add(r.get("taxon_id"))
            n += 1
        inv["sources"]["iNaturalist occurrences (ecology)"] = dict(
            rows=n, kinds=dict(kinds), taxa=len(taxa), region="peninsular India box lat 8-21.5, lon 72.5-80.5",
            note="presence-only research-grade records plus a target-group background sample")
    eb = RAW / "gbif" / "ebird_sample.jsonl"
    if eb.exists():
        recs = [json.loads(l) for l in open(eb, encoding="utf8")]
        inv["sources"]["GBIF eBird sample (independent ecology test)"] = dict(
            url="https://www.gbif.org/dataset/4fa7b334-ce0d-4e88-aaae-2e0c138d049e", records=len(recs),
            licences=dict(Counter(r.get("license") for r in recs)), species=len({r.get("inat_taxon") for r in recs}))
    tm = RAW / "gbif" / "taxonomy_match.json"
    if tm.exists():
        t = json.loads(tm.read_text(encoding="utf8"))
        inv["sources"]["GBIF backbone taxonomy"] = dict(
            url="https://api.gbif.org/v1/species/match", names=len(t),
            status=dict(Counter(v.get("status") for v in t.values())),
            match_types=dict(Counter(v.get("match_type") for v in t.values())))
    wc = sorted(p.name for p in (RAW / "worldclim").glob("*.tif"))
    inv["sources"]["WorldClim 2.1"] = dict(url="https://www.worldclim.org/data/worldclim21.html", rasters=wc,
                                          licence="free for research use, citation required (Fick & Hijmans 2017)")
    wx = RAW / "environment" / "weather.json"
    if wx.exists():
        w = json.loads(wx.read_text(encoding="utf8"))
        inv["sources"]["Open-Meteo historical weather"] = dict(
            url="https://open-meteo.com/en/docs/historical-weather-api", values=len(w), licence="CC BY 4.0",
            missing=dict(temp=sum(1 for v in w.values() if v.get("temp") is None)))
    acq = RAW / "acquisition_log.json"
    inv["acquisition_log"] = json.loads(acq.read_text(encoding="utf8")) if acq.exists() else {}
    inv["seconds"] = round(time.time() - t0, 1)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "raw_inventory.json").write_text(json.dumps(inv, indent=1, default=str), encoding="utf8")
    log(f"validate: inventory written ({inv['seconds']} s)")
    return inv
