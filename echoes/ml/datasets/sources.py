"""Other real data sources: ESC-50 environmental sound, WorldClim climate, Open-Meteo elevation and weather,
iNaturalist occurrence points for ecology, GBIF taxonomy matching and an independent GBIF (eBird) sample.

Every function is resumable (cached responses, complete-file markers) and writes a provenance record.
"""
from __future__ import annotations

import csv
import io
import json
import random
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ...config import ECO_BBOX, RAW, Profile
from ...utils.http import RateLimiter, download, get_json, sha256_file
from ...utils.logs import log

# ---------------------------------------------------------------- ESC-50 ---------------------------------------------
ESC_BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
ESC_ROOT = RAW / "esc50"
# Our acoustic categories. Animal and insect sounds are biological, never "noise".
ESC_GROUPS = {
    "wildlife": ["frog", "insects", "crickets", "chirping_birds", "crow"],
    "domestic_animal": ["dog", "rooster", "pig", "cow", "cat", "hen", "sheep"],
    "geophony": ["rain", "sea_waves", "wind", "thunderstorm", "water_drops", "pouring_water", "crackling_fire"],
    "human": ["footsteps", "coughing", "sneezing", "laughing", "breathing", "clapping"],
    "machine": ["helicopter", "chainsaw", "siren", "car_horn", "engine", "train", "airplane", "hand_saw", "fireworks"],
}
ESC_PER_FOLD = {"wildlife": 5, "geophony": 5, "machine": 5, "domestic_animal": 3, "human": 3}


def esc50(profile: Profile) -> dict:
    ESC_ROOT.mkdir(parents=True, exist_ok=True)
    meta = ESC_ROOT / "esc50.csv"
    download(f"{ESC_BASE}/meta/esc50.csv", meta)
    lic = ESC_ROOT / "LICENSE.txt"
    download(f"{ESC_BASE}/LICENSE", lic)
    rows = list(csv.DictReader(open(meta, encoding="utf8")))
    group_of = {c: g for g, cs in ESC_GROUPS.items() for c in cs}
    scale = 1.0 if profile.final_metrics_allowed else 0.2
    chosen = []
    by = defaultdict(list)
    for r in rows:
        if r["category"] in group_of:
            by[(r["category"], r["fold"])].append(r)
    for (cat, fold), rs in sorted(by.items()):
        n = max(1, int(ESC_PER_FOLD[group_of[cat]] * scale))
        rs = sorted(rs, key=lambda r: r["filename"])
        seen_src, pick = set(), []
        for r in rs:  # distinct source recordings first
            if r["src_file"] not in seen_src:
                pick.append(r)
                seen_src.add(r["src_file"])
            if len(pick) >= n:
                break
        for r in rs:
            if len(pick) >= n:
                break
            if r not in pick:
                pick.append(r)
        chosen += pick
    lim = RateLimiter(10)
    ok, failed = 0, []

    def get(r):
        return download(f"{ESC_BASE}/audio/{r['filename']}", ESC_ROOT / "audio" / r["filename"], limiter=lim)

    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(get, r): r for r in chosen}
        for i, f in enumerate(as_completed(futs)):
            try:
                f.result()
                ok += 1
            except Exception as e:
                failed.append(dict(file=futs[f]["filename"], error=str(e)[:200]))
            if i % 100 == 0:
                log(f"ESC-50 {i + 1}/{len(chosen)}")
    sel = [dict(r, group=group_of[r["category"]]) for r in chosen]
    (ESC_ROOT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf8")
    log(f"ESC-50: {ok} clips, {len(failed)} failed")
    return dict(clips=ok, failed=failed[:20], classes=len({r['category'] for r in chosen}))


# ---------------------------------------------------------------- WorldClim -----------------------------------------
WC_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_bio.zip"
WC_ROOT = RAW / "worldclim"


def worldclim(profile: Profile) -> dict:
    z = WC_ROOT / "wc2.1_10m_bio.zip"
    m = download(WC_URL, z, timeout=300)
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.endswith(".tif")]
        for n in names:
            out = WC_ROOT / Path(n).name
            if not out.exists():
                out.write_bytes(zf.read(n))
    log(f"WorldClim: {len(names)} rasters")
    return dict(rasters=len(names), sha256=m["sha256"], bytes=m["bytes"])


WC_ELEV_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_2.5m_elev.zip"


def worldclim_elevation(profile: Profile) -> dict:
    """WorldClim 2.1 elevation (SRTM-derived, 2.5 arc-minute, about 4.6 km). One file instead of thousands of API
    calls; used for every bulk point so training and inference read the same elevation source."""
    z = WC_ROOT / "wc2.1_2.5m_elev.zip"
    m = download(WC_ELEV_URL, z, timeout=300)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.endswith(".tif"):
                out = WC_ROOT / Path(n).name
                if not out.exists():
                    out.write_bytes(zf.read(n))
    log("WorldClim elevation raster ready")
    return dict(sha256=m["sha256"], bytes=m["bytes"], resolution="2.5 arc-minutes")


# ---------------------------------------------------------------- Caltech Camera Traps (LILA BC) ---------------------
CCT_ROOT = RAW / "cct"
CCT_BBOX = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json"
CCT_IMG = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/"


def camera_traps(profile: Profile) -> dict:
    """A stratified subset of Caltech Camera Traps (CDLA-Permissive 1.0, Beery et al. ECCV 2018): real camera-trap
    frames with bounding boxes, including empty frames, night infrared frames and multi-animal frames. Used to measure
    the animal detector and robustness to camera-trap conditions. Region: south-western USA (not India)."""
    CCT_ROOT.mkdir(parents=True, exist_ok=True)
    meta = CCT_ROOT / "caltech_bboxes_20200316.json"
    download(CCT_BBOX, meta, timeout=300)
    d = json.loads(meta.read_text(encoding="utf8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    rng = random.Random(20261219)
    by_loc = defaultdict(list)
    for im in d["images"]:
        by_loc[str(im.get("location"))].append(im)
    # stratify: locations x (day/night) x (empty / single / multiple animals)
    strata = defaultdict(list)
    for loc, ims in by_loc.items():
        for im in ims:
            a = anns.get(im["id"], [])
            names = {cats[x["category_id"]] for x in a}
            n_box = sum(1 for x in a if "bbox" in x)
            kind = "empty" if names <= {"empty"} else "multi" if n_box >= 2 else "single"
            strata[(loc, kind)].append(im)
    want = profile.camera_trap_images
    keys = sorted(strata)
    per = max(1, want // max(1, len(keys)))
    chosen = []
    for k in keys:
        ims = strata[k][:]
        rng.shuffle(ims)
        chosen += ims[:per + (1 if k[1] == "multi" else 0)]
    rng.shuffle(chosen)
    chosen = chosen[:want]
    lim = RateLimiter(8)
    ok, failed = [], []

    def get(im):
        return download(CCT_IMG + im["file_name"], CCT_ROOT / "images" / Path(im["file_name"]).name, limiter=lim)

    with ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(get, im): im for im in chosen}
        for i, f in enumerate(as_completed(futs)):
            im = futs[f]
            try:
                f.result()
                ok.append(im)
            except Exception as e:
                failed.append(dict(file=im["file_name"], error=str(e)[:200]))
            if i % 100 == 0:
                log(f"camera traps {i + 1}/{len(chosen)}")
    sel = [dict(id=im["id"], file=str(CCT_ROOT / "images" / Path(im["file_name"]).name), location=str(im.get("location")),
                date=im.get("date_captured"), width=im.get("width"), height=im.get("height"),
                annotations=[dict(category=cats[a["category_id"]], bbox=a.get("bbox")) for a in anns.get(im["id"], [])])
           for im in ok]
    (CCT_ROOT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf8")
    log(f"camera traps: {len(ok)} images, {len(failed)} failed")
    return dict(images=len(ok), failed=failed[:20], locations=len({s['location'] for s in sel}),
                licence="CDLA-Permissive-1.0", citation="Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018")


# ---------------------------------------------------------------- iNaturalist occurrences ---------------------------
INAT2 = "https://api.inaturalist.org/v2/observations"
OCC_FIELDS = ("(id:!t,location:!t,observed_on:!t,time_observed_at:!t,positional_accuracy:!t,obscured:!t,"
              "user:(id:!t),taxon:(id:!t,name:!t,iconic_taxon_name:!t))")
OCC_ROOT = RAW / "occurrences"
INAT_LIMIT = RateLimiter(0.9)


def _occ_rows(d):
    out = []
    for o in d.get("results", []):
        loc = o.get("location")
        if not loc:
            continue
        lat, lon = (float(x) for x in loc.split(","))
        out.append(dict(obs_id=o["id"], taxon_id=(o.get("taxon") or {}).get("id"), name=(o.get("taxon") or {}).get("name"),
                        iconic=(o.get("taxon") or {}).get("iconic_taxon_name"), lat=lat, lon=lon,
                        observed_on=o.get("observed_on"), time_observed_at=o.get("time_observed_at"),
                        accuracy=o.get("positional_accuracy"), obscured=o.get("obscured"),
                        user_id=(o.get("user") or {}).get("id")))
    return out


def inat_occurrences(profile: Profile) -> dict:
    """Presence points per species plus a target-group background in peninsular India (research grade only)."""
    sel = json.loads((RAW / "inat" / "selection.json").read_text(encoding="utf8"))
    species = list(dict.fromkeys(sel["known"] + sel["unknown_val"] + sel["unknown_test"]))
    bb = dict(swlat=ECO_BBOX["lat"][0], swlng=ECO_BBOX["lon"][0], nelat=ECO_BBOX["lat"][1], nelng=ECO_BBOX["lon"][1])
    pages = max(1, profile.gbif_per_species // 200)
    rows = []
    for i, t in enumerate(species):
        for page in range(1, pages + 1):
            d = get_json(INAT2, dict(taxon_id=t, quality_grade="research", captive="false", per_page=200, page=page,
                                     order_by="id", order="desc", fields=OCC_FIELDS, **bb), INAT_LIMIT,
                         cache=OCC_ROOT / "species" / f"{t}_p{page}.json")
            rows += [dict(r, kind="presence", query_taxon=t) for r in _occ_rows(d)]
            if page * 200 >= d.get("total_results", 0):
                break
        if i % 10 == 0:
            log(f"occurrences: {i + 1}/{len(species)} species, {len(rows)} points")
    # Target-group background: random chunks of the id sequence, same taxa groups, same region, same quality.
    rng = random.Random(20261219)
    chunks = max(2, profile.gbif_background // 200)
    for c in range(chunks):
        cut = rng.randint(5_000_000, 420_000_000)
        d = get_json(INAT2, dict(quality_grade="research", captive="false", per_page=200, order_by="id", order="asc",
                                 id_above=cut, iconic_taxa="Aves,Mammalia,Amphibia,Reptilia", fields=OCC_FIELDS, **bb),
                     INAT_LIMIT, cache=OCC_ROOT / "background" / f"bg_{cut}.json")
        rows += [dict(r, kind="background", query_taxon=None) for r in _occ_rows(d)]
        if c % 10 == 0:
            log(f"background chunks {c + 1}/{chunks}, {len(rows)} points")
    out = OCC_ROOT / "inat_occurrences.jsonl"
    with open(out, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log(f"iNat occurrences: {len(rows)} rows")
    return dict(rows=len(rows), presence=sum(r["kind"] == "presence" for r in rows),
                background=sum(r["kind"] == "background" for r in rows))


# ---------------------------------------------------------------- GBIF ----------------------------------------------
GBIF = "https://api.gbif.org/v1"
GBIF_LIMIT = RateLimiter(3)
GBIF_ROOT = RAW / "gbif"
EBIRD_DATASET = "4fa7b334-ce0d-4e88-aaae-2e0c138d049e"


def gbif_taxonomy(profile: Profile) -> dict:
    """Match every selected name against the GBIF backbone (built on the Catalogue of Life) to resolve synonyms."""
    sel = json.loads((RAW / "inat" / "selection.json").read_text(encoding="utf8"))
    out = {}
    for t, name in sel["names"].items():
        m = get_json(f"{GBIF}/species/match", dict(name=name, strict="false", verbose="false"), GBIF_LIMIT,
                     cache=GBIF_ROOT / "match" / f"{t}.json")
        out[t] = dict(inat_name=name, gbif_key=m.get("usageKey"), gbif_name=m.get("canonicalName"),
                      status=m.get("status"), match_type=m.get("matchType"), confidence=m.get("confidence"),
                      accepted_key=m.get("acceptedUsageKey") or m.get("usageKey"), rank=m.get("rank"),
                      family=m.get("family"), order=m.get("order"), klass=m.get("class"), genus=m.get("genus"))
    (GBIF_ROOT / "taxonomy_match.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    syn = sum(1 for v in out.values() if v["status"] == "SYNONYM")
    diff = sum(1 for v in out.values() if v["gbif_name"] and v["gbif_name"] != v["inat_name"])
    log(f"GBIF taxonomy: {len(out)} names, {syn} synonyms, {diff} differ from iNaturalist")
    return dict(names=len(out), synonyms=syn, differing=diff)


def gbif_ebird(profile: Profile) -> dict:
    """An independent occurrence sample for birds (eBird via GBIF), used only to test the ecology model."""
    tax = json.loads((GBIF_ROOT / "taxonomy_match.json").read_text(encoding="utf8"))
    per = 150 if profile.final_metrics_allowed else 20
    keep = ("key", "datasetKey", "license", "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters",
            "eventDate", "year", "month", "day", "basisOfRecord", "taxonKey", "acceptedTaxonKey", "species", "issues")
    rows = []
    birds = [(t, v) for t, v in tax.items() if v.get("klass") == "Aves" and v.get("accepted_key")]
    for i, (t, v) in enumerate(birds):
        d = get_json(f"{GBIF}/occurrence/search", dict(
            datasetKey=EBIRD_DATASET, taxonKey=v["accepted_key"], hasCoordinate="true", hasGeospatialIssue="false",
            decimalLatitude=f"{ECO_BBOX['lat'][0]},{ECO_BBOX['lat'][1]}",
            decimalLongitude=f"{ECO_BBOX['lon'][0]},{ECO_BBOX['lon'][1]}", limit=per), GBIF_LIMIT,
            cache=None)
        for r in d.get("results", []):
            rows.append(dict({k: r.get(k) for k in keep}, inat_taxon=int(t)))
        if i % 10 == 0:
            log(f"GBIF eBird: {i + 1}/{len(birds)} species, {len(rows)} records")
    out = GBIF_ROOT / "ebird_sample.jsonl"
    with open(out, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log(f"GBIF eBird sample: {len(rows)} records")
    return dict(records=len(rows), species=len(birds))


# ---------------------------------------------------------------- Open-Meteo ----------------------------------------
ELEV_URL = "https://api.open-meteo.com/v1/elevation"
WX_URL = "https://archive-api.open-meteo.com/v1/archive"
OM_LIMIT = RateLimiter(4)
ENV_ROOT = RAW / "environment"


def _cells(points, res=0.01):
    return sorted({(round(lat / res) * res, round(lon / res) * res) for lat, lon in points})


def elevation(profile: Profile) -> dict:
    """Copernicus GLO-90 elevation for every point we use, at 0.01 degree cells, 100 cells per request."""
    pts = []
    for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8"):
        r = json.loads(l)
        if r["lat"] is not None:
            pts.append((r["lat"], r["lon"]))
    occ = OCC_ROOT / "inat_occurrences.jsonl"
    if occ.exists():
        for l in open(occ, encoding="utf8"):
            r = json.loads(l)
            pts.append((r["lat"], r["lon"]))
    eb = GBIF_ROOT / "ebird_sample.jsonl"
    if eb.exists():
        for l in open(eb, encoding="utf8"):
            r = json.loads(l)
            if r.get("decimalLatitude") is not None:
                pts.append((r["decimalLatitude"], r["decimalLongitude"]))
    cells = _cells(pts)
    store = ENV_ROOT / "elevation_cells.json"
    have = json.loads(store.read_text(encoding="utf8")) if store.exists() else {}
    todo = [c for c in cells if f"{c[0]:.2f},{c[1]:.2f}" not in have]
    log(f"elevation: {len(cells)} cells, {len(todo)} to fetch")
    for k in range(0, len(todo), 100):
        chunk = todo[k:k + 100]
        d = get_json(ELEV_URL, dict(latitude=",".join(f"{a:.2f}" for a, _ in chunk),
                                    longitude=",".join(f"{b:.2f}" for _, b in chunk)), OM_LIMIT)
        for (a, b), e in zip(chunk, d["elevation"]):
            have[f"{a:.2f},{b:.2f}"] = e
        if (k // 100) % 20 == 0:
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(have), encoding="utf8")
            log(f"elevation {k + len(chunk)}/{len(todo)}")
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(have), encoding="utf8")
    return dict(cells=len(have))


def weather(profile: Profile) -> dict:
    """Daily weather (ERA5-based archive) on the observation date for media observations, grouped by date."""
    obs = [json.loads(l) for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8")]
    by_date = defaultdict(set)
    for r in obs:
        if r["lat"] is None or not r.get("observed_on") or r["observed_on"] < "1950-01-01":
            continue
        by_date[r["observed_on"]].add((round(r["lat"], 2), round(r["lon"], 2)))
    store = ENV_ROOT / "weather.json"
    have = json.loads(store.read_text(encoding="utf8")) if store.exists() else {}
    dates = sorted(by_date, reverse=True)
    calls = 0
    for i, day in enumerate(dates):
        locs = [c for c in sorted(by_date[day]) if f"{day}|{c[0]:.2f},{c[1]:.2f}" not in have]
        for k in range(0, len(locs), 50):
            if calls >= profile.weather_max_calls:
                break
            chunk = locs[k:k + 50]
            try:
                d = get_json(WX_URL, dict(latitude=",".join(f"{a:.2f}" for a, _ in chunk),
                                          longitude=",".join(f"{b:.2f}" for _, b in chunk), start_date=day, end_date=day,
                                          daily="temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum",
                                          timezone="auto"), OM_LIMIT)
            except Exception as e:
                log(f"weather {day} failed: {e}")
                continue
            calls += len(chunk)
            d = d if isinstance(d, list) else [d]
            for (a, b), w in zip(chunk, d):
                dd = w.get("daily") or {}
                have[f"{day}|{a:.2f},{b:.2f}"] = dict(temp=(dd.get("temperature_2m_mean") or [None])[0],
                                                      rh=(dd.get("relative_humidity_2m_mean") or [None])[0],
                                                      precip=(dd.get("precipitation_sum") or [None])[0])
        if i % 100 == 0:
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(have), encoding="utf8")
            log(f"weather {i + 1}/{len(dates)} dates, {len(have)} values, {calls} location-calls")
        if calls >= profile.weather_max_calls:
            log(f"weather: stopped at the profile budget of {profile.weather_max_calls} location-calls")
            break
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(have), encoding="utf8")
    return dict(values=len(have), location_calls=calls, dates=len(dates))
