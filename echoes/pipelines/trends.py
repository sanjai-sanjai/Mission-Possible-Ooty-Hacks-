"""Biodiversity trends and ecological links for the dashboard (`python -m echoes build-trends`).

TRENDS. Yearly and monthly counts of research-grade iNaturalist records in the Western Ghats (iNaturalist place
53229) for every species the system recognises (photo or sound model), from the official public API histogram endpoint
at about one request per second (responses cached under raw/inat/trends). Raw counts mostly measure how many people use
iNaturalist (regional records grew roughly 80-fold between 2013 and 2026), so each species is shown as a REPORTING RATE:
its records divided by all research-grade records of its class (birds, mammals, amphibians or reptiles) in the same
region and year (or month), with a Wilson 95% interval. A trend is the Theil-Sen slope of the yearly reporting rate over
complete years (the current, partial year is excluded; years with fewer than MIN_EFFORT class records are skipped),
tested with Kendall's tau; it is called rising or falling only when the Benjamini-Hochberg q-value over all species
is below 0.05 and at least MIN_YEARS years are usable. These are relative indices from opportunistic citizen-science
data (observer behaviour, identification ease and popularity also change), not population estimates.

ECOLOGICAL LINKS, from the trained ecology models (nothing is refitted here):
  drivers       share of LightGBM gain of each environmental variable in each species' presence-vs-background model
  correlations  Spearman correlation between each species' predicted habitat suitability and each variable, over a
                fixed random sample of the region's target-group background points (real places people record)
  niche         elevation quantiles and effort-corrected month / hour profiles stored with each species model
  together      species recorded in the same 0.1 degree cells more often than an effort-aware chance model predicts
                (see cooccurrence), BH q-values over all tested pairs, from the occurrence records the ecology models
                were trained on. An association in where people record species, not an interaction.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

from ..config import CKPT, RAW, REPORTS
from ..utils.logs import log

OUT = REPORTS / "trends" / "trends.json"
CACHE = RAW / "inat" / "trends"
CLASSES = ("Aves", "Mammalia", "Amphibia", "Reptilia")
FIRST_YEAR = 2005
MIN_EFFORT = 300      # class records in the region in a year, below which that year's rate is too noisy to use
MIN_YEARS = 8         # usable complete years needed before a trend is tested
BG_SAMPLE = 3000      # background points used for the suitability-environment correlations
CELL = 0.1            # degrees, for co-occurrence
FEATURE_LABEL = {
    "elevation": "Elevation", "bio1_mean_temp": "Annual mean temperature", "bio4_temp_seasonality": "Temperature seasonality",
    "bio5_max_temp_warmest": "Hottest-month maximum", "bio6_min_temp_coldest": "Coldest-month minimum",
    "bio12_annual_precip": "Annual rainfall", "bio15_precip_seasonality": "Rainfall seasonality",
    "bio16_precip_wettest_q": "Wettest-quarter rainfall", "bio17_precip_driest_q": "Driest-quarter rainfall",
    "month_sin": "Season", "month_cos": "Season",
}


def bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values (same order as p)."""
    p = np.asarray(p, float)
    n = len(p)
    if not n:
        return []
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q.tolist()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    m = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - m), min(1.0, c + m))


def trend_test(years: list[int], rates: list[float]) -> dict:
    from scipy.stats import kendalltau, theilslopes

    if len(years) < MIN_YEARS or np.allclose(rates, rates[0]):
        return dict(years=len(years), tested=False)
    slope, intercept, lo, hi = theilslopes(rates, years)
    tau, p = kendalltau(years, rates)
    mean = float(np.mean(rates))
    return dict(years=len(years), first=int(min(years)), last=int(max(years)), tested=True, slope_per_year=float(slope),
                slope_ci95=[float(lo), float(hi)], pct_of_mean_per_year=float(100 * slope / mean) if mean > 0 else None,
                tau=float(tau), p=float(p))


def _hist(params: dict, tag: str):
    from ..ml.datasets import inat
    from ..utils.http import get_json

    CACHE.mkdir(parents=True, exist_ok=True)
    base = dict(place_id=inat.WG, quality_grade="research", date_field="observed")
    r = get_json(f"{inat.API}/observations/histogram", dict(base, **params), limiter=inat.LIMIT, cache=CACHE / f"{tag}.json")
    if not (CACHE / f"{tag}.json").exists():
        (CACHE / f"{tag}.json").write_text(json.dumps(r), encoding="utf8")
    return r["results"]


def _species() -> list[dict]:
    from sqlalchemy import select

    from .. import db

    db.init_db()
    with db.session() as s:
        rows = s.scalars(select(db.Species).where(db.Species.in_image_model | db.Species.in_audio_model)).all()
        return [dict(taxon_id=int(r.taxon_id), name=r.scientific_name, common=r.common_name, klass=r.klass, iucn=r.iucn,
                     sensitive=bool(r.sensitive), photo=bool(r.in_image_model), sound=bool(r.in_audio_model)) for r in rows]


def yearly_monthly(species: list[dict], this_year: int) -> tuple[dict, dict, int]:
    effort_y, effort_m = {}, {}
    n_req = 0
    for k in CLASSES:
        y = _hist(dict(iconic_taxa=k, interval="year"), f"effort_{k}_year")
        m = _hist(dict(iconic_taxa=k, interval="month_of_year"), f"effort_{k}_month")
        n_req += 2
        effort_y[k] = {int(d[:4]): int(v) for d, v in y["year"].items()}
        effort_m[k] = {int(mm): int(v) for mm, v in m["month_of_year"].items()}
    out = {}
    for i, sp in enumerate(species):
        t = sp["taxon_id"]
        y = _hist(dict(taxon_id=t, interval="year"), f"taxon_{t}_year")
        m = _hist(dict(taxon_id=t, interval="month_of_year"), f"taxon_{t}_month")
        n_req += 2
        out[t] = dict(year={int(d[:4]): int(v) for d, v in y["year"].items()},
                      month={int(mm): int(v) for mm, v in m["month_of_year"].items()})
        if i % 20 == 0:
            log(f"trends: iNaturalist counts {i + 1}/{len(species)}")
    return dict(year=effort_y, month=effort_m), out, n_req


def ecology_links(species: list[dict]) -> dict:
    """Drivers, suitability-environment correlations and niche summaries from the champion ecology model."""
    import joblib
    from scipy.stats import spearmanr

    from ..ml import registry
    from ..ml.ecology import SDM_FEATURES, featurize

    v = registry.champion("ecology")
    if not v:
        return dict(available=False, reason="no ecology model is registered")
    model = joblib.load(CKPT / "ecology" / v / "model.joblib")
    rows = [json.loads(l) for l in open(RAW / "occurrences" / "inat_occurrences.jsonl", encoding="utf8")]
    bg = [r for r in rows if r["kind"] == "background"]
    rng = np.random.default_rng(0)
    bg = [bg[i] for i in rng.choice(len(bg), min(BG_SAMPLE, len(bg)), replace=False)]
    X, _ = featurize(bg)
    keep = ~np.isnan(X[:, :9]).any(1)
    X = X[keep]
    env_feats = [f for f in SDM_FEATURES if not f.startswith("month")]
    per = {}
    for sp in species:
        t = sp["taxon_id"]
        b = model.models.get(t)
        if b is None:
            continue
        gain = np.asarray(b.feature_importance("gain"), float)
        share = defaultdict(float)
        for f, g in zip(SDM_FEATURES, gain):
            share[FEATURE_LABEL[f]] += g
        tot = sum(share.values()) or 1.0
        drivers = sorted(({"label": k, "share": v_ / tot} for k, v_ in share.items()), key=lambda d: -d["share"])
        suit = b.predict(X)
        corr = {}
        for j, f in enumerate(SDM_FEATURES):
            if f in env_feats:
                rho, p = spearmanr(suit, X[:, j])
                corr[f] = float(rho) if rho == rho else None
        prof = model.profiles.get(t, {})
        cv = model.cv.get(t, {})
        eq = prof.get("elev_q")
        per[t] = dict(drivers=drivers, correlations=corr, spatial_block_auc=cv.get("spatial_block_auc"), presences=cv.get("presences"),
                      elevation=dict(p2_5=eq[1], p50=eq[2], p97_5=eq[3]) if eq else None,
                      month_ratio=prof.get("month_ratio"), hour_ratio=prof.get("hour_ratio"),
                      n_month=prof.get("n_month"), n_hour=prof.get("n_hour"))
    return dict(available=True, version=v, background_points=int(keep.sum()), features=env_feats,
                feature_labels=[FEATURE_LABEL[f] for f in env_feats], species=per)


def cooccurrence(species: list[dict]) -> dict:
    """Pairs recorded in the same cells more often than an effort-aware chance model predicts. Recording effort is very
    uneven (a few hotspots hold most records), so a plain independence test calls almost every pair "together". Here each
    species' chance of being recorded in a cell is proportional to that cell's recorded richness (distinct taxa in all
    occurrence and background records, an effort proxy), scaled so the expected number of cells equals the observed one;
    the expected overlap is the sum over cells of the two chances, and the p-value is Poisson (one-sided)."""
    from scipy.stats import poisson

    ids = {s["taxon_id"] for s in species}
    cells = defaultdict(set)
    rich = defaultdict(set)
    for l in open(RAW / "occurrences" / "inat_occurrences.jsonl", encoding="utf8"):
        r = json.loads(l)
        if r.get("lat") is None:
            continue
        c = (math.floor(r["lat"] / CELL), math.floor(r["lon"] / CELL))
        t = int(r.get("query_taxon") or r.get("taxon_id") or -1)  # the queried species (records may be subspecies)
        rich[c].add(int(r.get("taxon_id") or t))
        if r.get("kind") == "presence" and t in ids:
            cells[t].add(c)
    C = sorted(rich)
    pos = {c: i for i, c in enumerate(C)}
    w = np.array([len(rich[c]) for c in C], float)
    w /= w.sum()
    tax = sorted(t for t in cells if len(cells[t]) >= 10)
    P = {}
    for t in tax:
        n = len(cells[t])
        p = np.minimum(1.0, n * w)
        for _ in range(20):
            tot = p.sum()
            if tot <= 0 or abs(tot - n) < 1e-6:
                break
            p = np.minimum(1.0, p * n / tot)
        P[t] = p
    pairs = []
    for i, a in enumerate(tax):
        for b in tax[i + 1:]:
            sh = len(cells[a] & cells[b])
            na, nb = len(cells[a]), len(cells[b])
            exp = float(np.dot(P[a], P[b]))
            pv = float(poisson.sf(sh - 1, exp)) if sh > 0 else 1.0
            pairs.append(dict(a=a, b=b, shared_cells=sh, cells_a=na, cells_b=nb, expected=exp, lift=sh / exp if exp else None,
                              jaccard=sh / (na + nb - sh) if (na + nb - sh) else None, p=pv))
    q = bh([p["p"] for p in pairs])
    for p, qq in zip(pairs, q):
        p["q"] = qq
    sig = [p for p in pairs if p["q"] < 0.05 and p["shared_cells"] >= 5]
    sig.sort(key=lambda p: -(p["lift"] or 0))
    per = defaultdict(list)
    for p in sig:
        per[p["a"]].append(dict(taxon_id=p["b"], shared_cells=p["shared_cells"], lift=p["lift"], q=p["q"]))
        per[p["b"]].append(dict(taxon_id=p["a"], shared_cells=p["shared_cells"], lift=p["lift"], q=p["q"]))
    naive = sum(1 for p in pairs if p["shared_cells"] > p["cells_a"] * p["cells_b"] / len(C))
    return dict(cell_degrees=CELL, cells_with_records=len(C), species_tested=len(tax), pairs_tested=len(pairs),
                pairs_significant=len(sig), pairs_above_naive_independence=naive,
                null_model="chance of a species in a cell proportional to the cell's recorded richness (effort proxy)",
                top_pairs=sig[:60], per_species={k: v[:8] for k, v in per.items()})


def build_trends(profile, args):
    t0 = time.time()
    this_year = datetime.now().year
    species = _species()
    log(f"trends: {len(species)} species recognised by the photo or sound model")
    effort, counts, n_req = yearly_monthly(species, this_year)
    rows, pvals = [], []
    for sp in species:
        t, k = sp["taxon_id"], sp["klass"] if sp["klass"] in CLASSES else None
        c = counts[t]
        ey = effort["year"].get(k, {}) if k else {}
        em = effort["month"].get(k, {}) if k else {}
        yearly = []
        for y in range(FIRST_YEAR, this_year + 1):
            n, e = c["year"].get(y, 0), ey.get(y, 0)
            lo, hi = wilson(n, e) if e else (None, None)
            yearly.append(dict(year=y, n=n, effort=e, rate=n / e if e else None, lo=lo, hi=hi,
                               usable=bool(e >= MIN_EFFORT and y < this_year)))
        use = [r for r in yearly if r["usable"]]
        tr = trend_test([r["year"] for r in use], [r["rate"] for r in use]) if k else dict(tested=False, years=0)
        monthly = []
        for mm in range(1, 13):
            n, e = c["month"].get(mm, 0), em.get(mm, 0)
            lo, hi = wilson(n, e) if e else (None, None)
            monthly.append(dict(month=mm, n=n, effort=e, rate=n / e if e else None, lo=lo, hi=hi))
        rates = [m["rate"] or 0 for m in monthly]
        mean_r = float(np.mean(rates)) if any(rates) else 0
        peaks = [m["month"] for m in monthly if mean_r and (m["rate"] or 0) >= 1.25 * mean_r and m["n"] >= 5]
        rows.append(dict(sp, records_total=int(sum(c["year"].values())), yearly=yearly, trend=tr, monthly=monthly,
                         peak_months=peaks))
        if tr.get("tested"):
            pvals.append((len(rows) - 1, tr["p"]))
    q = bh([p for _, p in pvals])
    for (i, _), qq in zip(pvals, q):
        tr = rows[i]["trend"]
        tr["q"] = qq
        tr["direction"] = ("rising" if tr["slope_per_year"] > 0 else "falling") if qq < 0.05 else "no clear change"
    for r in rows:
        tr = r["trend"]
        if not tr.get("tested"):
            tr["direction"] = "too few records"
        # shown as a lead only, never as a finding: nominal p < 0.05 that does not survive the correction
        tr["leaning"] = ("up" if tr["slope_per_year"] > 0 else "down") if tr.get("tested") and tr["p"] < 0.05 and tr["q"] >= 0.05 else None
    log("trends: ecological links from the ecology model")
    eco = ecology_links(species)
    log("trends: co-occurrence")
    co = cooccurrence(species)
    for r in rows:
        r["ecology"] = (eco.get("species") or {}).get(r["taxon_id"])
        r["together"] = co["per_species"].get(r["taxon_id"], [])
    eco.pop("species", None)
    summary = {d: sum(r["trend"]["direction"] == d for r in rows) for d in ("rising", "falling", "no clear change", "too few records")}
    summary["leaning_not_significant"] = sum(bool(r["trend"].get("leaning")) for r in rows)
    rep = dict(
        built=datetime.now().isoformat(timespec="seconds"), seconds=None,
        region="Western Ghats (iNaturalist place 53229)",
        source="iNaturalist public API v1 /observations/histogram, research grade, date observed; ecology models and the "
               "occurrence records they were trained on",
        requests=n_req, cache=str(CACHE),
        method=dict(rate="species records / all research-grade records of the same class, same region and year (or month)",
                    interval="Wilson 95% interval of the reporting rate", trend="Theil-Sen slope over complete years with "
                    f">= {MIN_EFFORT} class records; Kendall tau test; Benjamini-Hochberg q < 0.05 across all tested species; "
                    f"at least {MIN_YEARS} usable years", partial_year_excluded=this_year,
                    caveat="Relative indices from opportunistic citizen-science records. Changes in who records, where, "
                           "and how easy a species is to photograph or identify also move these numbers. They are not "
                           "population estimates and are meant to point scientists at species worth a proper survey."),
        effort=effort, summary=summary, species=rows, ecology=eco, cooccurrence={k: v for k, v in co.items() if k != "per_species"})
    rep["seconds"] = round(time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_clean(rep), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf8")
    log(f"trends: {summary}; {co['pairs_significant']} species pairs found together more than chance; written {OUT} "
        f"in {rep['seconds']} s")
    return True


def _clean(o):
    """JSON-safe copy: numpy scalars to Python, NaN / infinity to null, integer dict keys to strings."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
