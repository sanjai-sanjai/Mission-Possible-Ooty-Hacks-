"""Data acquisition pipeline (Agent 1 runs these steps). Each step is resumable and records provenance."""
from __future__ import annotations

import json
import time

from ..config import RAW
from ..ml.datasets import inat, sources
from ..utils.logs import log

ALL_STEPS = ["inat", "worldclim", "wc_elevation", "esc50", "camera_traps", "occurrences", "gbif_taxonomy", "gbif_ebird",
             "weather"]


def _steps(args, default):
    return [s.strip() for s in args.only.split(",")] if getattr(args, "only", None) else default


def discover(profile, args):
    """Query source catalogues and choose the species sets. Writes raw/inat/selection.json."""
    return inat.select_species(profile)


def download_all(profile, args):
    steps = _steps(args, ALL_STEPS)
    results = {}
    for step in steps:
        t0 = time.time()
        try:
            results[step] = dict(status="ok", result=STEP_FUNCS[step](profile))
        except Exception as e:  # a failed source is recorded as a blocker; the other sources continue
            log(f"acquisition step {step} FAILED: {e!r}")
            results[step] = dict(status="failed", error=repr(e)[:400])
        results[step]["seconds"] = round(time.time() - t0, 1)
        results[step]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        path = RAW / "acquisition_log.json"
        old = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        old[step] = results[step]
        path.write_text(json.dumps(old, indent=1, default=str), encoding="utf8")
    return results


def _inat(profile):
    sel_path = RAW / "inat" / "selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf8")) if sel_path.exists() else inat.select_species(profile)
    inat.fetch_observations(profile, sel)
    rows = [json.loads(l) for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8")]
    inat.fetch_taxa(sorted({r["taxon_id"] for r in rows} | set(sel["known"]) | set(sel["unknown_val"])
                           | set(sel["unknown_test"])))
    return inat.fetch_media(profile)


STEP_FUNCS = {
    "inat": _inat,
    "worldclim": sources.worldclim,
    "wc_elevation": sources.worldclim_elevation,
    "camera_traps": sources.camera_traps,
    "esc50": sources.esc50,
    "occurrences": sources.inat_occurrences,
    "gbif_taxonomy": sources.gbif_taxonomy,
    "gbif_ebird": sources.gbif_ebird,
    "elevation": sources.elevation,
    "weather": sources.weather,
}


def validate(profile, args):
    """Check every downloaded file: present, non-empty, decodable; write data/manifests/raw_inventory.json."""
    from ..ml.datasets.validate import validate_all
    return validate_all(profile)
