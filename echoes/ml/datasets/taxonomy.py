"""Canonical taxonomy: iNaturalist taxon records (with ancestors) reconciled with the GBIF backbone.
Original labels are kept for auditing; synonyms are reported, never merged silently."""
from __future__ import annotations

import json
from functools import lru_cache

from ...config import RAW, REPO

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
THREATENED = {"VU", "EN", "CR", "EW", "EX", "NT"}
IUCN_CODES = {10: "LC", 20: "NT", 30: "VU", 40: "EN", 50: "CR", 60: "EW", 70: "EX"}


COPY = REPO / "data" / "taxonomy.json"  # in Git, so names, groups and threat status are known without the dataset
NOT_COPIED = ("wikipedia_url", "default_photo", "observations_count")


def _read(f) -> dict:
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


@lru_cache(maxsize=1)
def taxa() -> dict:
    """The records downloaded to the store, on top of the copy that comes with the code."""
    return {**_read(COPY), **_read(RAW / "inat" / "taxa.json")}


def save_copy(records: dict) -> None:
    """Add these taxon records to the copy that comes with the code."""
    new = {t: {k: v for k, v in r.items() if k not in NOT_COPIED} for t, r in records.items()}
    rows = sorted({**_read(COPY), **new}.items(), key=lambda x: int(x[0]))
    COPY.write_text("{\n" + ",\n".join(f"{json.dumps(t)}: {json.dumps(r, ensure_ascii=False)}" for t, r in rows) + "\n}\n",
                    encoding="utf8")
    taxa.cache_clear()


@lru_cache(maxsize=1)
def gbif_match() -> dict:
    f = RAW / "gbif" / "taxonomy_match.json"
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


def lineage(taxon_id) -> dict:
    t = taxa().get(str(taxon_id))
    if not t:
        return {}
    out = {a["rank"]: a["name"] for a in t.get("ancestors", []) if a["rank"] in RANKS}
    out[t["rank"]] = t["name"]
    out["common"] = t.get("common")
    return out


def iucn(taxon_id) -> str | None:
    """IUCN category from the taxon's conservation statuses (global IUCN authority preferred)."""
    t = taxa().get(str(taxon_id))
    if not t:
        return None
    best = None
    for s in t.get("statuses") or []:
        code = (s.get("status") or "").upper()
        if s.get("iucn") in IUCN_CODES:
            code = IUCN_CODES[s["iucn"]]
        auth = (s.get("authority") or "").lower()
        if "iucn" in auth and s.get("place") in (None, 0):
            return code
        if "iucn" in auth and best is None:
            best = code
    return best or ((t.get("conservation") or "").upper() or None)


def is_sensitive(taxon_id) -> bool:
    """Precise locations are generalised for non-admins: for threatened species, and for a species without a record here,
    because nobody can tell that its place is safe to show. 0 means "no species"."""
    return bool(taxon_id) and (str(taxon_id) not in taxa() or is_threatened(taxon_id))


def is_threatened(taxon_id) -> bool:
    """Threatened, near-threatened or flagged by iNaturalist."""
    t = taxa().get(str(taxon_id)) or {}
    return bool(t.get("threatened")) or (iucn(taxon_id) or "") in THREATENED


def name_check(taxon_id) -> dict:
    m = gbif_match().get(str(taxon_id)) or {}
    t = taxa().get(str(taxon_id)) or {}
    return dict(inat_name=t.get("name") or m.get("inat_name"), gbif_name=m.get("gbif_name"), gbif_key=m.get("gbif_key"),
                gbif_status=m.get("status"), gbif_match=m.get("match_type"),
                differs=bool(m.get("gbif_name") and t.get("name") and m["gbif_name"] != t["name"]))
