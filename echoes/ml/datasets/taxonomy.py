"""Canonical taxonomy: iNaturalist taxon records (with ancestors) reconciled with the GBIF backbone.
Original labels are kept for auditing; synonyms are reported, never merged silently."""
from __future__ import annotations

import json
from functools import lru_cache

from ...config import RAW

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
THREATENED = {"VU", "EN", "CR", "EW", "EX", "NT"}
IUCN_CODES = {10: "LC", 20: "NT", 30: "VU", 40: "EN", 50: "CR", 60: "EW", 70: "EX"}


@lru_cache(maxsize=1)
def taxa() -> dict:
    f = RAW / "inat" / "taxa.json"
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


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
    """Threatened, near-threatened or flagged by iNaturalist: precise locations are generalised for non-admins."""
    t = taxa().get(str(taxon_id)) or {}
    return bool(t.get("threatened")) or (iucn(taxon_id) or "") in THREATENED


def name_check(taxon_id) -> dict:
    m = gbif_match().get(str(taxon_id)) or {}
    t = taxa().get(str(taxon_id)) or {}
    return dict(inat_name=t.get("name") or m.get("inat_name"), gbif_name=m.get("gbif_name"), gbif_key=m.get("gbif_key"),
                gbif_status=m.get("status"), gbif_match=m.get("match_type"),
                differs=bool(m.get("gbif_name") and t.get("name") and m["gbif_name"] != t["name"]))
