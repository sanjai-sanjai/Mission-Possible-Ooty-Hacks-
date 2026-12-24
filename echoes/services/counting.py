"""Per-animal numbering and per-species counts for one photo or video frame.

Every animal box already gets its own open-set decision (VisualAgent crops + Orchestrator.image_decision). This module
only groups those per-box results; it never changes a decision, a threshold or a species name:

* a box decided KNOWN_SPECIES joins the group of that species ("Tiger 1", "Tiger 2", ...);
* a box decided UNFAMILIAR_BIOLOGICAL_PATTERN joins "Unfamiliar animal";
* a box without a firm name that is marked "maybe" (a tiny bird, see video_animals.tiny_maybe and name_small_birds) joins
  "Maybe <species>" or "Small bird": it is counted under that label and never as the species itself;
* any other box (ambiguous, noise) joins "Animal (not sure)" and is never given a species name;
* boxes the detector counted but the species model never saw (more than MAX_CROPS animals, or a box under 32 px that
  cannot be cut out) are counted as "too small to name" without a label.

Numbers run left to right by box centre (top to bottom on ties), so "Tiger 1" is the left-most tiger. A number names
a box in this picture only: it does not recognise individual animals across pictures.
"""
from __future__ import annotations

from ..ml.decision import KNOWN, UNFAMILIAR

UNSURE = "Animal (not sure)"
UNFAMILIAR_NAME = "Unfamiliar animal"
TOO_SMALL = "too small to name"


def _centre(b) -> tuple[float, float]:
    if not b:
        return (0.0, 0.0)
    x, y, w, h = b
    return (x + w / 2, y + h / 2)


def maybe_name(m: dict) -> str:
    return m.get("label") or f"Maybe {m['name']}"


def group_of(a: dict) -> tuple[str, object, str]:
    """(kind, key, display name) of one per-box result: kind is species / unfamiliar / unsure."""
    if a.get("category") == KNOWN and a.get("taxon_id") is not None:
        return "species", a["taxon_id"], a.get("common") or a.get("species") or f"taxon {a['taxon_id']}"
    if a.get("maybe"):
        return "maybe", a["maybe"]["taxon_id"], maybe_name(a["maybe"])
    if a.get("category") == UNFAMILIAR:
        return "unfamiliar", UNFAMILIAR, UNFAMILIAR_NAME
    return "unsure", "unsure", UNSURE


def count_animals(animals: list[dict], animal_count: int | None = None) -> dict:
    """animals: per-box results (category, taxon_id, species, common, bbox) in any order.
    animal_count: boxes the detector counted (may exceed len(animals) when some had no crop).

    Returns dict(instances=[one per input box, same order: group, key, name, number, label],
    species=[dict(taxon_id, species, common, count, labels)], unfamiliar, unsure, too_small, total, text)."""
    order = sorted(range(len(animals)), key=lambda i: (_centre(animals[i].get("bbox"))[0], _centre(animals[i].get("bbox"))[1]))
    seen: dict = {}
    inst = [None] * len(animals)
    for i in order:
        kind, key, name = group_of(animals[i])
        n = seen[(kind, key)] = seen.get((kind, key), 0) + 1
        inst[i] = dict(group=kind, key=key, name=name, number=n, label=f"{name} {n}")
    species = {}
    for a, s in zip(animals, inst):
        if s["group"] == "species":
            e = species.setdefault(s["key"], dict(taxon_id=s["key"], species=a.get("species"), common=a.get("common"),
                                                  name=s["name"], count=0, labels=[]))
            e["count"] += 1
            e["labels"].append(s["label"])
    for e in species.values():
        e["labels"].sort(key=lambda t: int(t.rsplit(" ", 1)[1]))
    sp = sorted(species.values(), key=lambda e: (-e["count"], e["name"]))
    maybe = [dict(taxon_id=key, name=maybe_name(next(a["maybe"] for a in animals if (a.get("maybe") or {}).get("taxon_id") == key)), count=n)
             for (kind, key), n in seen.items() if kind == "maybe"]
    unf = sum(1 for s in inst if s["group"] == "unfamiliar")
    uns = sum(1 for s in inst if s["group"] == "unsure")
    total = max(len(animals), int(animal_count)) if animal_count is not None else len(animals)
    small = total - len(animals)
    parts = [f"{e['name']}: {e['count']}" for e in sp]
    parts += [f"{e['name'].replace('Maybe', 'maybe')}: {e['count']}" for e in maybe]
    parts += [f"unfamiliar: {unf}"] * bool(unf) + [f"not sure: {uns}"] * bool(uns) + [f"{TOO_SMALL}: {small}"] * bool(small)
    text = (", ".join(parts) + f". Total {total} animal{'s' if total != 1 else ''}") if total else "No animals counted"
    return dict(instances=inst, species=sp, maybe=maybe, unfamiliar=unf, unsure=uns, too_small=small, total=total, text=text)


def label_regions(animals: list[dict], animal_count: int | None = None) -> dict:
    """count_animals, then write label / number / group onto each box dict in place. Returns the counts without the
    per-box list (it is on the boxes)."""
    c = count_animals(animals, animal_count)
    for a, s in zip(animals, c["instances"]):
        a.update(label=s["label"], number=s["number"], group=s["group"])
    return {k: v for k, v in c.items() if k != "instances"}
