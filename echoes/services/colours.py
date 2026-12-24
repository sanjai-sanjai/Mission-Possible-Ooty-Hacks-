"""One colour per species, the same in every picture, video and page.

Each species has a home colour that depends only on its number. When two species in one picture or video have home
colours that look alike, the one with the larger number takes the next clearly different one, so two species never look
the same side by side.
Animals without a species name get the two grey tones, which no species uses.
"""
from __future__ import annotations

PALETTE = ["#e8352e", "#2f7bff", "#ffd400", "#00d5e5", "#8a2fd0", "#ff8a1f", "#f03ad0", "#00a878",
           "#1f2fa0", "#ffa3c4", "#b4f03c", "#8f4a14"]
DIFFERENT = 150  # smallest distance between two colours that people tell apart at a glance
UNSURE = "#d5dbe0"
UNFAMILIAR = "#8f98a3"


def _apart(a: str, b: str) -> float:
    """How different two colours look (weighted RGB distance; black to white is about 765)."""
    (r1, g1, b1), (r2, g2, b2) = rgb(a), rgb(b)
    m = (r1 + r2) / 2
    return ((2 + m / 256) * (r1 - r2) ** 2 + 4 * (g1 - g2) ** 2 + (2 + (255 - m) / 256) * (b1 - b2) ** 2) ** 0.5


def assign(taxa, held: dict | None = None) -> dict[int, str]:
    """taxon id -> colour for the species of one picture or video. `held`: colours already on screen (the live camera);
    they are kept and the dict is extended."""
    out = held if held is not None else {}
    for t in sorted({int(t) for t in taxa if t is not None} - set(out)):
        used = set(out.values())
        ring = [PALETTE[(t + i) % len(PALETTE)] for i in range(len(PALETTE))]
        far = lambda c: min((_apart(c, u) for u in used), default=1e9)
        out[t] = next((c for c in ring if far(c) >= DIFFERENT), None) or max(ring, key=far)
    return out


def of(animal: dict, colours: dict[int, str]) -> str:
    """Colour of one animal: its species colour, or a grey when it has no species name."""
    if animal.get("group") == "maybe":
        return colours.get(int(animal["maybe"]["taxon_id"]), UNSURE)
    if animal.get("group", "species") == "species" and animal.get("taxon_id") is not None:
        return colours.get(int(animal["taxon_id"]), UNSURE)
    return UNFAMILIAR if animal.get("group") == "unfamiliar" else UNSURE


def rgb(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def legend(counts: dict, colours: dict[int, str]) -> list[dict]:
    """Rows for the key of a picture: colour, name, how many. From counting.count_animals()."""
    rows = [dict(taxon_id=e["taxon_id"], name=e["name"], count=e["count"], colour=colours.get(int(e["taxon_id"]), UNSURE))
            for e in counts.get("species") or []]
    rows += [dict(taxon_id=e["taxon_id"], name=e["name"], count=e["count"], colour=colours.get(int(e["taxon_id"]), UNSURE))
             for e in counts.get("maybe") or []]
    if counts.get("unfamiliar"):
        rows.append(dict(taxon_id=None, name="Unfamiliar animal", count=counts["unfamiliar"], colour=UNFAMILIAR))
    n = (counts.get("unsure") or 0) + (counts.get("too_small") or 0)
    if n:
        rows.append(dict(taxon_id=None, name="Animal (not sure)", count=n, colour=UNSURE))
    return rows
