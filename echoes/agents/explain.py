"""Agent 9: explainability. Turns structured model evidence into a readable explanation. Every sentence is generated
from values the models actually produced; nothing is invented. Model explanations are labelled as such and kept
apart from verified facts (dataset labels, published ranges)."""
from __future__ import annotations

from ..ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR
from .base import Agent

CAVEATS = [
    "These are model explanations of what drove the prediction, not verified biological facts.",
    "An unfamiliar biological pattern is a lead for expert review. It may be a species outside the model's "
    "training list, an unusual call or pose, a regional variant or a sensor artefact; it is never a confirmed new species.",
    "Habitat suitability is a relative, model-derived value from presence-only records, not a probability of occurrence.",
]


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


class ExplainabilityAgent(Agent):
    name = "explainability"
    timeout_s = 30.0

    def narrate(self, decision: str, species: dict | None, mod: dict, fused: dict | None, eco: dict | None,
                taxonomy: dict | None, nearest: list | None, missing: list) -> dict:
        lines = []
        head = {KNOWN: "Known species", UNFAMILIAR: "Unfamiliar biological pattern",
                NOISE: "Environmental noise or false detection", AMBIGUOUS: "Ambiguous or insufficient evidence"}[decision]
        if decision == KNOWN and species:
            head += f": {species.get('common') or ''} ({species.get('name')})".replace(" ()", "")
        for m, d in mod.items():
            if not d:
                continue
            t = (d.get("top") or [{}])[0]
            s = f"{m.capitalize()}: {d['category'].replace('_', ' ').lower()}"
            if t:
                s += f"; best match {t.get('common') or t.get('name')} with calibrated confidence {_pct(d.get('confidence'))}"
            s += f"; novelty {d.get('novelty', 0):.2f} (threshold {d['thresholds']['t_unknown']:.2f})"
            if d.get("p_correct") is not None:
                s += f"; estimated chance this modality is right given its quality {_pct(d['p_correct'])}"
            lines.append(s + ".")
            for r in d.get("reasons", []):
                lines.append(f"  - {r}")
        if missing:
            lines.append("Missing evidence: " + ", ".join(missing) + ". The decision uses only the available modalities.")
        if fused and fused.get("available"):
            w = ", ".join(f"{k} {100 * v:.0f}%" for k, v in fused["contributions"].items())
            lines.append(f"Fusion contributions (learned reliability weights): {w}.")
            c = fused.get("conflict") or {}
            if c.get("conflict"):
                lines.append(f"Conflict between modalities: {c.get('reason')}.")
            elif fused.get("agreement"):
                lines.append("Image and sound agree on the same species.")
        if decision == UNFAMILIAR:
            if nearest:
                n = nearest[0]
                lines.append(f"Closest known reference: {n.get('common') or n.get('name')} (embedding similarity "
                             f"{n['similarity']:.2f}), still outside the range of known observations.")
            if taxonomy:
                parts = [f"{lv} {v['name']} ({_pct(v['probability'])})" for lv, v in taxonomy.items() if v.get("probability", 0) >= 0.4]
                if parts:
                    lines.append("Taxonomic placement from the hierarchical heads: probably " + ", ".join(parts) + ".")
        if eco is not None:
            if not eco.get("available"):
                lines.append(f"Ecology: {eco.get('reason')}.")
            elif species and eco.get("plausibility", {}).get(species.get("taxon_id")):
                p = eco["plausibility"][species["taxon_id"]]
                if p.get("available"):
                    lines.append(f"Ecology for {species.get('name')}: habitat suitability percentile {_pct(p['habitat_suitability_percentile'])}, "
                                 f"nearest documented record {p['nearest_record_km']} km, elevation {p.get('elevation')} m "
                                 f"(95% range {p.get('elevation_range_95')}), overall plausibility {_pct(p.get('overall'))}.")
                    if p.get("range_anomaly"):
                        lines.append("This is outside the species' documented records: a possible range anomaly worth checking, "
                                     "not a reason to reject the identification.")
                    if p.get("shap"):
                        top = ", ".join(f"{s['feature']} ({'+' if s['contribution'] > 0 else ''}{s['contribution']:.2f})" for s in p["shap"][:3])
                        lines.append(f"Main habitat-model drivers (SHAP contributions): {top}.")
        return dict(headline=head, lines=lines, caveats=CAVEATS)
