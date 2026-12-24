"""analyzeMedia: the single entry point the Live Camera, video upload and History use to get predictions.

It only wraps the existing agents and their decision functions (the same code the orchestrator runs for the
Multimodal lab): a frame or image goes through VisualAgent.analyze + Orchestrator.image_decision, an audio file
through AcousticAgent.analyze + Orchestrator.audio_decision, and "combine" runs the existing Orchestrator (fusion,
final decision, explanations) on an observation built from the extracted media. No model, threshold or label is
changed here. A species name is reported only when the existing open-set policy decided KNOWN_SPECIES.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from ..ml.decision import KNOWN, NOISE
from . import colours
from .counting import label_regions

_lock = threading.Lock()


class NotAvailable(Exception):
    """The required model is not trained / registered yet."""


def orchestrator():
    """The orchestrator singleton the Multimodal lab uses (same agents, same loaded models)."""
    with _lock:
        from ..agents.orchestrator import orchestrator as shared

        return shared()


def ready() -> dict:
    from ..ml import registry

    need = {"image": ["vision-species", "novelty"], "audio": ["audio-species", "audio-activity", "audio-env", "novelty"]}
    out = {}
    for k, names in need.items():
        missing = [n for n in names if not registry.champion(n)]
        out[k] = dict(available=not missing, missing=missing)
    return out


def _f(x):
    return None if x is None else float(x)


def _region(r: dict) -> dict:
    known = r["category"] == KNOWN
    top = r.get("top") or []
    return dict(category=r["category"], confidence=_f(r.get("confidence")), kind=r.get("kind"), bbox=r.get("bbox"),
                detector_label=r.get("detector_label"), detector_score=_f(r.get("detector_score")),
                taxon_id=r.get("taxon_id") if known else None,
                species=(top[0]["name"] if top else None) if known else None,
                common=(top[0].get("common") if top else None) if known else None,
                candidates=[dict(taxon_id=t["taxon_id"], species=t["name"], common=t.get("common"),
                                 probability=_f(t["probability"])) for t in top[:3]],
                reasons=list(r.get("reasons") or []), maybe=r.get("maybe"))


_on_screen: dict[int, str] = {}  # colours the live cameras are showing now: a species keeps its colour from frame to frame


def finish_animals(animals: list[dict], n_boxes: int | None, held: dict | None = None) -> tuple[dict, dict]:
    """Labels ("Tiger 1"), counts, and one colour per species for the animals of one picture. Returns (counts, colours);
    each animal dict gets label, number, group and colour."""
    counts = label_regions(animals, n_boxes)
    if held is not None and len(held) > len(colours.PALETTE) - 4:
        held.clear()
    col = colours.assign([a["taxon_id"] for a in animals if a["group"] == "species"] +
                         [a["maybe"]["taxon_id"] for a in animals if a["group"] == "maybe" and a["maybe"]["taxon_id"]], held)
    for a in animals:
        a["colour"] = colours.of(a, col)
    counts["legend"] = colours.legend(counts, col)
    return counts, col


def draw_animals(display, animals: list[dict], outlines: list, counts: dict, out: Path) -> str:
    """The picture people see: a coloured shape over every animal, its label, and the key with the counts. `display` is
    the copy in which people are already blurred."""
    from PIL import Image

    from ..ml.paint import picture

    items = [dict(a, score=o) for a, o in zip(animals, outlines)]
    picture(Image.open(display), items, counts["legend"], counts["total"], Path(out))
    return str(out)


def animals_of(out: dict, held: dict | None = None) -> tuple[list, list, list, dict]:
    """From one analysed picture (after image_decision): (regions, animals, outlines, counts). Every animal has its label
    ("Tiger 1"), number, group and the colour of its species; the counts carry the key of the picture."""
    regions = [_region(x) for x in out["region_results"]]
    pairs = [(x, r.get("outline")) for x, r in zip(regions, out["region_results"]) if x["kind"] == "animal_detection"]
    animals = [x for x, _ in pairs]
    n_boxes = int(out.get("animal_count", len(out["animals"])))  # everything found, before the crop cap
    counts, _ = finish_animals(animals, n_boxes, held)
    return regions, animals, [o for _, o in pairs], counts


def outline_picture(out: dict) -> bool:
    """Replace the plain boxes picture of one analysed photo by the outlined one. False: the plain one stays."""
    _, animals, outlines, counts = animals_of(out)
    if not animals or not out.get("display") or all(o is None for o in outlines):
        return False
    try:
        draw_animals(out["display"], animals, outlines, counts, Path(out["boxes"]))
        return True
    except Exception as e:
        from ..utils.logs import log

        log(f"outline picture failed, plain boxes kept: {e!r}")
        return False


def analyze_image(path, artefacts, live: bool = False) -> dict:
    """One photo or video frame -> boxes, per-region species decisions and the frame-level decision. `live`: the browser
    draws over the running camera picture, so the outlines are returned as shapes and no picture is made."""
    if not ready()["image"]["available"]:
        return dict(status="not_available", message="Not available: the image model is not trained yet",
                    missing=ready()["image"]["missing"])
    o = orchestrator()
    t0 = time.time()
    r = o.visual.run(o.visual.analyze, str(path), Path(artefacts), inputs=dict(file=Path(path).name))
    if not r.ok:
        return dict(status="failed", error=r.error or r.status)
    out = r.output
    try:
        best = o.image_decision(out, 0)
    except Exception as e:
        return dict(status="failed", error=f"decision failed: {e!r}")
    b = _region(best)
    regions, animals, outlines, counts = animals_of(out, _on_screen if live else None)
    if live:
        from ..ml.paint import polygons

        for a, o in zip(animals, outlines):
            a["shape"] = polygons(o) if o is not None else None
    else:
        outline_picture(out)
    return dict(status="completed", decision=b["category"], taxon_id=b["taxon_id"], species=b["species"],
                common=b["common"], confidence=b["confidence"], best=b, regions=regions,
                animals=animals, animal_count=counts["total"], counts=counts,
                quality=dict(sharpness=_f(out["quality"]["blur_laplacian_var"]), brightness=_f(out["quality"]["brightness"])),
                people_blurred=out["privacy"]["people_blurred"], display=out.get("display"), boxes=out.get("boxes"),
                model=dict(vision=out.get("version"), detector=out.get("detector_version")),
                latency_ms=round((time.time() - t0) * 1000))


def analyze_audio(path, artefacts) -> dict:
    """One audio file -> per-window activity/environment/species and the recording-level decision."""
    if not ready()["audio"]["available"]:
        return dict(status="not_available", message="Not available: the audio models are not trained yet",
                    missing=ready()["audio"]["missing"])
    o = orchestrator()
    t0 = time.time()
    r = o.acoustic.run(o.acoustic.analyze, str(path), Path(artefacts), inputs=dict(file=Path(path).name))
    if not r.ok:
        return dict(status="failed", error=r.error or r.status)
    A = r.output
    if not A["windows"]:
        return dict(status="completed", decision=None, message="No species detected from audio", windows=[],
                    duration_s=_f(A["duration_s"]))
    d, rn = o.audio_decision(A)
    if d is None:
        return dict(status="failed", error=rn.error or rn.status)
    known = d["category"] == KNOWN
    top = d.get("top") or []
    wins = []
    for w in A["windows"]:
        sp = (w.get("species") or [None])[0]
        env = max(w["environment"].items(), key=lambda kv: kv[1]) if w.get("environment") else (None, None)
        wk = w.get("category") == KNOWN
        wins.append(dict(start=w["start"], end=w["end"], activity=_f(w["activity"]), biological=w["biological"],
                         category=w.get("category"), loudness_db=_f(w.get("loudness_db")),
                         environment=env[0], environment_score=_f(env[1]),
                         taxon_id=sp["taxon_id"] if (sp and wk) else None, species=sp["name"] if (sp and wk) else None,
                         common=sp.get("common") if (sp and wk) else None, probability=_f(sp["probability"]) if sp else None))
    message = None
    if d["category"] == NOISE or not A["biological_windows"]:
        message = "No species detected from audio"
    return dict(status="completed", decision=d["category"], taxon_id=d["taxon_id"] if known else None,
                species=(top[0]["name"] if top else None) if known else None,
                common=(top[0].get("common") if top else None) if known else None,
                confidence=_f(d.get("confidence")), reasons=list(d.get("reasons") or []), message=message,
                candidates=[dict(taxon_id=t["taxon_id"], species=t["name"], common=t.get("common"),
                                 probability=_f(t["probability"])) for t in top[:3]],
                windows=wins, biological_windows=int(A["biological_windows"]), duration_s=_f(A["duration_s"]),
                spectrogram=(A.get("spectrogram") or {}).get("path"), denoised=A.get("denoised"),
                model=dict(audio=A.get("versions")), latency_ms=round((time.time() - t0) * 1000))


def combine(obs_id: str) -> dict:
    """Run the existing Orchestrator (fusion + final decision + explanation) on an observation already registered
    with the extracted media; return its overall result."""
    from .. import db
    from ..agents.orchestrator import analyze_observation

    analyze_observation(obs_id)
    with db.session() as s:
        o = s.get(db.Observation, obs_id)
        if o is None or o.status != "done":
            raise RuntimeError((o.error if o is not None else None) or "the combined analysis did not finish")
        summ = dict(o.summary or {})
        tid, dec, conf = o.decision_taxon_id, o.decision, o.decision_confidence
    sp = None
    if tid is not None and dec == KNOWN:
        from ..ml.datasets import taxonomy as tx

        lin = tx.lineage(int(tid))
        sp = dict(taxon_id=int(tid), species=lin.get("species") or lin.get("genus"), common=lin.get("common"))
    fused = summ.get("fused") or {}  # the orchestrator stores it only when fusion ran
    return dict(decision=dec, confidence=_f(conf), taxon_id=sp["taxon_id"] if sp else None,
                species=sp["species"] if sp else None, common=sp["common"] if sp else None,
                narration=summ.get("narration"), reasons=summ.get("reasons") or [], missing=summ.get("missing") or [],
                failed_agents=summ.get("failed_agents") or [], fusion=dict(
                    available=bool(fused), modalities=fused.get("modalities"), weights=fused.get("weights"),
                    conflict=fused.get("conflict"), agreement=fused.get("agreement"), confidence=_f(fused.get("confidence"))),
                modalities=summ.get("modalities") or {},
                observation_id=obs_id, method="existing fusion (FusionAgent.fuse + final_decision) via the orchestrator")


def analyze_media(kind: str, path=None, artefacts=None, observation_id: str | None = None, camera: str | None = None) -> dict:
    """analyzeMedia(kind, ...): kind = frame | image | audio | combine. `camera`: which live camera a frame comes from."""
    if kind == "frame" and ready()["image"]["available"]:
        from . import live_animals, video_animals

        if video_animals.available():  # else one picture at a time, as for a photo
            return live_animals.look(path, artefacts, camera)
    if kind in ("frame", "image"):
        return analyze_image(path, artefacts, live=kind == "frame")
    if kind == "audio":
        return analyze_audio(path, artefacts)
    if kind == "combine":
        return combine(observation_id)
    raise ValueError(f"unsupported media kind {kind!r}: video is analysed as frames + audio (see services/visits.py)")
