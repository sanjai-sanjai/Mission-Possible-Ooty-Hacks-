"""Agent 12: system orchestration. Runs the analysis for one observation:

  data quality -> (acoustic || visual || ecological context) -> novelty per modality -> ecological plausibility
  -> fusion -> final decision -> explanations -> investigation priority -> discovery assignment -> persistence

Acoustic, visual and ecological agents run in parallel. Each agent has a timeout and is traced (status, duration,
inputs, model version, error, retries). A failing agent is recorded and the observation continues with the remaining
evidence; if nothing usable remains the observation is AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE with the reason.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

from .. import db
from ..config import STORE
from ..ml.calibration import softmax
from ..ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR
from .acoustic import AcousticAgent
from .base import OK, AgentResult
from .discovery import DiscoveryAgent
from .explain import ExplainabilityAgent
from .investigation import InvestigationAgent
from .reasoning import EcologicalAgent, FusionAgent, NoveltyAgent, final_decision, top_k
from .visual import VisualAgent

ARTEFACTS = STORE / "artefacts"
MAYBE_SAME_KIND, MAYBE_OTHER_KIND = 0.5, 0.85  # certainty the species model needs before a weak find counts as an animal
_pool = ThreadPoolExecutor(4, thread_name_prefix="orch")


def _lineage(tid):
    from ..ml.datasets import taxonomy as tx

    lin = tx.lineage(int(tid)) if tid is not None else {}
    return dict(taxon_id=tid, name=lin.get("species") or lin.get("genus"), common=lin.get("common"))


def backs_up(decision: dict, finder_kind: str | None) -> bool:
    """Does the species model support a weak find ("maybe")? It must name a known species. When the finder and the
    species agree on bird or mammal, ordinary certainty is enough; when they do not, it must be very sure."""
    from ..ml.vision.scene import broad_kind

    if decision["category"] != KNOWN:
        return False
    agree = finder_kind is not None and broad_kind(decision["taxon_id"]) == finder_kind
    return decision["confidence"] >= (MAYBE_SAME_KIND if agree else MAYBE_OTHER_KIND)


SURE_BESIDE = 0.9  # measured on held-out photos: at this certainty a withheld name was right in 97 of 100 (known species)


def no_surprises(decisions: list[dict], shaky: list[bool]) -> list[dict]:
    """shaky: a weak find, seen only squeezed between other animals (scene.crowded). It is counted, but it cannot bring in a
    species of its own: it keeps a firm name only when that species was also named on an animal that was found clearly."""
    clear = {d["taxon_id"] for d, s in zip(decisions, shaky) if not s and d["category"] == KNOWN}
    for d, s in zip(decisions, shaky):
        if s and d["category"] == KNOWN and d["taxon_id"] not in clear:
            d["category"] = AMBIGUOUS
            d["reasons"] = ["found weakly between other animals, and no other animal here has this name: it may be parts of two animals"]
    return decisions


def by_company(decisions: list[dict]) -> list[dict]:
    """Animals of one picture or video. A name that was held back (poor view, unusual look) is given after all when the
    species model is at least 90% sure of it AND the same species was firmly named on another animal beside it. Certainty
    alone is not enough: one in five photos of species the model has never seen also gets a sure name. Doubt between
    sister species (savanna or forest elephant) does not count against the one that was firmly named here."""
    genus = lambda t: str(t.get("name") or "").split(" ")[0]
    firm = {}
    for d in decisions:
        if d["category"] == KNOWN:
            firm[d["taxon_id"]] = genus((d.get("top") or [{}])[0])
    for d in decisions:
        if d["category"] not in (UNFAMILIAR, AMBIGUOUS) or d["taxon_id"] not in firm or d["confidence"] is None:
            continue
        sure, g = d["confidence"], firm[d["taxon_id"]]
        if g and sure >= 0.5 and sum(v == g for v in firm.values()) == 1:
            sure = max(sure, sum(t["probability"] for t in d.get("top") or [] if genus(t) == g))
        if sure >= SURE_BESIDE:
            d["reasons"] = [f"named with the help of the same species beside it (species model {d['confidence']:.0%} sure); "
                            f"on its own it was held back: {(d.get('reasons') or ['no reason recorded'])[0]}"]
            d["category"], d["by_company"] = KNOWN, True
    return decisions


class Orchestrator:
    def __init__(self):
        self.acoustic, self.visual, self.eco = AcousticAgent(), VisualAgent(), EcologicalAgent()
        self.novelty, self.fusion, self.explainer = NoveltyAgent(), FusionAgent(), ExplainabilityAgent()
        self.investigator, self.discovery = InvestigationAgent(), DiscoveryAgent()

    def _trace(self, run_id, obs_id, r: AgentResult, outputs: dict | None = None):
        with db.session() as s:
            s.add(db.AgentTrace(observation_id=obs_id, run_id=run_id, agent=r.agent, status=r.status,
                                duration_ms=r.duration_ms, model_version=r.model_version, inputs=r.inputs,
                                outputs=outputs or {}, error=r.error, retries=r.retries))

    # ---- per-modality decisions, shared with the live-camera and video services (echoes/services/media.py) -----------
    def audio_decision(self, A: dict) -> tuple[dict | None, AgentResult]:
        """Open-set decision for one analysed recording (acoustic agent output); also labels every window."""
        T = A["temperature"]
        p = softmax(A["recording_logits"][None], T)[0]
        pc = self.acoustic.p_correct(A, float(p.max()))
        bio_max = max(w["activity"] for w in A["windows"])
        rn = self.novelty.run(self.novelty.score, "audio", A["recording_logits"], A["recording_emb"], T, bio=bio_max,
                              p_correct=pc, inputs=dict(modality="audio"))
        if not rn.ok:
            return None, rn
        d = rn.output[0]
        d.update(top=top_k(p, A["labels"]), p_correct=pc, biological_activity=bio_max,
                 taxon_id=int(A["labels"].taxa[int(p.argmax())]), modality="audio")
        if d["category"] == NOISE:
            env = np.mean([[w["environment"].get(c, 0) for c in ("geophony", "human", "machine")] for w in A["windows"]], 0)
            d["reasons"].append("dominant environmental class: " + ("geophony (rain, wind, water)", "human activity",
                                                                    "machinery / vehicles")[int(env.argmax())])
        # per-window categories (events)
        wn = self.novelty.score("audio", A["window_logits"], A["window_emb"], T,
                                bio=np.array([w["activity"] for w in A["windows"]]))
        for w, n in zip(A["windows"], wn):
            w["category"], w["novelty"] = n["category"], n["novelty"]
        return d, rn

    def image_decision(self, out: dict, k: int = 0) -> dict:
        """Open-set decision for every region of one analysed image (visual agent output); stores them in
        out["region_results"] and returns the image-level decision (most confident non-noise region)."""
        from ..ml.vision.scene import crowded, part_of

        T = out["temperature"]
        P = softmax(out["logits"], T)
        regions = []
        for r_i, reg in enumerate(out["regions"]):
            pc = self.visual.p_correct(out, float(P[r_i].max()))
            bio = out["biological_activity"] if r_i == 0 else reg["detector_score"]
            rn = self.novelty.score("image", out["logits"][r_i], out["emb"][r_i], T, bio=None, p_correct=pc)[0]
            from ..ml.vision.model import VisionModel

            tax = VisionModel.get().taxonomy(out["hier"], r_i)
            rn.update(top=top_k(P[r_i], out["labels"]), p_correct=pc, region=r_i, kind=reg["kind"], bbox=reg["bbox"],
                      detector_score=reg["detector_score"], detector_label=reg["detector_label"], taxonomy=tax,
                      biological_activity=bio, taxon_id=int(out["labels"].taxa[int(P[r_i].argmax())]), image_index=k,
                      modality="image", outline=reg.get("outline"))
            regions.append(rn)
        finds = [g.get("find") or {} for g in out["regions"][1:]]  # the first is the picture as a whole
        no_surprises(regions[1:], [g["kind"] == "maybe_animal" and crowded(g.get("find") or {}, finds) for g in out["regions"][1:]])
        by_company(regions[1:])
        judged, regions = regions, []
        sure = [(r, g) for r, g in zip(judged, out["regions"]) if g["kind"] == "animal_detection"]
        for rn, reg in zip(judged, out["regions"]):
            if reg["kind"] == "maybe_animal":
                if not backs_up(rn, reg.get("finder_kind")):
                    continue  # a weak find the species model does not support is not an animal
                if part_of(reg["find"], *([g["find"] for r, g in sure if (r["taxon_id"] == rn["taxon_id"]) == alike] for alike in (True, False))):
                    continue  # and on an animal of the same species it is a part of that one
                sure.append((rn, reg))
                rn["kind"] = "animal_detection"
                out["animals"].append(dict(bbox=reg["bbox"], score=reg["detector_score"], group="animal", label=reg["detector_label"]))
                out["animal_count"] = int(out.get("animal_count") or 0) + 1
            regions.append(rn)
        # empty-frame check (camera-trap activity model) applies to the whole frame when no animal was detected
        whole, bio = regions[0], out["biological_activity"]
        if bio is not None and out["bio_threshold"] is not None and bio < out["bio_threshold"] and not out["animals"]:
            whole["category"] = NOISE
            whole["reasons"] = [f"image biological activity {bio:.2f} below the fitted threshold "
                                f"{out['bio_threshold']:.2f} and no animal detected: likely an empty or false-trigger frame"]
        out["region_results"] = regions
        # the image-level decision: the most confident non-noise region (whole frame or an animal crop)
        cand = [r for r in regions if r["category"] != NOISE] or regions
        return max(cand, key=lambda r: (r["category"] == KNOWN, r["confidence"]))

    def analyze(self, obs_id: str) -> dict:
        run_id = uuid.uuid4().hex[:12]
        with db.session() as s:
            o = s.get(db.Observation, obs_id)
            if o is None:
                raise KeyError(obs_id)
            media = s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id == obs_id)).all()
            o.status = "processing"
            meta = dict(lat=o.lat, lon=o.lon, month=o.month, hour=o.hour,
                        weather=dict(temp_c=o.temp_c, humidity_pct=o.humidity_pct, precip_mm=o.precip_mm))
        audio = [m for m in media if m.kind == "audio"]
        images = [m for m in media if m.kind == "image"]
        art = ARTEFACTS / obs_id
        # ---- stage 1: modality agents in parallel ----------------------------------------------------------------------
        fa = _pool.submit(self.acoustic.run, self.acoustic.analyze, audio[0].path, art / "audio",
                          inputs=dict(file=Path(audio[0].path).name)) if audio else None
        fv = [_pool.submit(self.visual.run, self.visual.analyze, im.path, art / f"image_{k}",
                           inputs=dict(file=Path(im.path).name)) for k, im in enumerate(images)]
        fe = _pool.submit(self.eco.run, self.eco.analyze, meta["lat"], meta["lon"], meta["month"], meta["hour"], None,
                          meta["weather"], inputs=dict(has_location=meta["lat"] is not None, month=meta["month"]))
        ra = fa.result() if fa else None
        rv = [f.result() for f in fv]
        re_ = fe.result()
        for r in [ra, re_] + rv:
            if r is not None:
                self._trace(run_id, obs_id, r, dict(status=r.status))
        A = ra.output if ra is not None and ra.ok else None
        Vs = [(k, r.output) for k, r in enumerate(rv) if r.ok]
        mod, extras = {}, {}
        # ---- stage 2: novelty and per-modality decisions ----------------------------------------------------------------
        if A is not None:
            d, rn = self.audio_decision(A)
            self._trace(run_id, obs_id, rn)
            if d is not None:
                mod["audio"] = d
        V, best_v = None, None
        for k, out in Vs:
            b = self.image_decision(out, k)
            from ..services.media import outline_picture

            out["outlined"] = outline_picture(out)
            if best_v is None or (b["category"] == KNOWN, b["confidence"]) > (best_v["category"] == KNOWN, best_v["confidence"]):
                best_v, V = b, out
        if best_v is not None:
            mod["image"] = best_v
        # ---- stage 3: ecology plausibility + prior, fusion -----------------------------------------------------------------
        E = re_.output if re_.ok else None
        cands = sorted({d["taxon_id"] for d in mod.values() if d})
        fused, prior = None, None
        if E is not None and E.get("available"):
            r2 = self.eco.run(self.eco.analyze, meta["lat"], meta["lon"], meta["month"], meta["hour"], cands, meta["weather"],
                              inputs=dict(candidates=cands))
            self._trace(run_id, obs_id, r2)
            if r2.ok:
                E = r2.output
        if mod:
            try:
                from ..pipelines.fusion import load_fusion

                F = load_fusion()
                if E is not None and E.get("available"):
                    prior = self.eco.prior(F["union"].taxa, meta["lat"], meta["lon"], meta["month"], meta["hour"])
                img_q = None
                if V is not None:
                    blur = np.log1p(max(V["quality"]["blur_laplacian_var"], 0))
                    img_q = float(np.searchsorted(F["img_quality_ref"], blur) / max(1, len(F["img_quality_ref"])))
                im_in = None if "image" not in mod else dict(logits=V["logits"][mod["image"]["region"]], T=V["temperature"],
                                                             confidence=mod["image"]["confidence"], quality=img_q,
                                                             category=mod["image"]["category"])
                au_in = None if "audio" not in mod else dict(logits=A["recording_logits"], T=A["temperature"],
                                                             confidence=mod["audio"]["confidence"],
                                                             quality=mod["audio"].get("p_correct"),
                                                             category=mod["audio"]["category"])
                alignment = "verified same-event (one submitted observation)" if (im_in and au_in) else "single modality"
                rf = self.fusion.run(self.fusion.fuse, im_in, au_in, prior, alignment, inputs=dict(
                    image=im_in is not None, audio=au_in is not None, ecology=prior is not None))
                self._trace(run_id, obs_id, rf)
                fused = rf.output if rf.ok else None
            except Exception as e:  # fusion model missing: decisions fall back to per-modality evidence
                fused = dict(available=False, reason=f"fusion unavailable: {e}")
        decision, dec_tid, dec_conf, reasons = final_decision(mod, fused)
        missing = [m for m, have in (("audio", bool(audio)), ("image", bool(images)), ("location", meta["lat"] is not None))
                   if not have]
        failed = [r.agent for r in [ra, re_] + rv if r is not None and not r.ok]
        if failed:
            reasons.append("agents that failed and were skipped: " + ", ".join(failed))
        if not audio and not images:
            reasons = ["no audio or image submitted: ecology alone can only suggest candidates"] + reasons
        # ---- stage 4: explanations ------------------------------------------------------------------------------------------
        expl = {}
        if A is not None and "audio" in mod and mod["audio"]["category"] != NOISE:
            cls = int(np.argmax(A["recording_logits"]))
            r3 = self.acoustic.run(self.acoustic.explain, A, cls, inputs=dict(cls=cls))
            self._trace(run_id, obs_id, r3)
            if r3.ok:
                expl["audio"] = r3.output
        if V is not None and "image" in mod and mod["image"]["category"] != NOISE:
            cls = int(np.argmax(V["logits"][mod["image"]["region"]]))
            r4 = self.visual.run(self.visual.explain, V, mod["image"]["region"], cls, art / f"image_{mod['image']['image_index']}",
                                 inputs=dict(cls=cls, region=mod["image"]["region"]))
            self._trace(run_id, obs_id, r4)
            if r4.ok:
                expl["image"] = r4.output
        nearest = []
        if decision == UNFAMILIAR:
            from ..pipelines.openset import load_policy

            _, scorers = load_policy()
            for m, d in mod.items():
                if d and d.get("nearest_known_index"):
                    labels = (V or {}).get("labels") if m == "image" else (A or {}).get("labels")
                    if labels is None:
                        continue
                    for j, sim in zip(d["nearest_known_index"], d["nearest_known_similarity"]):
                        nearest.append(dict(modality=m, taxon_id=int(labels.taxa[j]), name=labels.names[j],
                                            common=labels.commons[j], similarity=float(sim)))
            nearest.sort(key=lambda x: -x["similarity"])
        species = _lineage(dec_tid) if dec_tid is not None else None
        narration = self.explainer.narrate(decision, species, mod, fused, E, (mod.get("image") or {}).get("taxonomy"),
                                           nearest, missing)
        # ---- stage 5: discovery assignment + priority ----------------------------------------------------------------------
        cluster = None
        if decision == UNFAMILIAR:
            m = "image" if "image" in mod and mod["image"]["category"] == UNFAMILIAR else "audio"
            emb = V["emb"][mod["image"]["region"]] if m == "image" else A["recording_emb"]
            cluster = self.discovery.assign(m, emb)
        pri = self.investigator.observation_priority(decision, mod, E, dec_tid, cluster, A)
        # ---- stage 6: persistence ------------------------------------------------------------------------------------------
        self._persist(obs_id, run_id, decision, dec_tid, dec_conf, reasons, mod, A, V, Vs, E, fused, expl, narration,
                      nearest, pri, cluster, failed, missing, images, audio)
        return dict(observation_id=obs_id, decision=decision, taxon_id=dec_tid, priority=pri["score"])

    def _persist(self, obs_id, run_id, decision, tid, conf, reasons, mod, A, V, Vs, E, fused, expl, narration, nearest,
                 pri, cluster, failed, missing, images, audio):
        from ..ml.datasets import taxonomy as tx

        art_rel = lambda p: None if p is None else str(Path(p).relative_to(STORE)).replace("\\", "/")
        with db.session() as s:
            for T in (db.AcousticEvent, db.Detection, db.Prediction, db.Explanation, db.Embedding):
                s.execute(delete(T).where(T.observation_id == obs_id))
            o = s.get(db.Observation, obs_id)
            o.status, o.decision, o.decision_taxon_id, o.decision_confidence = "done", decision, tid, conf
            o.novelty = max([d["novelty"] for d in mod.values() if d], default=None)
            o.priority = pri["score"]
            o.cluster_id = cluster["id"] if cluster else o.cluster_id
            o.processed = db.now()
            o.error = "; ".join(failed) if failed else None
            sens = bool(tid is not None and tx.is_sensitive(tid)) or o.sensitive
            o.sensitive = sens
            o.lat_public, o.lon_public = db.public_coords(o.lat, o.lon, sens)
            if E is not None and E.get("available"):
                cov = E["covariates"]
                o.elevation, o.habitat_zone, o.season = cov.get("elevation"), cov.get("habitat_zone"), cov.get("season")
                o.has_eco = True
            qscore = [d.get("p_correct") for d in mod.values() if d and d.get("p_correct") is not None]
            art = 0.0
            if A is not None:
                bw = [w for w in A["windows"] if w["biological"]]
                if bw:
                    art = float(np.max(np.mean([[w["environment"].get(k, 0) for k in ("geophony", "machine", "human")] for w in bw], 0)))
            o.summary = dict(o.summary or {}, reasons=reasons, narration=narration, missing=missing, failed_agents=failed,
                             modalities={m: dict(category=d["category"], confidence=d["confidence"], novelty=d["novelty"],
                                                 top=d["top"][:3]) for m, d in mod.items() if d},
                             fused=None if not fused or not fused.get("available") else dict(
                                 top=fused["top"], weights=fused["contributions"], conflict=fused["conflict"],
                                 agreement=fused["agreement"], modalities=fused["modalities"], missing=fused["missing"],
                                 confidence=fused["confidence"], entropy=fused["entropy"], alignment=fused["alignment"],
                                 ecology_used=fused["ecology_used"], version=fused["version"]),
                             ecology=None if E is None else {k: v for k, v in E.items() if k != "plausibility"} | dict(
                                 plausibility={str(k): v for k, v in (E.get("plausibility") or {}).items()}),
                             nearest_known=nearest[:5], priority=pri, quality_score=float(np.mean(qscore)) if qscore else None,
                             artefact=art, run_id=run_id)
            for m, d in mod.items():
                if not d:
                    continue
                s.add(db.Prediction(observation_id=obs_id, modality=m,
                                    model_version=str(A["versions"]) if m == "audio" else V["version"], top=d["top"],
                                    confidence=d["confidence"], novelty=d["novelty"], p_correct=d.get("p_correct"),
                                    category=d["category"], reasons=d["reasons"],
                                    evidence=dict(raw_scores=d["raw_scores"], thresholds=d["thresholds"],
                                                  biological_activity=d.get("biological_activity"),
                                                  taxonomy=d.get("taxonomy"))))
            if fused and fused.get("available"):
                s.add(db.Prediction(observation_id=obs_id, modality="fused", model_version=fused["version"], top=fused["top"],
                                    confidence=fused["confidence"], category=decision, reasons=reasons,
                                    evidence=dict(weights=fused["weights"], conflict=fused["conflict"])))
            if E is not None and E.get("available"):
                s.add(db.Prediction(observation_id=obs_id, modality="ecology", model_version=E.get("version"),
                                    top=E["candidates"], category=None, reasons=[E["candidates_note"]],
                                    evidence=dict(covariates=E["covariates"])))
            if A is not None:
                am = next(m for m in audio)
                am_row = s.get(db.MediaFile, am.id)
                am_row.duration_s = A["duration_s"]
                am_row.quality = A["quality"]
                am_row.derived = dict(spectrogram=art_rel(A["spectrogram"]["path"]), spectrogram_meta=A["spectrogram"],
                                      denoised=art_rel(A["denoised"]), hop_s=A["hop_s"], act_threshold=A["act_threshold"],
                                      info=A["info"], windows=[{k: v for k, v in w.items()} for w in A["windows"]])
                # merge consecutive windows with the same category and top species into events
                ev = None
                for w in A["windows"]:
                    key = (w.get("category"), w["species"][0]["taxon_id"] if w.get("category") == KNOWN or w["biological"] else None)
                    if ev and ev["key"] == key and w["start"] <= ev["end"] + 0.01:
                        ev["end"] = w["end"]
                        ev["acts"].append(w["activity"])
                        ev["sp"].append(w["species"])
                        ev["env"].append(w["environment"])
                        ev["nov"].append(w.get("novelty") or 0)
                    else:
                        if ev:
                            self._add_event(s, obs_id, ev)
                        ev = dict(key=key, start=w["start"], end=w["end"], acts=[w["activity"]], sp=[w["species"]],
                                  env=[w["environment"]], nov=[w.get("novelty") or 0], cat=w.get("category"))
                if ev:
                    self._add_event(s, obs_id, ev)
                s.add(db.Embedding(observation_id=obs_id, modality="audio", space="audio-recording",
                                   dim=len(A["recording_emb"]), vector=db.to_blob(A["recording_emb"])))
            for k, out in Vs:
                im_row = s.get(db.MediaFile, images[k].id)
                im_row.width, im_row.height, im_row.quality = out["width"], out["height"], out["quality"]
                im_row.derived = dict(display=art_rel(out["display"]), boxes=art_rel(out["boxes"]), exif=out["exif"],
                                      phash=out["phash"], privacy=out["privacy"], detector=out["detector_version"],
                                      detector_threshold=out["detector_threshold"], bio_threshold=out["bio_threshold"],
                                      biological_activity=out["biological_activity"], people=out["people"],
                                      vehicles=out["vehicles"], animal_count=out.get("animal_count"),
                                      outlined=out.get("outlined", False))
                for r in out["region_results"]:
                    s.add(db.Detection(observation_id=obs_id, media_id=images[k].id, bbox=r["bbox"],
                                       detector_label=r["detector_label"] or r["kind"], detector_score=r["detector_score"],
                                       category=r["category"], species=r["top"], novelty=r["novelty"], taxonomy=r["taxonomy"],
                                       heatmap_path=art_rel((expl.get("image") or {}).get("heatmap"))
                                       if (mod.get("image") or {}).get("region") == r["region"] and (mod.get("image") or {}).get("image_index") == k else None))
            if V is not None and "image" in mod:
                s.add(db.Embedding(observation_id=obs_id, modality="image", space="image-champion",
                                   dim=V["emb"].shape[1], vector=db.to_blob(V["emb"][mod["image"]["region"]])))
            for m, e in expl.items():
                data = {k: v for k, v in e.items() if k != "heatmap"}
                s.add(db.Explanation(observation_id=obs_id, modality=m, method=e.get("method", ""), data=data,
                                     artifact_path=art_rel(e.get("heatmap")),
                                     faithful=(e.get("deletion_test") or {}).get("faithful")))
            s.add(db.Explanation(observation_id=obs_id, modality="text", method="structured narration", data=narration))
            if decision in (UNFAMILIAR, KNOWN) and pri["score"] > 0:
                inv = s.scalars(select(db.Investigation).where(db.Investigation.observation_id == obs_id)).first()
                if inv is None:
                    inv = db.Investigation(observation_id=obs_id, priority=pri["score"])
                    s.add(inv)
                inv.priority, inv.factors, inv.reasons, inv.updated = pri["score"], pri["factors"], pri["reasons"], db.now()
                inv.cluster_id = cluster["id"] if cluster else None

    @staticmethod
    def _add_event(s, obs_id, ev):
        sp = {}
        for lst in ev["sp"]:
            for x in lst:
                if x["probability"] >= 0.5:
                    sp.setdefault(x["taxon_id"], dict(x, probability=0))["probability"] = max(sp[x["taxon_id"]]["probability"] if x["taxon_id"] in sp else 0, x["probability"])
        env = {k: float(np.mean([e[k] for e in ev["env"]])) for k in ev["env"][0]}
        s.add(db.AcousticEvent(observation_id=obs_id, start_s=ev["start"], end_s=ev["end"], category=ev["cat"] or AMBIGUOUS,
                               species=sorted(sp.values(), key=lambda x: -x["probability"]), activity=float(np.max(ev["acts"])),
                               environment=env, novelty=float(np.mean(ev["nov"]))))


_orch = None


def orchestrator() -> Orchestrator:
    global _orch
    if _orch is None:
        _orch = Orchestrator()
    return _orch


def analyze_observation(obs_id: str) -> dict:
    try:
        return orchestrator().analyze(obs_id)
    except Exception as e:
        import traceback

        with db.session() as s:
            o = s.get(db.Observation, obs_id)
            if o is not None:
                o.status, o.error = "failed", f"{type(e).__name__}: {e}"[:1000]
                o.decision = None
        traceback.print_exc()
        raise
