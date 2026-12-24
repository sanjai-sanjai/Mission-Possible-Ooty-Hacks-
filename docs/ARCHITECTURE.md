# Architecture

## Overview

```
                 ┌──────────────────────── dashboard (apps/frontend, 10 pages) ────────────────────────┐
                 │  hash router · Plotly · Leaflet · WaveSurfer · MapLibre · Three.js · no key needed    │
                 └───────────────────────────────────────┬──────────────────────────────────────────────┘
                                                         │ HTTPS/JSON, multipart uploads
┌────────────────────────────────────────────── echoes.api (FastAPI) ──────────────────────────────────────────────┐
│ security: role keys (viewer/researcher/admin), token-bucket rate limits, security headers, content sniffing       │
│ 43 endpoints: observations, media, jobs, species, map, ecology, analytics, clusters, investigations, feedback,    │
│ annotations, drift, retrain, models, reports, datasets, transparency, audit, exports                              │
│ jobs: persistent queue (DB) · analysis worker (1) · maintenance worker (1) · restart recovery                     │
└───────────────────────────────┬─────────────────────────────────────────────────────────────┬────────────────────┘
                                │                                                             │
                 ┌──────────────▼───────────── Orchestrator (agent 12) ─────────────┐   ┌──────▼──────────────┐
                 │ parallel, each with timeout + retries + trace:                   │   │ SQLite (WAL) /      │
                 │   Acoustic (3) · Visual (4) per image · Ecological (5)           │   │ PostgreSQL          │
                 │ then: Novelty (7) per modality/window/region → Fusion (6)        │   │ 20 tables, Alembic  │
                 │   → four-way decision → Explainability (9) → Discovery (8)       │   │ observations, media,│
                 │   → Investigation (10) → persist                                 │   │ predictions, events,│
                 │ Data quality (2) validates every upload before it is queued      │   │ detections, embeds, │
                 │ Continuous learning (11): feedback, drift, challenger, gates     │   │ explanations, traces│
                 │ Acquisition (1): dataset downloads as jobs                       │   │ clusters, jobs, ... │
                 └──────────────────────────────┬───────────────────────────────────┘   └─────────────────────┘
                                                │ loads champions from the registry
                 ┌──────────────────────────────▼───────────── $ECHOES_STORE ───────────────────────────────────┐
                 │ models/ (BioCLIP 2, Perch 2 ONNX, detector) · checkpoints/<model>/<version>/ (sha256-checked) │
                 │ checkpoints/registry.json (champion + history) · embeddings/ · reports/ · raw/ · processed/   │
                 │ uploads/ · artefacts/ (spectrograms, heatmaps, denoised audio, blurred displays) · logs/      │
                 └───────────────────────────────────────────────────────────────────────────────────────────────┘
```

## The twelve agents

The agents are Python classes that do real computation. None of them is a language model. Each call runs through
`Agent.run`, which enforces a timeout, retries transient errors and returns a result object instead of raising. That
result records the status, duration, retries, model version and inputs, and it is stored as an `AgentTrace` row.

| # | Agent | Module | Work |
|---|---|---|---|
| 1 | Acquisition | `agents/data.py` | Runs dataset acquisition steps (licences, rate limits, checksums) as background jobs |
| 2 | Data quality | `agents/data.py` | Detects the format from magic bytes, enforces size limits, decodes fully, validates metadata. The same file is analysed again each time |
| 3 | Acoustic intelligence | `agents/acoustic.py` | See the details after this table |
| 4 | Visual intelligence | `agents/visual.py` | See the details after this table |
| 5 | Ecological intelligence | `agents/reasoning.py` | Relative suitability, range distance, elevation, season and hour plausibility, plus a candidate list from location alone |
| 6 | Multimodal fusion | `agents/reasoning.py` | Coverage-aware reliability fusion, conflict classification, missing-modality handling |
| 7 | Novelty detection | `agents/reasoning.py` | Selected novelty score turned into a percentile, then the four-way decision per modality, window and region |
| 8 | Pattern discovery | `agents/discovery.py` | Clusters unfamiliar observations; stability, cohesion, artefact flags, stable IDs, nearest known species |
| 9 | Explainability | `agents/explain.py`, model `explain` methods | Occlusion maps, attribution heatmaps with a deletion test, SHAP for ecology, narration built from those values |
| 10 | Investigation | `agents/investigation.py` | Priority score per observation and per cluster from visible weights (`configs/priority.json`) |
| 11 | Continuous learning | `agents/learning.py` | See the details after this table |
| 12 | Orchestration | `agents/orchestrator.py` | Parallel execution, decision assembly, persistence, failure isolation |

**Agent 3 — acoustic intelligence.** Decodes up to 600 s of audio and resamples it to 32 kHz. It embeds Perch 2
windows (5 s, overlapping), then runs four models on them:
- multi-label species;
- biological activity;
- environmental classes;
- recording-level pooling.

It also produces events, a spectrogram and denoised audio.

**Agent 4 — visual intelligence.** For each image:
- reads EXIF (GPS is dropped) and measures quality and a perceptual hash;
- detects animals, people and vehicles;
- blurs people;
- classifies species for the whole frame and for each crop;
- builds the taxonomic hierarchy and scores empty frames.

**Agent 11 — continuous learning.**
- Researchers give feedback; admins approve annotations.
- Drift is measured with the population stability index (PSI).
- A challenger model is retrained on approved annotations. A performance gate decides promotion, and rollback is available.

## Decision policy

Each modality has a fitted `ModalityPolicy`. The checks run in order:

1. Biological activity < `bio_threshold` → **environmental noise / false detection**
2. P(correct | measured quality, confidence) < `p_correct_min` → **ambiguous / insufficient evidence**
3. Novelty percentile > `t_unknown` → **unfamiliar biological pattern**
4. Calibrated confidence ≥ `c_known` → **known species**
5. Otherwise → **ambiguous / insufficient evidence**

**Where the thresholds come from:**
- `t_unknown` and the novelty method are chosen on known-validation versus unknown-validation species.
- Unknown-test species are used only for the final report.
- `c_known` maximises accuracy when a decision is made, subject to a coverage floor on validation.
- The biological-activity thresholds are Youden points on validation.
- **Images:** whole-frame noise comes from the empty-frame model fitted on validation camera locations, applied when no animal is detected.

**Combining modalities.** No biological evidence anywhere gives noise. Confident modalities that conflict give
ambiguous. Otherwise:
- any modality known → known (fused species);
- all biological modalities unfamiliar → unfamiliar;
- a mix of unfamiliar and ambiguous → unfamiliar;
- anything else → ambiguous.

## Data and leakage control

- **Splits:** `StratifiedGroupKFold` (seed 20261219) over groups formed by joining each observer with their near-duplicate clusters (union-find).
- **Unknown species:** the unknown-validation and unknown-test species are disjoint from each other and from every label space.
- **Cross-region set:** records from the cross-region test set whose group appears in training are removed.
- **Ecology:** training points exclude every observation used as media anywhere.
- **Camera traps:** whole camera locations are split 60/20/20.
- **Records:** split manifests store only IDs and are hashed. Every report records the split hashes and the hardware.

## Storage model

**Repository (code, configuration and small manifests only):**
- code: `echoes/`, `apps/`, `migrations/`;
- configuration: `configs/`;
- small manifests: `data/manifests`, `data/splits`.

**`$ECHOES_STORE`:**
- `raw/`: downloads plus `acquisition_log.json`;
- `processed/observations.parquet`;
- `embeddings/`: Perch windows, BioCLIP tokens in float16, CCT;
- `checkpoints/<model>/<version>/`: `model.pt` or `.joblib`, `card.json`, sha256;
- `checkpoints/registry.json`: champion, versions, promotion history;
- `reports/`: training, open-set, calibration, evaluation, discovery;
- `db/echoes.db`, `uploads/`, `artefacts/`.

## Security

**Authentication and roles:**
- Requests from this computer need no key and get full access; the dashboard never asks for one.
- Requests from another computer need a key. Keys are set in the environment (`.env`, git-ignored, generated by setup).
- Roles: viewer, then researcher (uploads, feedback, re-cluster), then admin (promote, rollback, approve, retrain, audit).
- Anonymous read access can be turned off with `ECHOES_PUBLIC_READ=0`.

**Rate limits:** 600 requests/min per IP with bursts of 120; uploads 20/min with bursts of 10.

**Uploads:**
- At most 6 images and 1 audio file.
- Size limits are 25 MB per image and 120 MB of audio.
- The type is taken from the file's bytes, not its extension, and each file is decoded fully.
- A file that was analysed before is analysed again; every upload is its own record.

**Serving files:** artefacts are served only from inside `artefacts/`, after path resolution checks.

**Privacy:**
- Sensitive species are shown on a 0.2° grid to non-admins.
- Distance to the nearest record is hidden from non-admins.
- People in photos are blurred.
- Viewers cannot play recordings where speech is likely.

**Audit:** an audit log records every write.
