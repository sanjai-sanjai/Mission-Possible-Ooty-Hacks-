# ECHOES guide

The detailed companion to the [main README](../README.md): agents, decision rules, measurements, commands, pages and settings.

**On this page:** [Architecture](#architecture) · [Benchmark results](#benchmark-results) · [More ways to run it](#more-ways-to-run-it) · [Dashboard and features](#dashboard--features) · [Security](#security--responsible-ai) · [Repository layout](#repository-layout) · [Licences](#licences--attribution)

## Architecture

```mermaid
flowchart TB
    subgraph Client["Dashboard & Edge Cameras (apps/frontend, apps/phone)"]
        UI["11-Page SPA (Vanilla JS · Plotly · Leaflet · WaveSurfer · MapLibre · Three.js)"]
        HUB["Center Hub (Multi-Phone WebRTC over LAN HTTPS :8443)"]
    end

    subgraph API["FastAPI Layer (echoes/api)"]
        SEC["Security Middleware (Local Open Access / SHA-256 Role Keys · Rate Limits · Magic-Byte Checks)"]
        ROUTES["103 REST & Live Endpoints + Background Job Queue (WAL Recovery)"]
    end

    subgraph Agents["Orchestrator — Agent 12 (echoes/agents)"]
        direction LR
        DQ["2 · Data Quality"]
        AC["3 · Acoustic<br/>(Perch 2 ONNX)"]
        VI["4 · Visual<br/>(BioCLIP 2 · MegaDetector V6<br/>D-FINE · MobileSAM)"]
        EC["5 · Ecology<br/>(LightGBM SDM)"]
    end

    subgraph Decision["Reasoning, Discovery & Learning"]
        direction LR
        NV["7 · Novelty &<br/>4-Way Policy"]
        FU["6 · Coverage-Aware<br/>Reliability Fusion"]
        EX["9 · Explainability<br/>(Occlusion · Attribution · SHAP)"]
        DI["8 · Pattern Discovery<br/>(Stable Clustering)"]
        IN["10 · Investigation<br/>Priority"]
        CL["11 · Continuous Learning<br/>(Feedback · PSI Drift · Gates)"]
    end

    subgraph Store["Persistence"]
        DB["SQLite (WAL) / PostgreSQL<br/>(Alembic Migrations)"]
        ES["$ECHOES_STORE<br/>(Weights · Checkpoints · Embeddings · Artefacts · Reports)"]
    end

    UI --> SEC
    HUB --> SEC
    SEC --> ROUTES
    ROUTES --> DQ --> AC & VI & EC
    AC & VI & EC --> NV --> FU --> EX --> DI --> IN
    IN --> DB
    CL --> ES
    AC & VI & EC & NV & FU --> ES
    ROUTES --> DB
```

### The 12 Cooperating Agents

Every agent runs inside `Agent.run` with timeouts, retries, structured telemetry, and persistent `AgentTrace` logging — failures are isolated and never crash the pipeline.

| # | Agent | Module | Responsibility |
| ---: | :--- | :--- | :--- |
| 1 | **Acquisition** | `echoes/agents/data.py` | Licence-checked dataset downloads (iNaturalist, ESC-50, CCT, GBIF/eBird, WorldClim, Open-Meteo) |
| 2 | **Data Quality** | `echoes/agents/data.py` | Magic-byte sniffing, size limits, full decode verification, metadata validation |
| 3 | **Acoustic Intelligence** | `echoes/agents/acoustic.py` | 32 kHz mono decode (up to 600 s), Perch 2 windows, multi-label species, bio-activity, ESC-50 noise groups, spectral denoising |
| 4 | **Visual Intelligence** | `echoes/agents/visual.py` | EXIF strip (GPS dropped), quality metrics, pHash, MegaDetector V6 + D-FINE-L detection, MobileSAM outlines, BioCLIP 2 classification, people/vehicle blur |
| 5 | **Ecological Intelligence** | `echoes/agents/reasoning.py` | LightGBM presence-only suitability percentile, range distance, elevation, season/hour plausibility |
| 6 | **Multimodal Fusion** | `echoes/agents/reasoning.py` | Coverage-aware reliability fusion over union of image + audio label spaces with ecological prior and conflict classification |
| 7 | **Novelty Detection** | `echoes/agents/reasoning.py` | Prototype / k-NN / logit-entropy novelty percentiles feeding the four-way `ModalityPolicy` |
| 8 | **Pattern Discovery** | `echoes/agents/discovery.py` | Unfamiliar observation clustering with stability, cohesion, artefact flags, and persistent cluster IDs |
| 9 | **Explainability** | `echoes/agents/explain.py` | Spectrogram occlusion maps, image attribution heatmaps with deletion test, SHAP ecology contributions, deterministic narration |
| 10 | **Investigation** | `echoes/agents/investigation.py` | Observation & cluster prioritisation using transparent weights (`configs/priority.json`) |
| 11 | **Continuous Learning** | `echoes/agents/learning.py` | Audited researcher feedback, admin approvals, PSI drift monitoring, gated challenger retraining & rollback |
| 12 | **Orchestration** | `echoes/agents/orchestrator.py` | Parallel execution, modality combination, persistence, and failure isolation |

### Four-Way Open-Set Decision Policy

Each modality applies an ordered `ModalityPolicy` whose thresholds are fitted **strictly on validation splits** (never on unknown-test species):

1. `bio_activity < bio_threshold` → **Environmental noise / false detection**
2. `P(correct | quality, confidence) < p_correct_min` → **Ambiguous / insufficient evidence**
3. `novelty_percentile > t_unknown` → **Unfamiliar biological pattern**
4. `calibrated_confidence >= c_known` → **Known species**
5. Otherwise → **Ambiguous / insufficient evidence**

Across modalities: no biological evidence → *noise*; confident disagreement → *ambiguous*; any known modality → *known (fused)*; all biological modalities unfamiliar → *unfamiliar*; unfamiliar + ambiguous → *unfamiliar*.

## Benchmark Results

All metrics below are generated by `make registry-docs` from real held-out evaluation runs in [docs/EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) (generated 2026-12-22 on the 83-species evaluated run; updated notes from [docs/COMPLETION_REPORT.md](COMPLETION_REPORT.md) are marked inline). Splits use `StratifiedGroupKFold` grouped by observer and near-duplicate clusters (union-find) with zero cross-split leakage.

| Domain | Metric | Result | Notes |
| :--- | :--- | :--- | :--- |
| **Visual (BioCLIP 2 probe)** | Test top-1 / top-5 / macro-F1 | **90.2%** / **97.6%** / **0.883** | `n = 1,261` held-out photos (83 spp.); zero-shot baseline 86.3% on 67 spp. Latest 92-spp. head: **91.4%** |
| **Acoustic (Perch 2 probe)** | Test top-1 / macro-F1 | **76.1%** / **0.733** | `n = 188` recordings (30 spp.); 95% CI 61.0%–85.9% |
| **Noise Filtering** | Bio-activity AUROC / ESC-50 acc. | **0.987** / **87.5%** | **90.8%** of pure ESC-50 noise flagged non-biological |
| **Open-Set Unknowns** | Image / Audio AUROC | **0.847** / **0.817** | Image near-OOD 0.804 · far-OOD 0.948 · OSCR 0.791 |
| **Calibration (Temp. Scaling)** | Image / Audio test ECE | **0.026 → 0.023** / **0.128 → 0.084** | Temperature fitted on validation split |
| **Ecology (LightGBM SDM)** | Spatial-block CV / eBird test AUC | **0.736** / **0.742** | 117 species; only **1.1%** genuine eBird records flagged unusual |
| **Multimodal Fusion** | Same-event test pairs (`n = 18`) | **100.0%** *(img+audio)* | vs. image-only 44.4%, audio-only 83.3% *(small `n` noted)* |
| **Pattern Discovery** | Unknown-test clustering NMI / ARI | **0.877 / 0.677** (img) · **0.839 / 0.728** (audio) | Audio noise rejection **73.5%**; hyperparameters chosen on val unknowns |
| **Camera Traps (MegaDetector V6)** | Detection AP@0.5 (all / day / IR) | **0.885** / **0.902** / **0.881** | Exact count **85.4%** (`n = 89`); CCT overlap caveat documented |
| **CPU Latency & Memory** | Image / Detector / 40 s Audio | **703 ms** / **206 ms** / **943 ms** | Full observation median **6.7 s** · **3.15 GB RAM** (12-core CPU, no GPU) |

<details>
<summary><b>Robustness, Image Degradation & Self-Supervised Comparison</b></summary>

- **Audio noise sweep (ESC-50 mixtures):** clean `78.2%` → `68.1%` at −5 dB (`69.1%` denoised) → `70.2%` at 0 dB → `73.9%` at 5–10 dB → `79.3%` at 20 dB.
- **Overlapping calls (2 species):** both species in top-2 for `36.1%` of 194 pairs.
- **Image degradation (200 real test photos):** clean `90.0%` → blur 2 px `78.5%` / 6 px `46.0%` *(81% answered ambiguous)* · dark ×0.35 `81.5%` / ×0.15 `49.5%` · simulated IR `73.0%` / `64.5%` · 25% occlusion `55.5%` · 10% resolution `45.5%`.
- **Self-supervised representation check:** Photo SSL slightly improved unknown-test NMI (`0.882 → 0.887`) and k-NN (`0.888 → 0.889`); audio SSL degraded vs. frozen Perch 2 (`0.766 → 0.697`). Frozen embeddings are kept in production discovery for speed and consistency.
- **Known gaps & scientific honesty:** See [docs/BLOCKERS.md](BLOCKERS.md) and Section 15 of [docs/COMPLETION_REPORT.md](COMPLETION_REPORT.md).

</details>

## More ways to run it

### 3D map terrain

Run `python scripts/save_terrain.py` once to keep the Western Ghats terrain on your computer.

### Rebuild everything

To rebuild all datasets and retrain from scratch, run `make data-download` (~1.5 h) followed by `make all`. Profiles are controlled via `PROFILE=smoke|local|hackathon|research` (smoke/local metrics are always flagged non-final).

### Docker

The container image contains only code and frontend assets; models, data, and the database mount from the host store at `/store`.

```bash
docker compose -f infrastructure/docker-compose.yml up -d --build
# Or directly with strict key-based access:
docker build -f infrastructure/docker/Dockerfile -t echoes:local .
grep -E '^ECHOES_(ADMIN|RESEARCHER|VIEWER)_KEY=' .env > .env.keys
docker run -d -p 127.0.0.1:8000:8000 --env-file .env.keys -e ECHOES_STORE=/store -v ~/echoes-store:/store echoes:local
```

<details>
<summary><b>Full <code>make</code> Target Reference</b></summary>

| Stage | Targets |
| :--- | :--- |
| **Data** | `data-discover`, `data-download`, `data-validate`, `preprocess`, `create-splits`, `embed` |
| **Training** | `train-audio`, `train-vision`, `train-vision-activity`, `train-ecology`, `train-self-supervised`, `train-fusion` |
| **Decisions & Eval** | `fit-open-set`, `calibrate`, `evaluate`, `benchmark`, `discover-patterns` |
| **Species Extension** | `extend-data`, `extend-splits`, `extend-vision`, `extend-ecology`, `compare-vision`, `eval-scenes` |
| **Trends & Reports** | `build-trends`, `dataset-report`, `registry-docs` |
| **Operations** | `ghost`, `seed`, `refresh-demo`, `test`, `run`, `stop` |

</details>

## Dashboard & Features

Open `http://127.0.0.1:8000` — local single-user mode requires no sign-in on localhost, and every page leads with the answer while keeping technical evidence one click away.

| Page | Capabilities |
| :--- | :--- |
| **Home** | System overview, recent records, and quick launch into core workflows |
| **Identify** | Drop a photo, video, or sound for full multimodal identification, confidence, and visual/acoustic explanations |
| **Live camera** | Real-time animal detection, left-to-right numbering/counts, automatic visit recording, and dangerous-species alarms |
| **Center Hub** | Control-room wall supporting up to 9 phone cameras paired via QR code over LAN HTTPS (`:8443`) + WebRTC |
| **History** | Searchable archive of visits and uploads with time/place metadata, blurred screenshots, downloads, and deletion |
| **Alerts** | Configurable dangerous species, alarm testing/muting, unread counter, and acknowledgement log |
| **Map** | **Western Ghats 3D** satellite terrain, **Ghost Landscape** (120 sites in 3D), 2D map, plus effort-corrected trends & ecological links |
| **Ghost Lens** | Interactive PS2 occupancy explorer, Trend Autopsy waterfall, Truth Budget planner, and **Try new data** upload scorer |
| **Species** | Fact sheets for recognised species with licensed media, credits, IUCN status, and sourced traits |
| **Unknown patterns** | Clustered unfamiliar observations with stability, cohesion, and artefact indicators for expert triage |
| **How it works** | Plain-language pipeline walkthrough, measured evaluation numbers, and known limitations |

<details>
<summary><b>Video Tracking, Center Hub, Behaviour Plugin & Species Info Details</b></summary>

- **Single analysis entry point:** Both live camera and uploads call `echoes/services/media.py` (`analyze_media`), preserving identical models, thresholds, and rendering (`apps/frontend/js/results.js`).
- **Video pipeline:** Samples 1 frame/s across the clip (up to 240 frames), skips dark/blurry frames, detects up to 24 animals per frame with MegaDetector V6 + D-FINE-L, outlines individuals via MobileSAM (one colour per species), tracks across frames, and converts the audio track to 32 kHz mono WAV. Counts report the peak single-frame count (never summed across frames).
- **Center Hub (`echoes/api/hub.py`):** Starts a minimal LAN HTTPS server (`ECHOES_HUB_PORT=8443`) with a self-signed certificate stored in `$ECHOES_STORE`. Each phone scans a QR code carrying a secret camera link and streams directly to the browser via WebRTC while the laptop rotates inference across active cameras.
- **Pluggable behaviour model (`echoes/services/behaviour.py`):** Runs asynchronously under a timeout after species detection without ever blocking alarms or History saves:
  ```python
  def analyse(inp: dict) -> dict:
      # inp: {visitId, mediaPath, mediaType, species, detections, startTime, endTime}
      return {
          "status": "completed",  # or "failed"
          "primaryBehaviour": "foraging",
          "confidence": 0.71,
          "explanation": "...",
          "segments": [{"startSec": 0.0, "endSec": 4.0, "behaviour": "foraging", "confidence": 0.71}],
      }
  ```
  Configure `ECHOES_BEHAVIOUR_MODEL=your_pkg.module:analyse` in `.env` and enable via `PUT /api/settings {"behaviour_enabled": true}`.
- **Species info (`data/species_info.json`):** Generated with `python -m echoes species-info` (optionally `--only wikipedia` for CC BY-SA 4.0 summaries). Unsourced traits remain explicitly `"Not available"`.

</details>

## Security & Responsible AI

- **Local-first access control:** Full access applies strictly to `127.0.0.1`. Remote requests require ≥16-char role keys (`VIEWER`, `RESEARCHER`, `ADMIN`) stored in `.env` and compared via SHA-256 constant-time digests (`ECHOES_OPEN_ACCESS=0` enforced in Docker).
- **Input & path hardening:** Magic-byte format sniffing, strict upload size limits, full decode checks, token-bucket rate limiting, traversal-safe artefact serving, and security headers on every response.
- **Wildlife & human privacy:** Coordinates for sensitive/threatened species are generalised to a **0.2° grid** externally (and on the 3D map under *Safe locations*). People and vehicles are blurred on display copies using `configs/privacy.json` cut-offs (recognition always reads the original frame). Recordings containing likely human speech are blocked from viewers.
- **Scientific restraint:** Never claims new-species discovery. Every prediction is deterministic and traceable to a versioned model checkpoint, never an LLM.

## Repository Layout

```text
echoes/
├── agents/          # 12 cooperating agents & orchestrator
├── api/             # FastAPI app, security, job queue, live/history/alerts, Ghost Lens, Hub
├── ghost/           # Ghost Lens (PS2): cleaning, occupancy model, Shapley autopsy, DP planner
├── ml/              # BioCLIP 2, Perch 2, MegaDetector V6, D-FINE-L, MobileSAM, open-set, fusion, SDM
├── pipelines/       # CLI/make targets (acquire, prepare, embed, train, evaluate, extend, trends, serve)
├── services/        # analyze_media, tracking, counting, outlines, visits, alerts, behaviour slot, LAN
└── utils/           # HTTP and logging helpers
apps/
├── frontend/        # Zero-build SPA (Plotly, Leaflet, WaveSurfer, MapLibre GL JS, Three.js vendored)
└── phone/           # Lightweight HTTPS camera client for Center Hub
checkpoints/         # 47 trained ECHOES model checkpoints (275 MB) + registry.json
configs/             # Profiles (smoke/local/hackathon/research), priority weights, species extensions
data/                # Small manifests, split IDs, species info, and Ghost Population CSVs
docs/                # Architecture, registries, results, blockers, completion report, Ghost Lens docs
infrastructure/      # Dockerfile and docker-compose.yml
migrations/          # Alembic database migrations
scripts/             # Setup, ONNX exporters (MegaDetector, MobileSAM), terrain cache, report builders
tests/               # 224 unit, API, database, UI, outline, map, and model tests (14 modules)
```

## Licences & Attribution

- **Datasets & media:** iNaturalist media are used under their individual Creative Commons licences with attribution preserved per record (`CC BY-NC` used for research only). Full details in [docs/DATASET_REGISTRY.md](DATASET_REGISTRY.md).
- **Pretrained weights:** BioCLIP 2 (MIT), Perch 2 ONNX (Apache-2.0), MegaDetector V6 (Apache-2.0 / Zenodo CC BY 4.0), torchvision Faster R-CNN (BSD-3-Clause).
- **Frontend libraries:** Plotly (MIT), Leaflet (BSD-2), WaveSurfer (BSD-3), MapLibre GL JS (BSD-3), Three.js (MIT) — licence files live in `apps/frontend/vendor/`.
- **3D map layers:** EOxCloudless 2025 satellite imagery (CC BY-NC-SA 4.0, **non-commercial use only**), AWS Terrain Tiles, and OpenFreeMap / OpenMapTiles / OpenStreetMap place labels.
