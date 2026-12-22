# ECHOES — Beyond the Canopy

A multimodal biodiversity intelligence platform for the Western Ghats. It takes an observation (one or more photos, an
audio recording, a location, a time, optional weather), runs twelve cooperating agents over it, and returns one of four
decisions with the evidence behind it:

| Decision | Meaning |
|---|---|
| **Known species** | Recognised with calibrated confidence and within the range of known observations |
| **Unfamiliar biological pattern** | Biological, but unlike every known species. A lead for expert review, never a confirmed new species |
| **Environmental noise or false detection** | Rain, wind, water, machinery, human activity, empty camera-trap frames |
| **Ambiguous or insufficient evidence** | Poor quality, low confidence, or confident modalities that disagree |

Every prediction comes from trained models run on the input. Every metric comes from an evaluation run on held-out
data and is written to a report file. Nothing in the dashboard is static or simulated. Measured results are in
[docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md), which `make registry-docs` regenerates from the reports. Known
gaps are in [docs/BLOCKERS.md](docs/BLOCKERS.md).

## What it does (mapped to the brief)

- **A. Preprocessing and integration:**
  - Real data from iNaturalist (research grade, CC licences only), ESC-50, Caltech Camera Traps, GBIF / eBird, WorldClim 2.1 and Open-Meteo.
  - Files are checked by magic bytes and full decoding.
  - Records are deduplicated by perceptual hash and by embedding similarity.
  - Missing covariates are filled with imputers fitted on the training split only.
  - Splits are grouped by observer and near-duplicate cluster, and audited for leakage.
- **B. Recognition:**
  - **Acoustic:** Perch 2 windows feed multi-label species heads (overlapping calls), a biological-activity detector, an environmental-sound classifier and spectral denoising.
  - **Visual:** BioCLIP 2 with a trained species head for 83 species (fine-tuning the last BioCLIP block was also trained and compared; the frozen-backbone head scored higher on validation and was kept), MegaDetector V6 (a camera-trap detector) to find animals, the COCO detector together with MegaDetector to find people and vehicles for blurring, a measured image-quality model, and an empty-frame model for camera traps.
- **C. Multimodal reasoning:**
  - Coverage-aware reliability fusion over the union of image and audio label spaces, with an ecological prior.
  - Conflicts are classified and reported.
  - Missing modalities degrade gracefully, and every agent failure is recorded.
- **D. Self-supervised learning and discovery:**
  - Contrastive adapters trained without species labels.
  - Clustering of unfamiliar observations, with parameters chosen on unknown-validation species.
  - Stability, cohesion and artefact flags for each cluster; cluster identities are kept stable across re-clustering.
- **E. Open-set recognition:**
  - Several novelty scores are compared, and the selection and thresholds are fitted on validation-unknown species.
  - The final test uses species never used for any choice.
  - The four-way decision policy is shown above.
- **F. Ecology and explainability:**
  - Presence-only species distribution models with spatial-block cross-validation and an independent eBird test.
  - Habitat and season plausibility checks.
  - Calibrated confidence.
  - **Explanations:** occlusion maps for spectrograms, attribution heatmaps with a deletion test for images, and SHAP contributions for ecology.
  - Plain-language narration generated only from model outputs.
  - Investigation priority with visible weights.
- **Expert feedback and continuous learning:**
  - Researchers confirm or correct a result and an admin approves it. Every step is audited.
  - Approved corrections on uploaded photos train a challenger species head. It can be promoted only if its macro-F1 on the unchanged test split is at most 0.005 below the champion's and it is at least as accurate on the corrected photos. Otherwise promotion is refused and the challenger is marked rejected. An admin can also reject a challenger, and rollback returns to the previous champion.
  - Held-out records, and uploads that copy a validation, test, unknown-species or cross-region photo, never reach training.
- **5. Dashboard:** 11 tabs, including Live camera, History, Alerts and Species info; biodiversity trends and ecological links are on the Ecological map tab. **6. Evaluation:** see [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md); the final state of every requirement is in [docs/COMPLETION_REPORT.md](docs/COMPLETION_REPORT.md).

## Quick start

Requirements: Python 3.10, about 25 GB of free disk for data and weights, and a CPU (no GPU needed). Docker is optional.

```bash
make setup                      # Windows without make: .\make.ps1 setup
make data-download              # real datasets, licences recorded (about 1.5 h on a home connection)
make all                        # validate → preprocess → splits → embed → train → open-set → calibrate → fusion → discovery → evaluate → seed
make run                        # http://127.0.0.1:8000  (API docs at /docs)
make stop
```

`make setup` does the following:
- installs the pinned requirements;
- writes random admin and researcher API keys to `.env`, which is git-ignored;
- migrates the database;
- downloads BioCLIP 2, Perch 2 (ONNX) and the COCO detector weights, checking their SHA-256 checksums;
- downloads the MegaDetector V6 weights (MDV6-apa-rtdetr-c, Zenodo, MD5 checked) and converts them to ONNX with
  `scripts/export_megadetector.py`, using the Apache-2.0 RT-DETRv2 code from the PytorchWildlife wheel (unpacked, not installed).

Large datasets and public pretrained weights live in `$ECHOES_STORE` (default `~/echoes-store`), outside the repository.
The trained ECHOES model checkpoints (`registry.json`, species heads, activity/environment classifiers, fusion,
open-set novelty scorers, ecology models, SSL adapters and imputer) are included in `checkpoints/` (275 MB). After
cloning, run `make setup` to download the public pretrained weights (BioCLIP 2, Perch 2, COCO detector and MegaDetector V6),
then copy `checkpoints/` into `$ECHOES_STORE/checkpoints/`.

Profiles: `PROFILE=smoke|local|hackathon|research`. Smoke and local runs are for checking the pipeline; their metrics
are flagged non-final in every report.

### Run in Docker

The image holds the code and the dashboard only. Models, data and the database stay in the store on the host, which
is mounted at `/store`. Every request inside the container needs a key: local single-user mode is off there.

```bash
docker compose -f infrastructure/docker-compose.yml up -d --build   # http://127.0.0.1:8000
# or, without compose:
docker build -f infrastructure/docker/Dockerfile -t echoes:local .
grep -E '^ECHOES_(ADMIN|RESEARCHER|VIEWER)_KEY=' .env > .env.keys   # keys only (git- and docker-ignored)
docker run -d -p 127.0.0.1:8000:8000 --env-file .env.keys -e ECHOES_STORE=/store -v ~/echoes-store:/store echoes:local
```

Verified on 21 Dec 2026 with Docker 29.1.3 in WSL 2 (Ubuntu 24.04) on this laptop:
- the image built (2.8 GB, CPU-only PyTorch);
- the container became healthy and loaded all 7 model parts in about 50 s, using 2.6 GB of memory;
- the dashboard and read endpoints answered;
- admin-only requests were refused without a key and allowed with the admin key.

The verified run used the `docker run` form, with a copy of the database. Script and output: `diagnostics/final-check-20261221/docker_test.sh` and
`docker_check.txt` in the store. The compose file was not run.

### Make targets

| Stage | Targets |
|---|---|
| Data | `data-discover`, `data-download`, `data-validate`, `preprocess`, `create-splits`, `embed` |
| Training | `train-audio`, `train-vision`, `train-vision-activity`, `train-ecology`, `train-self-supervised`, `train-fusion` |
| Decisions | `fit-open-set`, `calibrate` |
| Evaluation | `evaluate` (confidence intervals, noise robustness at −5 to 20 dB, overlapping calls, image degradation), `benchmark` (latency and memory) |
| Discovery | `discover-patterns` |
| Species extension | `extend-data`, `extend-splits`, `extend-vision` (add species to the current vision model), `extend-ecology` (habitat models for the added species, existing species unchanged), `compare-vision`, `eval-scenes` (old vs new model) |
| Trends | `build-trends` (iNaturalist yearly and monthly record counts for every recognised species, corrected for recording effort, plus ecological links from the habitat models; needs internet, about 5 minutes the first time, cached after) |
| Data you can look at | `dataset-report` (writes `reports/datasets/training_data.csv`, `species_summary.csv` and `gallery.html` in the store) |
| Service | `seed` (analyses held-out test records so the dashboard has real content), `refresh-demo` (after a model change: re-analyses stored records made by an older model, adds test records of added species, removes any record a model has since trained on), `registry-docs`, `test`, `run`, `stop` |

## Dashboard

| # | Page | What it shows |
|---|---|---|
| 1 | Overview | Decision mix, latest analyses, headline test metrics with their sources |
| 2 | Multimodal lab | Upload photos, audio, location, time and weather; follow the agents live; full result |
| 3 | Acoustic analysis | Waveform and spectrogram, detected events, per-window species and noise, denoised playback, occlusion map |
| 4 | Visual analysis | Detected animals with boxes, per-region species, quality, attribution heatmap with deletion test |
| 5 | Multimodal reasoning | Fusion weights and contributions, conflicts, missing-modality behaviour, fusion test results |
| 6 | Unknown discovery | UMAP map of unfamiliar observations, clusters with stability and artefact flags, discovery evaluation |
| 7 | Ecological map | Observations (sensitive species generalised), relative suitability layers by month, location context. Below the map, **trends and ecological links**: each species' share of Western Ghats iNaturalist records by year and month (corrected for the growth in recording, with 95% intervals and a multiple-testing-corrected trend test), what shapes its range in the habitat model, how its habitat suitability follows elevation, temperature and rainfall, and which species are recorded in the same places more often than an effort-aware chance model predicts |
| 8 | Live camera | Camera and microphone on/off and selection, live species and confidence, boxes when the detector returns them, visit recording with timer; the upload box takes one video (with or without sound), up to 6 photos (JPG, PNG, WebP), one sound (MP3, WAV, M4A, OGG) or photos with a sound, with progress and each input's own result |
| 9 | History | One folder per visit or upload (`<Species>_<YYYY-MM-DD_HH-MM-SS>` or `Unidentified_…`) with screenshot, video, frames, audio and `result.json`; search, sort, filter, download, delete |
| 10 | Alerts | Choose dangerous species, alarm (test, stop, mute, volume, acknowledge), alert list with unread count on the tab |
| 11 | Species info | Fact sheets for the species the models can name: licensed photo and sound with credit, sourced facts, "Not available" where there is no source |
| 12 | Ghost Lens | PS2 bonus mission, the Ghost Population: what is truly disappearing, not merely no longer detected. Real losses and gains versus ghosts of recorder outages and F2 firmware, with an exact 16-story probability per site and species, a Trend Autopsy, Firmware Twins, a held-out check and a live field-check plan. See [docs/ghost/README.md](docs/ghost/README.md) |

The former tabs Biodiversity analytics, Investigation centre, Training centre, Dataset management and Transparency
were removed from the navigation on 2026-12-19. Every backend API they used
(`/api/analytics`, `/api/investigations`, `/api/training`, `/api/datasets`, `/api/transparency`, `/api/reports`) still works.

### Training data you can look at

The embeddings under `embeddings/` are numbers computed from the photos and sounds, so they are not readable. To show the
real files, run `.\make.ps1 dataset-report` and open, in the store's `reports/datasets/` folder:
- `gallery.html`: real training and test photos for every species with the photographer's credit and licence, sound
  players, and the species held out as "unknown" (never trained on) shown separately;
- `training_data.csv`: every photo and sound used anywhere (14,314 rows), with species, split, file path, licence,
  credit and source page; no locations;
- `species_summary.csv`: per-species counts by split (a copy is in `docs/`).

### Live camera, uploads and History

- **One analysis service:** `echoes/services/media.py` (`analyze_media`) is the only entry point. It calls the existing agents and the orchestrator's own decision functions, and changes no model, threshold or label. The live camera and uploaded videos both use it, and their results render with the same components (`apps/frontend/js/results.js`).
- **Videos become photos:** one frame per second is analysed across the whole video (up to 240, spread evenly over longer videos; settings `video_sample_every_s`, `video_timeline_max_frames`), and blurred or dark frames are skipped. Every detected animal in a frame (up to 24) is cropped and classified separately. The 12 clearest, non-duplicate frames form the gallery. The audio track is converted to mono 32 kHz WAV for the sound model. The original file is never modified.
- **Numbering and counts:** every animal box gets a label such as "Tiger 1", "Tiger 2", numbered left to right per species (`echoes/services/counting.py`). Only boxes the open-set policy names as a known species get a species name; the rest are counted as "Unfamiliar animal", "Animal (not sure)" or too small to name. Each picture shows a line such as "Tiger: 2, Chital: 1. Total 3 animals" on Live, upload results, video frames and the observation page, and a video shows its busiest frame. This groups the existing per-box decisions and changes none of them.
- **Across frames:** a species is reported when the existing open-set policy named it in at least `video_min_support_frames` frames (default 2). Frames that did not name it never count against it, and a species named in fewer frames is listed under "Needs review". Counts are the largest number visible in a single frame, never a sum over frames.
- **Combining:** the existing fusion and final decision run on the best frames and the audio, through a normal observation. Visits therefore also appear in tabs 1–7, and unfamiliar patterns appear in Unknown discovery.
- **Steps:** Uploading → Extracting → Images | Audio | Video → Combining results → Saved. Each step shows waiting, processing, completed, skipped or failed, and failed steps can be retried. There is no separate video model: the Video card's timeline comes from frames across the whole clip analysed as photos.
- **Missing data:** "No audio found in this video", "No species detected from audio", "No clear image found" (the analysis continues with the audio), "No animal detected", "Animal detected, species uncertain" and "Analysis failed" with the reason. No species name is ever forced; when a model is not trained, cards say "Not available".
- **Live visits:** a visit starts at the first detection: a known species, an unfamiliar pattern, or an ambiguous result with an animal box. It ends after `absence_timeout_s` seconds (default 15) without one, so short gaps never create duplicate visits. The recording is uploaded and processed in the background, and detection and alarms never wait for it.
- **Alarms:** a species marked dangerous in Alerts sounds an alarm on the live camera immediately, once per visit, with a banner on every tab. Uploads show a danger badge and stay silent.
- **Privacy:** raw recordings, frames and audio can contain people and voices, so only researcher keys can open them, through a header or a signed link that expires after one hour. Screenshots use the visual agent's blurred display copy: people, and vehicles (for number plates), are blurred with the cut-offs in `configs/privacy.json`; recognition always uses the original image.
- **Photos and sounds:** photos and/or one sound go through `/api/observations`, the existing multimodal path: the result shows each input's own score next to the fused decision. A video goes through the video flow above. Corrupt or unsupported files are refused with "Analysis failed" and the reason.
- **Settings:** `GET/PUT /api/settings` covers the absence time, frame interval, upload size limit (default 500 MB), frames kept, camera location (optional, used by the ecological check), alarm volume and mute, and dangerous species.

### Connecting a behaviour model

Behaviour analysis is a slot, not a model: until you attach one, every visit shows "Behaviour analysis not connected yet".

1. Write a function that takes this input and returns this output:
   ```python
   def analyse(inp: dict) -> dict:
       # inp = {visitId, mediaPath, mediaType, species: {taxon_id, species, common, confidence},
       #        detections: [{taxon_id, species, common, start_s, end_s, frames, max_confidence}], startTime, endTime}
       return {"status": "completed",            # or "failed"
               "primaryBehaviour": "foraging", "confidence": 0.71, "explanation": "...",
               "segments": [{"startSec": 0.0, "endSec": 4.0, "behaviour": "foraging", "confidence": 0.71}]}
   ```
2. Put `ECHOES_BEHAVIOUR_MODEL=your_package.your_module:analyse` in `.env`.
3. Enable it with an admin key: `PUT /api/settings {"behaviour_enabled": true}`. Optionally set `behaviour_timeout_s` (default 120).

It runs after species detection, in the background, under a timeout. A slow or failing model marks only the Behaviour card as failed: species results, History saving and alarms never wait for it (`echoes/services/behaviour.py`).

### Species info data

`python -m echoes species-info` builds `data/species_info.json` from the models' label sets:
- names, taxonomy, IUCN status and endemic flag from iNaturalist;
- a licensed dataset photo and sound sample, with credit;
- activity time computed from observation timestamps.

`--only wikipedia` adds page summaries (CC BY-SA 4.0, linked). It respects Wikipedia's rate limits, and a rebuild keeps summaries already fetched.

Everything else (habitat, diet, features, danger level, safety advice) stays "Not available" until someone adds it, with a source, to `data/species_info_overrides.json`. Facts without a source are ignored.

## Ghost Lens (PS2 bonus mission)

`.\make.ps1 ghost` (or `make ghost`) cleans the six mission CSVs and fits the detection and occupancy models on CAL
sites only. It then writes every result to `data/ghost_out/` and `docs/ghost/RESULTS.md`: offline, about 30 seconds.
`.\make.ps1 run` then shows the **Ghost Lens** tab.

On the 60 BLIND sites it finds 91 real losses, 64 of them hidden from naive counting by late false alarms. It also finds
30 ghost declines and 47 ghost increases. On held-out CAL sites, presence is right 91.5% of the time against 74.2% for
naive counting, and 0 of 30 species trends point the wrong way, against 10 for naive counting.

Method, API and tests: [docs/ghost/README.md](docs/ghost/README.md). Honest metrics and weaknesses:
[docs/ghost/MODEL_CARD.md](docs/ghost/MODEL_CARD.md). Demo script: [docs/ghost/DEMO.md](docs/ghost/DEMO.md).

## Architecture in one paragraph

- **API:** FastAPI with a SQLite database (WAL mode; PostgreSQL also works), migrated with Alembic.
- **Jobs:** a persistent queue with two workers. Jobs interrupted by a restart are marked failed with the reason.
- **Analysis:** an orchestrator runs the acoustic, visual and ecological agents in parallel, each with a timeout and retries. Then the novelty, fusion, explainability, discovery and investigation agents run.
- **Storage:** results, traces, embeddings, detections and explanations are stored per observation.
- **Frontend:** a dependency-free single-page app with vendored Plotly, Leaflet and WaveSurfer.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Security and responsible use

- **API keys and roles:** keys map to viewer, researcher and admin roles. They are compared as SHA-256 hashes in constant time, and live only in `.env`.
- **Local single-user mode (default on the laptop):** requests from the same computer get full access without a key, so the dashboard does not ask for one. Requests from any other computer must send a valid key and get that key's role. The Docker image and docker-compose turn this mode off (`ECHOES_OPEN_ACCESS=0`); turn it off too if a proxy on the same machine forwards outside traffic to the server. Keys shorter than 16 characters are ignored, and the server logs the variable's name (never the key) at start-up.
- **Rate limits** apply per client, with tighter limits on uploads.
- **Uploads:** each file is checked by its content, not its extension, against size limits, and decoded fully before use.
- **Paths:** traversal-safe artefact serving; security headers on every response.
- **Sensitive species:** exact coordinates are generalised to a 0.2° grid for anyone below admin.
- **People:** faces and people detected in photos are blurred. Recordings with likely human speech are not playable by viewers. Live-camera and uploaded recordings, frames and audio are served only to researcher keys; screenshots use people-blurred images.
- **No new-species claims:** the system never says a new species was discovered.
- **No LLM** produces any prediction or explanation.

## Repository layout

```
echoes/agents     the 12 agents and the orchestrator
echoes/ml         models, training utilities, open-set, calibration, fusion, ecology, clustering, rendering
echoes/pipelines  make-target entry points (acquire, prepare, embed, train, openset, fusion, discover, evaluate, serve)
echoes/api        FastAPI app, security, job queue, live/history/alerts router (live.py)
echoes/services   analyzeMedia, video extraction, History visits, alerts, settings, species info, behaviour slot
echoes/ghost      Ghost Lens (PS2 bonus mission): cleaning, detection model, 16 stories, twins, autopsy, labels, planner
apps/frontend     dashboard (vanilla JS)
migrations        Alembic schema
configs           profiles and priority weights
tests             unit, API, database and model tests
docs              plan, traceability, progress, registries, results, blockers, architecture
infrastructure    Dockerfile and compose file
```

## Licences and attribution

Each dataset's licence and attribution are listed in [docs/DATASET_REGISTRY.md](docs/DATASET_REGISTRY.md) and on the
dashboard's Dataset management page.
- **Media:** iNaturalist media are used under their individual CC licences, with attribution kept per record. Media under non-commercial licences (CC BY-NC) are used for research only.
- **Model weights:** BioCLIP 2 (MIT), Perch 2 (Apache 2.0), torchvision detector (BSD-3-Clause).
- **Frontend libraries:** Plotly (MIT), Leaflet (BSD-2), WaveSurfer (BSD-3); their licence files are in `apps/frontend/vendor`.
