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
  - **Visual:** BioCLIP 2 with a trained species head for 92 species (fine-tuning the last BioCLIP block was also trained and compared; the frozen-backbone head scored higher on validation and was kept), D-FINE and MegaDetector V6 to find animals (small ones are looked at enlarged), MobileSAM to outline each animal, one colour per species, the COCO detector together with MegaDetector to find people and vehicles for blurring, a measured image-quality model, and an empty-frame model for camera traps.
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
- **5. Dashboard:** ten pages, listed under [Dashboard](#dashboard). **6. Evaluation:** see [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md); the final state of every requirement is in [docs/COMPLETION_REPORT.md](docs/COMPLETION_REPORT.md).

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
is mounted at `/store`. With compose no key is asked for, because the port is published on 127.0.0.1 only. With plain
`docker run` every request needs a key.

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

No key and no sign-in: open http://127.0.0.1:8000 and use everything. Each page shows the answer first; the details open on a click.

| Page | What it shows |
|---|---|
| Home | What ECHOES can do, the latest records, and links to the five main features |
| Identify | Drop a photo, a video or a sound and get a name, how sure it is and why. The same file is analysed again every time |
| Live camera | Names animals as they appear, records the visit, sounds the alarm for dangerous animals |
| Center Hub | A wall of up to nine cameras. Each one is a phone: Add camera, scan the code, and its picture appears. Every camera is watched like the Live camera |
| History | Every camera visit, video, photo and sound, newest first, with its time and place; search, filter, change the place, download, delete |
| Alerts | Choose the dangerous animals, test or mute the alarm, see past alerts |
| Map | **Western Ghats 3D** (real sightings on satellite terrain; threatened species only as an approximate area while Safe locations is on), **Ghost Landscape** (the 120 Ghost Lens sites as an illustrated 3D forest, recorders against best estimate) and a 2D map. The 3D map opens from terrain saved on the computer (`python scripts/save_terrain.py`, once) and adds satellite pictures when there is internet. Below it, **trends and ecological links**: how often each species is recorded by year and month (corrected for the growth in recording, with 95% intervals and a multiple-testing-corrected trend test), what shapes its range, and which species are recorded in the same places more often than an effort-aware chance model predicts |
| Ghost Lens | PS2 bonus mission, the Ghost Population: what is truly disappearing, not merely no longer detected. Try new data, the sites to check first, and how we know. See [docs/ghost/README.md](docs/ghost/README.md) |
| Species | Fact sheets for the species the models can name: licensed photo and sound with credit, sourced facts |
| Unknown patterns | Groups of records that match no known species, a lead for an expert |
| How it works | The steps in plain words, the measured results and the limits |

Older links (`#/acoustic`, `#/visual`, `#/reasoning`, `#/map/<taxon id>`) still open the matching page.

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
- **Combining:** the existing fusion and final decision run on the best frames and the audio, through a normal observation. Visits therefore also appear under All results, and unfamiliar patterns appear in Unknown patterns.
- **Steps:** Uploading → Extracting → Images | Audio | Video → Combining results → Saved. Each step shows waiting, processing, completed, skipped or failed, and failed steps can be retried. There is no separate video model: the Video card's timeline comes from frames across the whole clip analysed as photos.
- **Missing data:** "No audio found in this video", "No species detected from audio", "No clear image found" (the analysis continues with the audio), "No animal detected", "Animal detected, species uncertain" and "Analysis failed" with the reason. No species name is ever forced; when a model is not trained, cards say "Not available".
- **Live visits:** a visit starts at the first detection: a known species, an unfamiliar pattern, or an ambiguous result with an animal box. It ends after `absence_timeout_s` seconds (default 15) without one, so short gaps never create duplicate visits. The recording is uploaded and processed in the background, and detection and alarms never wait for it.
- **Alarms:** a species marked dangerous in Alerts sounds an alarm on the live camera immediately, once per visit, with a banner on every page. Uploads show a danger badge and stay silent.
- **Center Hub:** simulates a control room with many cameras. `Add camera` shows a QR code; the phone opens the link and becomes that camera. A phone opens its camera only on an https page, so the first camera starts a second, very small https server on the local network (port 8443, `ECHOES_HUB_PORT`; `echoes/api/hub.py`). It serves only the camera page, and only to a camera's own secret link; nothing else of ECHOES can be reached there. ECHOES makes its own certificate (kept in the store), so the phone warns once. The phone and the laptop must be on the same network; the phone's own hotspot works too. The picture travels directly to the laptop's browser (WebRTC) and as single pictures until that works. One picture is analysed at a time, so the cameras take turns: with four cameras each one is looked at about every ten seconds on this laptop. Cameras are forgotten when ECHOES restarts.
- **Privacy:** raw recordings, frames and audio can contain people and voices, so only this computer (or a researcher key from another one) can open them, through a signed link that expires after one hour. Screenshots use the visual agent's blurred display copy: people, and vehicles (for number plates), are blurred with the cut-offs in `configs/privacy.json`; recognition always uses the original image.
- **Location:** the browser asks once for the location of the computer. A camera visit is saved with it, an upload says "Uploaded in …", and neither counts as proof of where an uploaded animal was. The place name comes from a list inside ECHOES, so no exact position leaves the computer. Threatened animals show only an approximate area to anyone else. Records without a location can get one in History.
- **Speed on battery:** Windows 11 slows programs without a window when the laptop is on battery. ECHOES asks Windows not to do this to its own process (`echoes/services/power.py`). For a demo, keep the laptop plugged in.
- **Photos and sounds:** photos and/or one sound go through `/api/observations`, the existing multimodal path: the result shows each input's own score next to the fused decision. A video goes through the video flow above. Corrupt or unsupported files are refused with "Analysis failed" and the reason.
- **Settings:** `GET/PUT /api/settings` covers the absence time, frame interval, upload size limit (default 500 MB), frames kept, camera location (optional, used by the ecological check), alarm volume and mute, and dangerous species.
- **Deleting** a History item also deletes its files, its result and its alert.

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
3. Enable it on this computer: `PUT /api/settings {"behaviour_enabled": true}`. Optionally set `behaviour_timeout_s` (default 120).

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
sites only. It then writes every result and the trained model to `data/ghost_out/` and `docs/ghost/RESULTS.md`: offline, about 30 seconds.
The **Try new data** box on the Ghost Lens page uses that saved model to answer new sites, tapped in or uploaded as CSV files.
`.\make.ps1 run` then shows the **Ghost Lens** page.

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
- **Frontend:** a dependency-free single-page app with vendored Plotly, Leaflet, WaveSurfer, MapLibre GL JS and Three.js (the last two load only when a 3D map opens).

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Security and responsible use

- **No key on this computer:** requests from the same computer get full access, and the dashboard never asks for a key.
- **Other computers:** by default the server listens on 127.0.0.1 only, so nobody else can reach it. If you open it to a network, requests from other computers need a key from `.env` (viewer, researcher or admin; at least 16 characters, compared as SHA-256 hashes in constant time) and get that key's role. Set `ECHOES_OPEN_ACCESS=0` if a proxy on the same machine forwards outside traffic to the server.
- **Rate limits** apply per client, with tighter limits on uploads.
- **Uploads:** each file is checked by its content, not its extension, against size limits, and decoded fully before use.
- **Paths:** traversal-safe artefact serving; security headers on every response.
- **Sensitive species:** exact coordinates are generalised to a 0.2° grid for everyone except the owner on this computer, and on the 3D map for the owner too while Safe locations is on.
- **People:** faces and people detected in photos are blurred. Recordings with likely human speech are not playable by viewers. Live-camera and uploaded recordings, frames and audio are served only to this computer or to a researcher key; screenshots use people-blurred images.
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
- **Frontend libraries:** Plotly (MIT), Leaflet (BSD-2), WaveSurfer (BSD-3), MapLibre GL JS (BSD-3), Three.js (MIT); their licence files are in `apps/frontend/vendor`.
- **3D map data:** EOxCloudless 2025 satellite images (CC BY-NC-SA 4.0, **non-commercial use only**), Terrain Tiles on AWS, OpenFreeMap / OpenMapTiles / OpenStreetMap place names. The credits stay visible on the map.
