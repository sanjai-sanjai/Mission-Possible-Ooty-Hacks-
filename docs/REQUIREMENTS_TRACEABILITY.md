# Requirements traceability

Each requirement of the brief (PS2) and of the implementation specification is mapped to its implementation and to
the evidence that verifies it.

**How to read the Evidence column:**
- "Report" names a file under `$ECHOES_STORE/reports` written by a real run, also summarised in
  [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).
- "Test" names a pytest test in `tests/`.
- "Pending run" marks a stage whose code is written but whose report does not exist yet.

## A. Data preprocessing and integration

| Requirement | Implementation | Evidence |
|---|---|---|
| Ingest heterogeneous real data | `pipelines/acquire.py`, `ml/datasets/{inat,sources,environment}.py` | `raw/acquisition_log.json`: 9 steps ok |
| Validate files | `ml/datasets/validate.py`; uploads: `agents/data.py` (magic bytes, full decode) | `data/manifests/raw_inventory.json`; tests `test_check_file_rejects_spoofed_extension`, `test_upload_rejects_spoofed_and_empty` |
| Standardise audio | `ml/audio/io.py`: 32 kHz mono, DC removal, peak normalisation, clipping and SNR measures | Test `test_audio_decode_windows_quality` |
| Standardise images | `ml/vision/quality.py`: EXIF orientation, RGB, quality measures | Test `test_image_load_rejects_non_images_and_drops_gps` |
| Handle missing values | `pipelines/prepare.py:fit_imputers`: median, KNN and iterative imputers compared on masked validation values; missing indicators kept | `processed/preprocessing_report.json` (2026-12-20) |
| Remove duplicates and leakage | pHash for photos and embedding similarity for sounds; groups of observer plus near-duplicate cluster; audits | Split audits in `data/manifests/splits.json`: 0 groups in more than one split; extension audit 0 near-duplicate clusters across splits |
| Integrate environmental context | WorldClim 2.1, elevation, Open-Meteo weather, season and hour features | `raw/environment`, ecology report |

## B. Acoustic and visual recognition

| Requirement | Implementation | Evidence |
|---|---|---|
| Species from audio | Perch 2 windows, multi-label species head and attention pooling (`ml/audio/model.py`, `pipelines/train.py:train_audio`) | `reports/training/audio.json`: 30 species, test top-1 0.761, macro-F1 0.733, mAP 0.792 (188 recordings) |
| Overlapping calls | Multi-label sigmoid head; window-level events; two-species overlap test | `evaluation.json` → `audio_noise_robustness.overlap`: both species in the top two for 36.1% of 194 two-species mixtures |
| Separate noise | Biological-activity model, environmental-sound classifier (ESC-50 groups), spectral denoising | `audio.json`: activity test AUROC 0.987, ESC-50 group accuracy 0.875; `evaluation.json` SNR sweep: top-1 0.681 at −5 dB to 0.793 at 20 dB (clean 0.782); 90.8% of pure noise clips flagged non-biological |
| Species from images | BioCLIP 2 with a trained head (92 species since 2026-12-23, 83 before); last-block fine-tune trained and compared (not selected: lower validation macro-F1); zero-shot baseline | `reports/training/vision.json`, `vision_extension.json`: 92 species: test top-1 0.914, top-5 0.980, macro-F1 0.892 (1,532 photos); 83 species: 0.902, 0.976, 0.883 (1,261 photos); zero-shot 0.863 on the 67-species test set |
| Low-quality, blurred or obstructed images | Measured quality, P(correct given quality) model, degradation evaluation; detector crops | `evaluation.json` → `image_degradation` (21 Dec, 200 held-out test photos, 12 synthetic conditions): top-1 0.900 clean; 0.785 / 0.460 at blur radius 2 / 6 px; 0.815 / 0.495 at brightness × 0.35 / × 0.15; 0.730 / 0.645 simulated infrared; 0.820 / 0.555 with a block hiding 9% / 25%; 0.755 / 0.455 at 25% / 10% resolution; 0.830 / 0.705 with pixel noise. Worse photos are mostly answered *ambiguous* (81% at the heaviest blur) rather than named |
| Night / infrared camera traps | Caltech Camera Traps: detector AP for day and night, empty-frame model | `reports/training/camera_traps.json`: detector AP@0.5 0.462 (day 0.584, night/IR 0.341); empty-frame AUROC 0.722 |

## C. Multimodal intelligence

| Requirement | Implementation | Evidence |
|---|---|---|
| Combine audio, image and ecology | `ml/fusion.py`: label union, coverage-aware evidence, reliability fusion, ecological prior | `reports/training/fusion.json`: 18 same-event test pairs, reliability fusion 100% vs image only 44% and audio only 83% |
| Conflicting evidence | `ml/fusion.py:conflict`; decision rule "confident conflict → ambiguous" | Test `test_reliability_fusion_single_modality_and_conflict` |
| Missing modalities | Fusion over the modalities present; agent failures isolated and recorded | Tests `test_missing_model_degrades_gracefully`, `test_agent_failure_and_timeout_are_isolated` |
| Ecological plausibility | `agents/reasoning.py:EcologicalAgent`: suitability percentile, range, elevation, season, hour | `reports/training/ecology.json`: 117 species, spatial-block AUC 0.736, eBird AUC 0.742 |

## D. Self-supervised learning and discovery

| Requirement | Implementation | Evidence |
|---|---|---|
| Learn without labels | `ml/ssl.py`, `ml/vision/finetune.py:ssl_adapt` | `reports/training/self_supervised.json` (21 Dec): photos, frozen → self-supervised: unknown-test clustering NMI 0.882 → 0.887, unknown detection AUROC 0.844 → 0.859, known-species k-NN 0.888 → 0.889; sounds worse (k-NN 0.766 → 0.697), not used. Discovery clusters the frozen embeddings (the adapted block is not run at analysis time) |
| Cluster unfamiliar patterns | `ml/clustering.py`, `agents/discovery.py` | `reports/discovery/selection.json`: method chosen on unknown-validation species, then measured on 24 unseen unknown-test species: photos NMI 0.877, ARI 0.677 (449 photos); sounds NMI 0.839, ARI 0.728 (207 recordings). Live database after the 21 Dec refresh: 27 photo and 15 sound clusters. Test `test_clustering_recovers_blobs_and_keeps_ids` |
| Tell biology from artefacts | Environmental-noise rejection in clustering selection; per-cluster artefact flags | `selection.json` → `noise_rejection`: 0.735 of 98 environmental-noise clips kept out of the sound clusters (unknown-test set) |

## E. Open-set recognition

| Requirement | Implementation | Evidence |
|---|---|---|
| Recognise unknowns without forcing a known label | `ml/openset.py`, `ml/decision.py`, `pipelines/openset.py` | `reports/openset/openset.json`: image AUROC 0.847 (near-OOD 0.804, far-OOD 0.948), audio AUROC 0.817; test `test_novel_is_never_forced_into_known` |
| The four categories | `ml/decision.py:ModalityPolicy.decide`, `agents/reasoning.py:final_decision` | `openset.json` → `four_way_test`; tests in `test_algorithms.py` |
| Thresholds not tuned on test unknowns | Selection on unknown-validation species only | Test `test_policy_thresholds_were_fitted_on_validation` |

## F. Ecological intelligence and explainability

| Requirement | Implementation | Evidence |
|---|---|---|
| Distribution modelling | `ml/ecology.py`: LightGBM presence-only species distribution model, target-group background | `ecology.json` |
| Habitat evaluation | Suitability maps by month (`/api/ecology/suitability`), SHAP contributions | Map page |
| Confidence | Temperature scaling fitted on validation (photo T = 0.78, sound T = 1.33) is what the live system uses; Platt and isotonic scaling were compared but are not used live; conformal sets | `reports/calibration.json` (test): photo ECE 0.026 uncalibrated → 0.023 with temperature scaling (isotonic 0.022); sound 0.128 → 0.084 (Platt 0.073). The file's `selected` field is the lowest test ECE, a comparison label only; test `test_temperature_scaling_reduces_nll` |
| Explanations | See below | Test `test_narration_never_claims_new_species`; observation pages |
| Prioritisation | `agents/investigation.py`, weights in `configs/priority.json` (served by `/api/transparency`) | Test `test_priority_noise_is_zero_and_artefacts_penalised` |
| Habitat models for the species added to the photo model | `pipelines/extend.py:extend_ecology` (`extend-ecology`): same data query, features and spatial-block cross-validation as the original models; the 117 existing models are checked to give identical predictions | `ecology_extension.json`: 12 species added, mean spatial-block AUC 0.692 (tiger 0.900, Asian elephant 0.815); the two African elephants have no records in India and have no habitat model |
| Change over time and species seen together | `pipelines/trends.py` (`build-trends`): yearly and monthly reporting rates corrected for observer effort, Benjamini–Hochberg across species; effort-aware co-occurrence; shown on tab 7 | `reports/trends/trends.json`: 0 of 77 testable species rising or falling after correction (13 leaning, 6 with too few records); 293 co-occurring pairs; habitat links for 81 of 83 species |

**Explanations implementation:**
- Audio: occlusion on the Perch spatial grid.
- Images: attribution heatmap with a deletion test.
- Ecology: SHAP contributions.
- Narration: `agents/explain.py` builds it from model values only.

## 5. Dashboard and 6. Evaluation

| Requirement | Implementation | Evidence |
|---|---|---|
| Interactive dashboard | `apps/frontend`: 11 tabs served by the API (tabs 1–7 unchanged; 8 Live camera, 9 History, 10 Alerts, 11 Species info). Former tabs 8–12 removed from the UI, with their APIs kept | Headless-Chrome render of every tab with no console errors (2026-12-19), `make run` |
| Known-species accuracy | Top-1, top-5, macro-F1, balanced accuracy with group-bootstrap confidence intervals | `evaluation.json` → `confidence_intervals`: image top-1 0.902 (95% CI 0.875–0.925, 344 observer groups); audio 0.761 (0.610–0.859, 41 groups) |
| Unknown detection | AUROC, AUPR, FPR@95TPR, OSCR, unknown precision, recall and F1, near-OOD and far-OOD | `openset.json`: image AUROC 0.847, AUPR 0.673, FPR@95TPR 0.604, OSCR 0.791, unknown F1 0.642 |
| Multimodal integration | Same-event test pairs, every modality combination | `fusion.json` (n = 18 pairs: small, stated as such) |
| Noise resilience and uncertainty | SNR sweep, degradations, ECE and Brier score, risk-coverage | `evaluation.json`: sound top-1 0.681 at −5 dB SNR, 0.793 at 20 dB (clean 0.782), denoising +0.01 at −5 dB; `calibration.json`: ECE with the live temperature scaling, photos 0.026 → 0.023, sounds 0.128 → 0.084. Photo degradation sweep: 12 conditions measured on 21 Dec (see the image row) |
| Clustering quality | NMI, ARI, purity, coverage, stability | `selection.json` (unknown-test species): photos NMI 0.877, ARI 0.677, purity 0.706, coverage 1.0, stability 0.883; sounds NMI 0.839, ARI 0.728, purity 0.928, coverage 1.0, stability 0.648 |
| Functionality | API tests, end-to-end test on held-out data | `tests/` |
| Training data you can look at | `pipelines/dataset_report.py` (`dataset-report`) | `reports/datasets/training_data.csv` (14,314 photo and sound rows with split, licence and credit), `species_summary.csv`, `gallery.html` |
| Dashboard results come from the current models | `pipelines/discover.py:refresh_observations` (`refresh-demo`): removes records a model has since trained on, adds held-out records for added species, re-analyses stale results | `reports/discovery/refresh.json` (21 Dec): 549 records analysed with the current models, 0 failed; 4 removed, 2 relabelled, 48 added for the 16 added species; 7 earlier uploads and visits keep the result their users saw |

## Specification requirements (security and operations)

| Requirement | Implementation | Evidence |
|---|---|---|
| No secrets in Git | `.env` git-ignored, generated by `scripts/setup.py`; `.env.example` has no values | `.gitignore` |
| Authentication and authorisation | `api/security.py`: role keys | Test `test_writes_need_keys` |
| Rate limits | Token bucket | Test `test_rate_limiter` |
| Path safety | Resolve and check the parent directory | Test `test_path_traversal_blocked` |
| Sensitive locations | `db.public_coords` (0.2° grid) | Test `test_public_coordinates_generalise_sensitive` |
| People in images | Detector person and vehicle classes, then blur of the display copy; cut-offs in `configs/privacy.json` (people 0.6, vehicles blurred), chosen on 406 held-out photos | `reports/evaluation/privacy_blur.json`; tests `test_privacy_blur_changes_region_only`, `test_display_copy_blurs_people_and_vehicles_per_policy` |
| Checkpoint integrity | SHA-256 verified on load | Test `test_checkpoint_checksum_detects_tampering` |
| Model registry, promotion and rollback | `ml/registry.py`, learning gate | Tests `test_registry_promotion_rejection_and_rollback`, `test_learning_gate_blocks_promotion_and_rollback_works`; `/api/models`, `/api/training` |
| Drift monitoring | PSI with reference versus recent uploads | Test `test_psi_detects_shift` |
| Expert feedback and approval | `agents/learning.py:feedback`, `approve`; `POST /api/observations/{id}/feedback` (researcher), `POST /api/annotations/{id}/approve` (admin); every action audited | 6 tests in `tests/test_feedback.py`. A bug that made every submission fail was found and fixed on 20 Dec |
| No evaluation data in continuous-learning training | `agents/learning.py:training_annotations`: refuses held-out records, other non-upload records, and uploads whose photo is an exact (SHA-256) or near (perceptual hash within 4 bits) copy of a validation, test, unknown-species or cross-region photo | Test `test_training_gate_refuses_uploads_that_copy_evaluation_photos` |
| Controlled retraining with a gate, promotion and rollback | `POST /api/learning/retrain` (admin): challenger trained on approved annotations; gate on the unchanged test split; promotion refused on a failed gate | Scenario 9 on the live system (21 Dec): 4 approved reviews of new photos → challenger `v20261221-090900-cl`, test macro-F1 0.877 vs 0.883 → gate failed, promotion refused (HTTP 409), challenger marked rejected (`demo/continuous-learning/run.json` in the store). Live rollback of the habitat model and back (`diagnostics/final-check-20261221/rollback_demo.json`) |
| Access control | `api/security.py`: viewer, researcher and admin keys (SHA-256, constant-time); local single-user mode only for requests from this computer; off in Docker | Tests `test_writes_need_keys`, `test_local_full_access_is_only_for_this_computer`, `test_short_keys_are_reported_by_name_only`; live check `diagnostics/final-check-20261221/access_check.json` |
| Container build | `infrastructure/docker/Dockerfile` (copies the species facts and limitations list the API reads), `.dockerignore` (keeps `.env` out of the image) | Built and run on 21 Dec (Docker 29.1.3, WSL 2): 2.8 GB image; container healthy, all 7 model parts loaded in about 50 s, 2.6 GB memory; read endpoints and dashboard 200; admin-only request 403 without a key, 200 with the admin key; upload without a key 403 (`diagnostics/final-check-20261221/docker_check.txt`) |
| Health checks before claiming "running" | `pipelines/serve.py:run` waits for `/api/health` | `make run` output |

## UI update (2026-12-19): Live camera, video upload, History, Alerts, Species info, behaviour slot

| Requirement | Implementation | Evidence |
|---|---|---|
| Keep tabs 1–7; remove 8–12 from the UI without removing APIs or data | `js/app.js` NAV; unused page code removed; backend unchanged | Full pytest suite passes |
| Model behaviour unchanged | `agents/orchestrator.py`: the inline audio and image decision code moved into `audio_decision` and `image_decision`, unchanged (same thresholds, novelty and taxonomy calls); `analyze()` calls them | Existing tests pass; end-to-end analysis test |
| Shared `analyzeMedia()`, no duplicated inference | `services/media.py:analyze_media` (frame, image, audio, combine), used by live frames and video processing | Tests `test_upload_flow_without_models`, `test_frame_with_models` |
| Video → frames analysed as photos; audio track for the sound model; original untouched | `services/extract.py`: sampling, blur, dark and near-duplicate filters, ≤ 12 frames, 32 kHz mono WAV | Tests `test_frame_selection`, `test_probe_and_audio`, SHA-256 check in `test_upload_flow_without_models` |
| Steps with statuses and retry | `services/visits.py:process_visit`; `POST /api/visits/{id}/retry` | Test `test_live_visit_rename_and_retry` |
| Missing-data messages, never a forced species | `services/visits.py`, `services/media.py` | Tests `test_upload_without_audio_and_dark`, `test_frame_with_models` |
| Live camera: continuous detection, visits, absence timeout, recording | `js/live.js` (global engine), `POST /api/live/frame`, `/api/visits/live/start`, `/live/update`, `/live/finish` | Headless Chrome with a fake camera: permission, connection and "Not available" states |
| History folders `<Species>_<date_time>`, persistent, search/sort/filter/download/delete | `services/visits.py`, `GET /api/visits`, `/download`, `DELETE` | Tests `test_live_visit_rename_and_retry`, `test_api_auth_and_upload` |
| Alerts: one per visit, newest first, unread count, ack | `services/alerts.py`, `js/alarm.js`, `js/pages-alerts.js` | Tests `test_alert_once_per_visit`, `test_api_live_start_raises_alert` |
| Species info from the models' labels, sourced facts only | `services/species_info.py`, `data/species_info.json`, overrides with sources | `data/species_info.json`: 92 species |
| Behaviour slot returns "not_connected" until attached; never blocks | `services/behaviour.py` (timeout, validation) | Test `test_behaviour_slot` |
| Privacy of recordings | Raw recordings, frames and audio for researchers only (header or signed one-hour link); blurred screenshots | Test `test_api_auth_and_upload` (403 without a key, 206 range requests with one) |
