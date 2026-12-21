# Progress log

Times are IST (UTC+5:30) on 19 Dec 2026 unless noted. Each entry records what was verified, not just what was written.

| Time | Milestone | Verification |
|---|---|---|
| 13:30 | Kick-off; brief (PS2) analysed; fresh repository `echoes-beyond-the-canopy` started for the event | — |
| 18:25–18:32 | Species selection from iNaturalist counts: 45 photo-known species (Western Ghats), 30 sound-known species (peninsular India), 67 known in total; unknown photo species 15 + 15 and unknown sound species 10 + 10 (validation + test) | `raw/inat/selection.json` |
| 18:32–20:00 | Acquisition of iNaturalist, ESC-50, WorldClim, elevation, occurrences, GBIF taxonomy, GBIF eBird, Caltech Camera Traps and Open-Meteo weather | See below |
| 19:57–20:19 | Ecology: 117 presence-only species distribution models | Mean spatial-block CV AUC 0.736; independent eBird test mean AUC 0.742; 1.1 % of genuine eBird records flagged unusual (`reports/training/ecology.json`) |
| 20:00–20:26 | Perch 2 embeddings of every recording | 1,585 recordings, 4,171 windows; ESC-50 720/720 clips |
| 20:00– | BioCLIP 2 token cache of every photo | Running (about 0.95 s per photo) |
| 20:14 | Agents, orchestrator, API (43 endpoints), job queue | API smoke test on a scratch database: health 200, read endpoints 200, anonymous write 403, spoofed file 422, path traversal 404 |
| 20:30 | Dashboard (12 pages), evaluation, serve and docs pipelines | `node --check` on all JS; imports OK |
| 20:34–21:10 | Camera-trap stage (608 CCT frames, 85 locations; whole locations split 60/20/20) | Detector threshold 0.2 fitted on validation locations; test AP@0.5 0.462 (day 0.584, night/IR 0.341); empty-frame model test AUROC 0.722 (detector alone 0.706, n = 112): 69.6 % of empty frames flagged as noise, 67.4 % of animal frames kept (`reports/training/camera_traps.json`) |
| 20:35 | Test suite | 41 passed, 5 skipped (need trained models) |
| 20:41 | `make setup` (no download) | Weights verified by SHA-256, database migrated, `.env` keys generated |
| 20:42 | `data-validate` | 8,753 photos and 1,585 sound files decoded OK; inventory written |

**Acquisition results** (from `raw/acquisition_log.json`, all 9 steps `ok`):
- iNaturalist: 10,338 media files.
- ESC-50: 720 clips in 34 classes.
- Occurrences: 130,571 rows.
- GBIF eBird: 12,900 records of 86 species.
- Camera traps: 608 frames from 85 locations.
- WorldClim: 19 rasters.
- Weather: 1,503 calls.

| 20:54–21:36 | Trial run of the training chain on partial embeddings (smoke profile, isolated scratch store; numbers discarded) | preprocess, create-splits, train-audio, train-vision ran without errors; stopped during fit-open-set because system memory was low |

| 21:36–23:39 | Training chain on the full data (hackathon profile): preprocess, create-splits, train-audio, train-vision, fit-open-set, calibrate | Sound species test top-1 0.761, macro-F1 0.733 (188 recordings, 22:54). Photo model: six heads compared on validation; last-block fine-tune trained (3 epochs, 24 min, validation macro-F1 0.949) and not selected; frozen head test top-1 0.897 on 659 photos (23:20). Open-set image test AUROC 0.820, audio 0.817 (23:34). Calibration (23:38) |
| 23:39–23:49 | Self-supervised training | Sound part finished (k-NN on known test species 0.766 frozen → 0.665 self-supervised, so frozen kept); the photo part stopped after its first epoch with no error and no report (process stopped from outside); re-run on 21 Dec, see below |

## 20 Dec 2026

| Time | Milestone | Verification |
|---|---|---|
| 00:10–01:06 | `seed`: 505 held-out records (426 iNaturalist, 39 ESC-50, 40 camera-trap) analysed by the full agent pipeline so the dashboard shows real results | 505 analysed, 0 failed (3,334 s) |
| morning | The user's elephant test video returned no species: the 67-class photo model had no elephant class (diagnosis in `diagnostics/phase1-elephant/` of the store) | — |
| 07:08–08:05 | Species extension approved by the user: 16 species (three elephants, leopard, tiger, sloth bear, wild boar, sambar, five snakes, dog, cat, cattle). `extend-data` (3,162 licensed photos), `extend-splits` (no group in two splits; 29 + 29 sambar rows moved out of the unknown sets) | Split audits in `data/manifests/splits.json` |
| 08:05 | `extend-vision`: head warm-started from the 67-class model, 83 classes | Test top-1 0.902 on 1,261 photos; existing classes 0.892 (was 0.897), added classes 0.912. Promoted to champion `v20261220-080520`; previous model kept for rollback |
| 08:43–09:02 | Open-set policy refit (`v20261220-081638`), calibration, fusion trained (`v20261220-085529`) | Open-set image test AUROC 0.847; fusion on 18 same-event test pairs: reliability fusion 100% (image only 44%, audio only 83%) |
| 09:15–09:44 | `compare-vision`, `eval-scenes` (old vs new model on held-out photos and camera-trap scenes) | `reports/evaluation/vision_comparison.json`, `scenes_*.json` |
| 10:33 | Demo freeze: fusion activated with the user's approval; demo examples recorded with their real results | `docs/DEMO_SAMPLES.md` |
| 20:56 | Finishing work started; backup of code, database and registry in `backups/pre-finish-20261220-2056/` of the store | — |
| 21:04–21:49 | `evaluate`: confidence intervals and the audio noise sweep with the current models | Image top-1 0.902 (95% CI 0.875–0.925); audio 0.761 (0.610–0.859); audio at −5 dB 0.681, after denoising 0.691 (`evaluation.json`) |
| 21:30–21:39 | `build-trends` (new): yearly and monthly reporting rates for the 83 species, effort-corrected, Benjamini–Hochberg across species; habitat links; effort-aware co-occurrence | 0 species rising or falling after correction (13 leaning, minimum q 0.113); 293 species pairs found together more often than chance (`reports/trends/trends.json`) |
| 21:35 | `dataset-report` (new): readable training data | 14,314 media rows, 131 species, `gallery.html` (`reports/datasets/`) |
| evening | Bug fixed: every expert-feedback submission failed with `TypeError` (`audit()` got `action` twice) | 5 new tests in `tests/test_feedback.py` pass (feedback roles and validation, admin approval, training gate reasons, registry promote/reject/rollback, gate blocks a failed challenger) |
| 21:50 | Evaluation and habitat jobs stopped by the system for low memory overnight | Completed sections were already saved |

## 21 Dec 2026

| Time | Milestone | Verification |
|---|---|---|
| 06:45 | Privacy cut-offs measured on 406 held-out wildlife photos; `configs/privacy.json` written (people 0.6, vehicles blurred) | `reports/evaluation/privacy_blur.json`; test `test_display_copy_blurs_people_and_vehicles_per_policy` passes |
| 06:57–07:03 | `extend-ecology` (new): habitat models for the added species (the first attempt hung inside LightGBM and was stopped; re-run single-threaded) | 12 species added, mean spatial-block AUC 0.692 (tiger 0.900, Asian elephant 0.815); African elephants skipped (no records in India); the 117 existing species unchanged; champion `v20261221-070308`, previous kept |
| 07:04 | `build-trends` re-run with the extended habitat models | Habitat links for 81 of 83 species |
| 07:04–07:07 | `discover-patterns`: clustering method and settings chosen on unknown-validation species only, then measured once on the 24 unknown-test species | Photos: agglomerative (threshold 0.3), test NMI 0.877, ARI 0.677. Sounds: k-means (k = 15), test NMI 0.839, noise rejection 0.735. Live database: 29 photo and 15 sound clusters (`reports/discovery/selection.json`) |
| to 07:30 | `evaluate --only image` (photo degradation sweep) stopped by the system for low memory at 07:30, after four of twelve conditions (blur 2: top-1 0.785, blur 6: 0.460, dark 0.35: 0.815, dark 0.15: 0.495; clean 0.900; this row first said three, corrected from the log). These were only in the log, so the evaluation now saves each condition as it finishes and a re-run continues from there | Log lines in `logs/echoes.log` of the store |
| 07:13 | Training-leakage guard: an approved correction on an uploaded photo that is an exact (SHA-256) or near (perceptual hash within 4 bits) copy of a validation, test, unknown-species or cross-region photo is refused, with the reason shown. Needed because the demo uploads are copies of test photos | New test `test_training_gate_refuses_uploads_that_copy_evaluation_photos`; all 6 feedback tests pass |
| 07:25 | Four photos downloaded for the retraining demonstration: research-grade, openly licensed iNaturalist records of known species that are not in the dataset, from observers with no record in any evaluation split; none is a copy of an evaluation photo (nearest perceptual-hash distance 16 bits) | `demo/continuous-learning/manifest.json` in the store (credit and licence per photo) |
| 07:32 | Backup of the database and registry (`backups/pre-refresh-20261221-0725/`), then `refresh-demo` started: 4 records removed (their photos are now training or validation photos of the extended model), 2 relabelled, 48 test records added for the 16 added species, 499 stale results re-analysed with the current models | `reports/discovery/refresh.json` when finished |
| 07:45 | A challenger whose promotion is refused by its gate is now marked `rejected` in the registry (it was only refused before); admins can also reject a challenger (`POST /api/models/vision-species/reject`); a rejected challenger cannot be promoted later | New test `test_failed_gate_is_recorded_as_rejected_and_admin_can_reject` passes |
| 07:45 | Docs corrected: they quoted calibration errors of methods that are only compared (isotonic 0.022, Platt 0.073). The live system uses temperature scaling: test ECE 0.026 → 0.023 (photos), 0.128 → 0.084 (sounds) | `REQUIREMENTS_TRACEABILITY.md`, results-page generator |
| 07:32–09:01 | `refresh-demo` finished: 549 records analysed with the current models in 5,260 s, 0 failed; 4 removed, 2 relabelled to known-species test records, 48 added for the 16 added species. Discovery rebuilt on the live database: 27 photo and 15 sound clusters. 7 uploads and live visits made before the 83-species model keep the result their users saw | `reports/discovery/refresh.json` in the store |
| 09:02 | `benchmark` on this laptop: photo model 0.70 s per photo (95th percentile 2.07 s), detector 0.21 s, sound model 0.94 s per 40 s of audio; whole analysis of one record 6.7 s median, 30.6 s at the 95th percentile (1,114 runs from the agent traces); 3.2 GB with all models loaded | `reports/evaluation/benchmark.json` |
| 09:03 | Live server started: warm-up loaded all 7 model parts with no errors | `/api/ready` |
| 09:04 | The 7 documented demo records re-run through the upload API: same decision, species and confidence for all 7 (row 6 is still the known wrong result) | `diagnostics/final-check-20261221/demo_rehearsal.json` in the store |
| 09:07–09:09 | Scenario 9 (controlled retraining) on the live server: 4 new photos uploaded and analysed (all 4 named correctly), each confirmed by a researcher and approved by an admin; challenger `v20261221-090900-cl` trained on them. Test macro-F1 0.877 vs 0.883 for the champion (−0.007; the gate allows −0.005), so the gate failed; the promotion attempt was refused (HTTP 409) and the challenger is marked rejected. Champion unchanged | `demo/continuous-learning/run.json`, `diagnostics/final-check-20261221/scenario9.out`; backup `backups/pre-scenario9-20261221-0907/` |
| 09:10–09:11 | Rollback on the live server, habitat model: rolled back to the 117-species version (a tiger habitat request is then refused: no model for that species) and forward again (served again). The check also exposed an access fault: a request with the researcher key was allowed to roll back, because the local single-user mode added on 20 Dec gave every request admin rights. The habitat champion was restored to `v20261221-070308` and verified | `diagnostics/final-check-20261221/rollback_demo.json` |
| 09:12–09:18 | Access fix: full access without a key now applies only to requests from this computer; requests from any other address need a valid key and get its role; the Docker image and docker-compose switch the local mode off. The researcher key in `.env` is 8 characters, below the 16-character minimum, so the server ignores it; the server now logs the variable's name (never the key) at start-up. Keys were not changed | Tests `test_local_full_access_is_only_for_this_computer`, `test_short_keys_are_reported_by_name_only`; all 13 API tests pass |
| 09:14–09:16 | Restart persistence: row counts of all 24 database tables identical before and after `make stop` / `make run` (624 observations, 4 annotations, 60 audit rows) | `diagnostics/final-check-20261221/counts_before_restart.json`, `counts_after_restart.json` |
| 09:19–09:20 | All 11 dashboard tabs rendered in headless Chrome against the live API: no error states, no script errors | `diagnostics/final-check-20261221/browser/` (screenshots and `browser_results.json`) |
| 09:20–09:25 | `train-self-supervised` stopped by the system for low memory in its photo part (after the sound part); nothing registered, no report written; folder `ssl/v20261221-092052` holds only `audio_ssl.pt` | Log |
| 13:08–13:28 | `train-self-supervised` re-run alone: 1,157 s. Sound adapter worse than frozen Perch 2 on every measure (k-NN 0.766 → 0.697), not used. Photo last-block adaptation slightly better (unknown-validation clustering NMI 0.898 → 0.919; unknown-test 0.882 → 0.887; unknown detection AUROC 0.844 → 0.859; known k-NN 0.888 → 0.889). Discovery keeps clustering the frozen embeddings: the adapted block is not run at analysis time. Report wording fixed so future runs say this (`discovery_uses`) | `reports/training/self_supervised.json`, `ssl/v20261221-130853` |
| 13:33–13:35 | Full test suite: 75 passed, 0 failed, 0 skipped in 109 s (6 tests load the trained models) | `logs/pytest-20261221.out` in the store |
| 13:40–14:02 | Docker 29.1.3 installed inside WSL 2 Ubuntu; image built from `infrastructure/docker/Dockerfile` (CPU-only PyTorch picked from the CPU index; 2.8 GB) | `/root/docker-build.log` in WSL |
| 14:03–14:05 | First container check: healthy, models loaded, dashboard and data served, admin-only request refused without a key, but requests with a key failed: `.env` has Windows line endings and `docker run --env-file` kept the carriage return | `diagnostics/final-check-20261221/` |
| 14:06–14:09 | Keys are now trimmed when read (new test; 14 of 14 API tests pass). Rebuilt and re-checked with the unchanged `.env`: health 200, ready with all 7 model parts in about 50 s, 624 records read, admin-only request 403 without a key and 200 with the admin key, the 8-character researcher key 401, upload without a key 403, container healthy, 2.6 GB. Container removed, Docker stopped, WSL shut down | `diagnostics/final-check-20261221/docker_check.txt` |
| 14:10 | `evaluate --only image` (photo degradation sweep) started again, alone | |
| 14:10–15:13 | Photo degradation sweep complete: 12 conditions on 200 held-out test photos in 3,815 s (clean top-1 0.900; heaviest blur 0.460, darkest 0.495, simulated infrared 0.730 / 0.645, block over 25% of the photo 0.555, 10% resolution 0.455, strong pixel noise 0.705). The four conditions measured this morning gave the same numbers again | `reports/evaluation/evaluation.json` → `image_degradation` |
| 15:14–15:20 | `registry-docs` re-run (generated pages backed up first to `backups/pre-registry-docs-20261221-1520/`). Generator fixes: an empty entry in the degradation line, empty self-supervised metrics in the model registry; new self-supervised section on the results page | `docs/MODEL_REGISTRY.md`, `DATASET_REGISTRY.md`, `EXPERIMENT_RESULTS.md` |
| 15:18–15:20 | Final full test suite: 76 passed, 0 failed, 0 skipped in 135 s | `logs/pytest-20261221b.out` in the store |
