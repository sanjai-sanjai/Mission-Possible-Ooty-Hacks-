# ECHOES completion report

State on 21 Dec 2026, written against sections 35–37 of the implementation specification. Every number below was
read from a report file written by a real run (path given) or from a test run. Nothing is estimated unless it says so,
and failures are listed next to successes.

Final state: 21 Dec 2026, 15:25. Every run this report depends on has finished; nothing in it is pending.
Update 22 Dec 2026: per-animal numbering and counts were added and MegaDetector V6 replaced the COCO detector for
animals (section 16). Rows that changed say so; everything else is as of 21 Dec.

**Timeline:**
- 19 Dec: Platform built, data acquired and models trained.
- 20 Dec (morning): Diagnosed the elephant-video failure and extended the photo model to 83 species.
- 20–21 Dec: Finishing work completed in this report.
- 22 Dec: Animal numbering and counts; MegaDetector V6 for animals (section 16).

## 1. Summary

| | Count | Items |
|---|---|---|
| Acceptance criteria verified | 25 of 25 | Section 2: each has a report file, a passing test or a live check |
| Partly done or weak | 13 | Section 3: works, but with a measured weakness or a missing part |
| Not done or blocked | 5 | Section 4: cloud deployment (not approved), Nilgiris field data, expert review of clusters, population trends, full-backbone fine-tuning |

All 25 criteria having evidence does not mean every part works well: the 13 weaknesses in section 3 are part of the
result, together with the limitations list in section 15.

## 2. Acceptance criteria (section 35)

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Legally acquired datasets are registered | Verified | `docs/DATASET_REGISTRY.md`: 9 acquisition steps `ok`; licence and attribution per record; ND licences excluded |
| 2 | Dataset cleaning and missing-value handling run | Verified | `processed/preprocessing_report.json`: 13,376 → 13,201 records after merging; 75 exact duplicates removed; 40 near-duplicate photo pairs forced into one split; imputers compared on masked validation values (`imputation_report.json`) |
| 3 | Splits reproducible and leakage-audited | Verified | `data/manifests/splits.json`: frozen, SHA-256 per split; 0 observer groups in more than one split; 2 near-duplicate clusters cross splits in the base split (reported, not hidden); extension audit 0 |
| 4 | Real acoustic models perform inference | Verified | Perch 2 + trained heads; 188 test recordings scored (`reports/training/audio.json`); live demo rows 3, 4, 6, 7 |
| 5 | Real visual models perform inference | Verified | BioCLIP 2 + trained head, 1,261 test photos (`vision_extension.json`); live demo rows 1, 2, 5 |
| 6 | Ecological reasoning uses genuine ecological data | Verified | 140,801 iNaturalist occurrence rows, WorldClim 2.1, independent eBird test (`reports/training/ecology.json`, `ecology_extension.json`) |
| 7 | Training or fine-tuning actually executed | Verified | Heads trained for photos, sounds, activity, environment; last-block fine-tune trained (not selected); species extension; habitat models; fusion; open-set policy |
| 8 | Checkpoints saved and loadable | Verified | `checkpoints/<model>/<version>/`; SHA-256 checked on load (test `test_checkpoint_checksum_detects_tampering`) |
| 9 | Multimodal analysis handles missing inputs | Verified | Tests `test_missing_model_degrades_gracefully`, `test_agent_failure_and_timeout_are_isolated`; photo-only and sound-only demo rows |
| 10 | Conflicting evidence handled explicitly | Verified | `ml/fusion.py:conflict`; test `test_reliability_fusion_single_modality_and_conflict` |
| 11 | Unknown observations can be rejected from known classes | Verified | `reports/openset/openset.json`: image AUROC 0.847, audio 0.817; test `test_novel_is_never_forced_into_known` |
| 12 | Environmental noise distinguished from biology | Verified | Sound activity test AUROC 0.987; 90.8% of pure ESC-50 noise clips flagged non-biological (`evaluation.json`); demo row 4 |
| 13 | Unfamiliar observations can be clustered | Verified | `reports/discovery/selection.json`: photo NMI 0.877, sound NMI 0.839 on species never used for any choice; live database after the 21 Dec refresh: 27 photo and 15 sound clusters (`reports/discovery/refresh.json`) |
| 14 | Self-supervised learning implemented and evaluated | Verified | `reports/training/self_supervised.json` (`ssl/v20261221-130853`, 21 Dec): trained without species labels on training-split data only, then compared with the frozen representations on known test species, unseen unknown species and unknown detection (section 11). Sound: worse, not used. Photos: slightly better, measured but not adopted by discovery (section 3) |
| 15 | Confidence from models and calibration | Verified | `reports/calibration.json` (test): live temperature scaling lowers ECE from 0.026 to 0.023 (photos) and from 0.128 to 0.084 (sounds); Platt and isotonic were compared and are not used live |
| 16 | Explanations come from real model evidence | Verified | Occlusion (sound), attribution with deletion test (photo), SHAP (ecology); test `test_narration_never_claims_new_species` |
| 17 | Investigation priorities computed from real observations | Verified | `agents/investigation.py`, weights in `configs/priority.json`; test `test_priority_noise_is_zero_and_artefacts_penalised` |
| 18 | Dashboard pages use functional APIs | Verified | All 11 tabs rendered in headless Chrome against the live API on 21 Dec (09:19): no error states, no script errors; screenshots and `browser_results.json` in `diagnostics/final-check-20261221/browser/`. Every figure comes from an API endpoint (`tests/test_api.py::test_read_endpoints`) |
| 19 | Database records persist across restarts | Verified | Row counts of all 24 tables identical before and after `make stop` / `make run` on 21 Dec (624 observations, 4 annotations, 60 audit rows): `counts_before_restart.json`, `counts_after_restart.json` |
| 20 | Expert feedback is stored | Verified | A bug made every feedback submission fail (fixed 20 Dec); 7 tests in `tests/test_feedback.py`; 4 reviews stored and approved on the live server in scenario 9, still there after a restart |
| 21 | Controlled retraining and rollback functional | Verified | Scenario 9 on the live server (21 Dec, 09:07–09:09): 4 approved reviews → challenger `v20261221-090900-cl`; test macro-F1 0.877 vs 0.883 (gate allows −0.005) → gate failed, promotion refused (HTTP 409), challenger marked rejected (`demo/continuous-learning/run.json`). Live rollback of the habitat model and back (`rollback_demo.json`); tests in `tests/test_feedback.py` |
| 22 | Evaluation metrics from actual experiments | Verified | `reports/evaluation/evaluation.json`, `openset.json`, `calibration.json`, `fusion.json`, `selection.json` |
| 23 | End-to-end tests executed | Verified | 76 of 76 tests pass, none skipped (21 Dec, 135 s), including 6 that load the trained models; live end-to-end runs on 21 Dec: 7 demo records through the upload API (all as recorded), scenario 9, rollback, restart persistence, all 11 tabs in a browser (section 13) |
| 24 | Deployment instructions reproducible | Verified | Native: `make run` / `make stop` run many times on 21 Dec, with health and readiness checks. Docker: the image built from the README instructions and the container passed health, data and access checks on 21 Dec (section 14). `docker-compose.yml` was not run |
| 25 | Official requirements traceable | Verified | `docs/REQUIREMENTS_TRACEABILITY.md` |

## 3. Partly done

| Item | What works | What is missing or weak |
|---|---|---|
| Self-supervised learning | Trained and evaluated on 21 Dec in 19 minutes: sound adapter, photo last-block adaptation, image–sound projections | Sound: worse than the frozen representation on every measure, so not used. Photos: better on unknown-validation clustering (NMI 0.919 vs 0.898) and by less on unknown-test (0.887 vs 0.882). Discovery still clusters the frozen embeddings: using the adapted block would mean running it on every upload at analysis time and rebuilding stored records, which was not built. Image–sound retrieval is weak (right species first for 30.5% of 118 held-out pairs) |
| Photos in poor conditions | Measured on 200 held-out test photos under 12 synthetic degradations (section 11): as a photo gets worse the system mostly answers *ambiguous* instead of naming a species | Accuracy falls to 0.46–0.56 under heavy blur, very low light, 10% resolution or a block hiding a quarter of the photo. Some degraded photos of known species are flagged unfamiliar instead (up to 33% under simulated infrared, against 22.5% clean). The degradations are synthetic, applied to real photos; no real night or rain photos with labels were available |
| Fusion | Trained, deployed and evaluated | Only 18 same-event test pairs exist (photo and sound of one event). With habitat added it scores 94.4%, not 100% |
| Camera traps | Detector (MegaDetector V6 since 22 Dec) and empty-frame model run on real camera-trap frames | Telling empty night frames from animal frames is weak (AUROC 0.583). Frames come from the USA (Caltech), not the Nilgiris, and MegaDetector may have been trained on them |
| Conformal species sets | Computed for every photo | Coverage 0.849 at a 90% target on test, below target |
| Privacy blur | Detected people and vehicles are blurred in the display copy; raw files are researcher-only | How many people the detector misses was not measured; primates score 0.53–0.56, just below the 0.6 people cut-off |
| Access control | Roles are enforced for every request from another computer and inside Docker (3 new tests, and the container check in section 14). On 21 Dec the live rollback check showed that the local single-user mode added on 20 Dec gave every request admin rights, even from other computers; fixed the same morning | On this laptop every program gets full access without a key (single-user mode, the default; `ECHOES_OPEN_ACCESS=0` turns it off). The researcher key in `.env` is 8 characters, below the 16-character minimum, so the server ignores it and only the admin key works from other computers |
| Dangerous-species alert | Evaluated: recall 0.958, false alarms 1.2% (known) and 6.7% (unknown species) | Not deployed: switching it on is the owner's decision |
| Behaviour recognition | Slot in the API and UI; returns "not_connected" and never blocks | No behaviour model is attached |
| Stored results for user uploads | New uploads use the current models | 7 uploads and live visits made before the 83-species model keep their original result (`refresh.json`); re-analysing them would overwrite what users saw. All 549 dataset demo records were re-analysed with the current models on 21 Dec, 0 failed |
| Sound coverage | 30 species | Most of the 83 photo species have no sound model |
| Overlapping calls | Measured on 194 synthetic two-species mixtures | Both species found in only 36.1%; no real overlapping recordings with both species labelled |
| Orphan folders | — | `checkpoints/ssl/v20261219-233841/` and `checkpoints/ssl/v20261221-092052/` hold only `audio_ssl.pt` from runs the system stopped for low memory (19 Dec night, 21 Dec morning). They are not in the registry and nothing loads them |

## 4. Not done or blocked

| Item | Why |
|---|---|
| Cloud deployment | Paid infrastructure needs the owner's explicit approval (section 30); none was given, so the system runs locally |
| Nilgiris camera-trap or acoustic-monitor data | No openly licensed set from the region was found; iNaturalist records and Caltech Camera Traps are used instead |
| Expert review of unfamiliar clusters | No taxonomist reviewed them. An unfamiliar cluster is a lead for review, never a new species |
| Population trends | Only citizen-science reporting rates exist; they track how often a species is reported, not how many animals there are |
| Full-backbone fine-tuning | No GPU. Only the last block was fine-tuned, and it did not beat the frozen backbone on validation |

## 5. Datasets acquired

| Source | What | Licence |
|---|---|---|
| iNaturalist (research grade, Western Ghats and peninsular India) | 10,338 media files (8,753 photos and 1,585 sounds validated), 117 species; plus 3,162 photos for the 16 added species | Per record CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA |
| iNaturalist occurrences | 130,571 rows (115,571 presences of 211 taxa, 15,000 background), plus 10,230 presences for the added species | Per record CC |
| ESC-50 | 720 environmental sound clips, 34 classes | CC BY-NC 3.0 |
| Caltech Camera Traps (subset) | 608 frames, 85 camera locations | CDLA-Permissive-1.0 |
| GBIF eBird | 12,900 records of 86 species (independent ecology test) | CC BY 4.0 |
| WorldClim 2.1 | 19 bioclimatic rasters at 10 arc-minutes, elevation at 2.5 arc-minutes | Free for research with citation |
| Open-Meteo | 1,503 historical weather values | CC BY 4.0 |
| GBIF backbone | 117 taxonomy matches | CC BY 4.0 |

Long recordings were capped at download: 718 iNaturalist media files were kept as a decodable first part, not the
whole file (`DATASET_REGISTRY.md`, acquisition step `inat`). No record was invented or duplicated to raise counts.

Pretrained weights: BioCLIP 2 (MIT), Perch 2 ONNX conversion (Apache 2.0), torchvision Faster R-CNN MobileNetV3 COCO
(BSD-3), MegaDetector V6 MDV6-apa-rtdetr-c (Apache-2.0, added 22 Dec). Readable listing of every training photo and sound: `reports/datasets/training_data.csv` and `gallery.html`.

## 6. Training observations

From `data/manifests/splits.json` (current, after the 2026-12-20 extension):

| Split | Observations | Photos | Recordings |
|---|---|---|---|
| Train | 8,094 | 7,620 | 666 |
| Validation | 1,391 | 1,128 | 307 |
| Test | 1,431 | 1,261 | 188 |
| Cross-region test | 510 | 510 | — |
| Unknown-species validation | 623 | 445 | 205 |
| Unknown-species test | 627 | 449 | 207 |

ESC-50: 432 train, 144 validation, 144 test clips. Habitat models: 60,202 points after spatial thinning.

## 7. Species coverage

- Photo model: 83 species (67 original + 16 added on 2026-12-20).
- Sound model: 30 species.
- Habitat models: 129 species (117 original + 12 added on 2026-12-21; the two African elephants have no records in India).
- Unknown-species sets: 24 validation and 24 test species, never trained on.

## 8. Model architectures

| Model | Architecture | Champion |
|---|---|---|
| Photo species | BioCLIP 2 ViT-L/14 (frozen) + linear head, cross-entropy with class-balanced sampler, temperature 0.78 | `vision-species/v20261220-080520` |
| Sound species | Perch 2 (ONNX, frozen) 5 s windows + multiple-instance head (log-sum-exp pooling) | `audio-species/v20261219-224603` |
| Sound activity, environment, quality | Heads on Perch 2 embeddings | `audio-*/v20261219-224603` |
| Detector | Animals: MegaDetector V6 MDV6-apa-rtdetr-c (RT-DETRv2, ONNX), since 22 Dec. People and vehicles: Faster R-CNN MobileNetV3 (COCO) together with MegaDetector | Zenodo 15398270; torchvision weights |
| Empty-frame model | Logistic model on BioCLIP embedding + detector score | `vision-activity/v20261222-092740` (22 Dec; was `v20261219-203314`) |
| Unknown-species policy | Prototype + k-NN novelty scores, thresholds fitted on unknown-validation species | `novelty/v20261220-081638` |
| Fusion | Coverage-aware reliability fusion with ecological prior | `fusion/v20261220-085529` |
| Habitat | One LightGBM presence-vs-background model per species | `ecology/v20261221-070308` |
| Self-supervised | Sound: contrastive adapter on frozen Perch 2 windows (two windows of one recording are a positive pair). Photos: contrastive adaptation of BioCLIP 2's last block on cached tokens (two masked-token views of one photo), 4,000 training photos, 1 epoch. Cross-modal: image–sound projections from 192 same-event and 666 species-level training pairs | `ssl/v20261221-130853` (evaluation only; nothing in the analysis path loads it) |

## 9. Training duration

| Stage | Duration | Source |
|---|---|---|
| Photo embedding (BioCLIP token cache) | about 2 h | `PROGRESS.md` |
| Sound embedding (Perch 2) | 26 min | `PROGRESS.md` |
| train-audio | 473 s | `audio.json` |
| train-vision (incl. 24 min last-block fine-tune) | 1,553 s | `vision.json` |
| extend-vision | 32 s | `vision_extension.json` |
| train-ecology | 1,317 s | `ecology.json` |
| extend-ecology | 358 s | `ecology_extension.json` |
| Camera-trap stage | 2,184 s | `camera_traps.json` |
| fit-open-set | 2,283 s | `openset.json` |
| train-fusion | 387 s | `fusion.json` |
| train-self-supervised | 1,157 s (photo adaptation 721 s on 4,000 photos, sound adapter 9 s) | `self_supervised.json` |

## 10. Hardware

Intel Core i5-12450HX (8 cores, 12 threads), 15.7 GB RAM, no GPU, Windows 11, PyTorch 2.14.1 CPU build. All training
and inference ran on this laptop.

## 11. Evaluation metrics (test data, never used for any choice)

Test splits are grouped by observer, so no photographer or recordist appears in both training and test. Confidence
intervals resample whole observer groups.

**Photo species model** (`vision_extension.json`, `evaluation.json`)

| Measure | Value |
|---|---|
| Test photos | 1,261 photos from 344 observer groups, 83 species |
| Top-1 accuracy | 0.902 (95% CI 0.875–0.925) |
| Top-5 accuracy | 0.976 |
| Macro-F1 | 0.883 (95% CI 0.831–0.904) |
| Balanced accuracy | 0.891 |
| 67 original species (659 photos) | 0.892 with the 83-class model; 0.897 with the old 67-class model |
| 16 added species (602 photos) | 0.912 |
| Cross-region test (510 photos from India outside the Western Ghats, species the model knows) | 0.945; 17.5% of these known-species photos flagged as unfamiliar |
| Taxonomy levels | Genus 0.917, family 0.905, order 0.953 |
| Conformal sets at a 90% target | Coverage 0.849, below target; 12.5% of sets empty (treated as "no confident species") |

**Sound species model** (`audio.json`, `evaluation.json`)

| Measure | Value |
|---|---|
| Test recordings | 188 recordings from 41 observer groups, 30 species |
| Top-1 accuracy | 0.761 (95% CI 0.610–0.859) |
| Top-5 accuracy | 0.936 |
| Macro-F1 | 0.733 (95% CI 0.467–0.782) |
| Mean average precision | 0.792 |

**Unknown species** (`openset.json`): 449 unknown-test photos and 207 unknown-test recordings, from 24 species never trained on.

| Measure | Photos | Sounds |
|---|---|---|
| AUROC | 0.847 (validation 0.936: the test value is the one to quote) | 0.817 |
| AUPR | 0.673 | 0.807 |
| FPR at 95% TPR | 0.604 | 0.710 |
| OSCR | 0.791 | 0.674 |
| Unknown F1 | 0.642 | 0.717 |
| Near / far unknowns AUROC | 0.804 / 0.948 | 0.831 / 0.803 |
| Known observations wrongly held back | 24.1% | 21.3% |
| Accuracy of accepted known observations | 0.971 | 0.851 |
| Unknowns given a known name (open set) | 20.7% | 31.9% |
| Unknowns given a known name (closed set) | 100% | 100% |
| Four-way decision: coverage | 77.4% | 74.4% |
| Four-way decision: accuracy when decided | 80.0% | 75.5% |

**Noise and quality** (`evaluation.json`, `camera_traps.json`)

| Measure | Value |
|---|---|
| Pure environmental noise (98 ESC-50 test clips) | 90.8% flagged non-biological |
| Sound vs environmental noise | AUROC 0.988 (unknown-test noise clips vs known species) |
| Sound accuracy with added noise (synthetic) | −5 dB 0.681, 0 dB 0.702, 5 dB 0.739, 10 dB 0.739, 20 dB 0.793; clean loudest window 0.782. Denoising changes these by at most +0.01 |
| Two overlapping species (194 synthetic mixtures) | Both species in the top 2: 36.1%; louder species 77.8%; quieter species 53.6% |
| Photo degradations | See the table below |
| Camera-trap detector (134 animal boxes) | AP50 0.885: day 0.902, night infrared 0.881 (MegaDetector, 22 Dec; COCO was 0.462, 0.584, 0.341) |
| Camera-trap empty frames (112 frames) | AUROC 0.746: day 0.896, night 0.583 (22 Dec; with COCO 0.722, 0.855, 0.573) |
| Camera-trap animal counts (89 animal frames) | Exact 85.4%, with 2 or more animals 67.5% (22 Dec; COCO 40.4% and 30.0%) |

**Photos in poor conditions** (`evaluation.json` → `image_degradation`, 21 Dec): 200 held-out test photos of known
species (resized to 640 px), each degraded synthetically; accuracy is top-1 of the photo model, and the decision columns
are what the full decision policy answered.

| Degradation | Top-1 | Named a species | Unfamiliar | Ambiguous |
|---|---|---|---|---|
| None (clean) | 0.900 | 77.5% | 22.5% | 0% |
| Gaussian blur, radius 2 px | 0.785 | 38.5% | 28.5% | 33.0% |
| Gaussian blur, radius 6 px | 0.460 | 3.5% | 15.5% | 81.0% |
| Dark: brightness × 0.35, sensor noise | 0.815 | 61.5% | 21.5% | 17.0% |
| Dark: brightness × 0.15, sensor noise | 0.495 | 22.5% | 28.5% | 49.0% |
| Simulated infrared (greyscale), full brightness | 0.730 | 43.5% | 33.0% | 23.5% |
| Simulated infrared (greyscale), half brightness | 0.645 | 37.0% | 32.5% | 30.5% |
| Leaf-coloured block, 30% of width and height (9% of area) | 0.820 | 62.0% | 19.5% | 18.5% |
| Leaf-coloured block, 50% of width and height (25% of area) | 0.555 | 30.5% | 16.5% | 53.0% |
| Low resolution: 25% of each side, scaled back | 0.755 | 41.5% | 22.0% | 36.5% |
| Low resolution: 10% of each side, scaled back | 0.455 | 4.0% | 15.0% | 81.0% |
| Pixel noise, standard deviation 0.08 | 0.830 | 67.0% | 17.5% | 15.5% |
| Pixel noise, standard deviation 0.2 | 0.705 | 39.5% | 31.0% | 29.5% |

No degraded photo was called noise. The sweep took 3,815 s.

**Calibration** (`calibration.json`, test): live temperature scaling lowers expected calibration error from 0.026 to
0.023 (photos) and from 0.128 to 0.084 (sounds).

**Fusion** (`fusion.json`, 18 same-event test pairs: a small sample)

| Inputs | Correct |
|---|---|
| Photo only | 44.4% |
| Sound only | 83.3% |
| Photo + sound | 100% |
| Photo + sound + habitat | 94.4% |

The photo was the unreliable input in 11 of the 18 pairs; the two agreed in 6. On all 1,261 test photos, adding the
habitat model leaves top-1 at 0.902; on all 188 test recordings it lifts top-1 from 0.761 to 0.777.

**Habitat models** (`ecology.json`, `ecology_extension.json`)

| Measure | Value |
|---|---|
| Original 117 species | Mean spatial-block AUC 0.736 |
| Independent eBird test (86 species, 3,440 records) | Mean AUC 0.742; 1.1% of valid records wrongly flagged unusual |
| 12 added species | Mean AUC 0.692 |
| Habitat alone as a species finder | True species in its top 5: 13.7% (chance 6.0%) |

**Clustering of unfamiliar observations** (`selection.json`): method chosen on unknown-validation species, measured once
on unknown-test species.

| Measure | Photos (449, 24 species) | Sounds (207, 10 species) |
|---|---|---|
| Method | Agglomerative, threshold 0.3 | k-means, k = 15 |
| NMI | 0.877 | 0.839 |
| ARI | 0.677 | 0.728 |
| Purity | 0.706 | 0.928 |
| Stability | 0.883 | 0.648 |
| Noise kept out | — | 73.5% of 98 noise clips |

On the photo test species, k-means would have scored higher (NMI 0.925) but was not the method validation picked. It
is reported, not adopted.

**Other measured results**

| Area | Result |
|---|---|
| Privacy blur (406 held-out photos, `privacy_blur.json`) | People cut-off 0.6: 10 photos flagged (4 real people, 3 animals, 3 unclear). Primates scored 0.53–0.56 and stay unblurred. Missed people not measured |
| Dangerous-species alert, evaluated but not deployed (`vision_comparison.json`) | Recall 0.958 on 380 test photos of 13 dangerous species. False alarms: 1.2% on other known species, 6.7% on unknown species |
| Trends (`trends.json`) | 0 of 77 testable species rising or falling after Benjamini–Hochberg correction; 13 leaning; 6 with too few records |
| Self-supervised (`self_supervised.json`), frozen → self-supervised | Photos: k-NN on known test species 0.888 → 0.889; unknown-test clustering NMI 0.882 → 0.887, ARI 0.678 → 0.691; unknown detection by k-NN distance, AUROC 0.844 → 0.859; 5-shot on unknown-test species 0.986 → 0.988. Sounds: k-NN 0.766 → 0.697; unknown-test NMI 0.810 → 0.718; AUROC 0.866 → 0.689. Image → sound retrieval on 118 held-out same-event pairs: right species first 30.5%, in the top 5 45.8% |
| Latency (`benchmark.json`, 21 Dec, this laptop) | Photo model 0.70 s per photo (95th percentile 2.07 s); detector 0.21 s; sound model 0.94 s per 40 s of audio; whole analysis of one record 6.7 s median, 30.6 s at the 95th percentile (1,114 real runs, from the agent traces). Memory with all models loaded: 3.2 GB |

## 12. Artifact paths

All under `C:\Users\sanja\echoes-store` (`$ECHOES_STORE`), not in Git:
- Checkpoints and registry: `checkpoints/<model>/<version>/`, `checkpoints/registry.json`
- Reports: `reports/training/`, `reports/evaluation/`, `reports/openset/`, `reports/discovery/`, `reports/trends/`, `reports/datasets/`
- Database: `db/echoes.db`
- Backups made before changes: `backups/pre-phase2-2026-12-20/`, `backups/pre-phase3-2026-12-20/`, `backups/pre-finish-20261220-2056/`, `backups/pre-refresh-20261221-0725/`, `backups/pre-scenario9-20261221-0907/`, `backups/pre-registry-docs-20261221-1520/`
- Live checks of 21 Dec (demo rehearsal, scenario 9, rollback, access, restart counts, browser screenshots, Docker): `diagnostics/final-check-20261221/`
- Retraining demonstration photos, their licences and the run record: `demo/continuous-learning/`

## 13. Test results

Automated tests (`python -m pytest tests/`, 21 Dec 15:20, after the last code change; log `logs/pytest-20261221b.out` in
the store): **76 passed, 0 failed, 0 skipped** in 135 s. The tests use a temporary database; the 6 model tests read the real trained models.

| File | Tests | Covers |
|---|---|---|
| `test_algorithms.py` | 16 | Decision rules (noise first; an unknown is never forced into a known species), open-set policy and metrics, temperature scaling and ECE, fusion with one input and with conflicting inputs, clustering, drift, group bootstrap (unit tests; synthetic arrays only here) |
| `test_api.py` | 14 | Health, readiness, every read endpoint, key roles, local single-user mode limited to this computer, keys with a Windows line ending, upload validation, path traversal, exports |
| `test_components.py` | 16 | File validation (spoofed or corrupt files, GPS removed), privacy blur, agent failure and timeout isolation, priority rules, narration never claims a new species, sensitive-species coordinates, database migration and vector search, checkpoint checksums, rate limiter |
| `test_feedback.py` | 7 | Expert feedback and roles, approval and audit, training gate, evaluation-copy guard, promotion refused on a failed gate, rejection, rollback |
| `test_models.py` | 7 | Champions load with verified checksums, thresholds fitted on validation, unknown-test species in no label space, end to end on a held-out photo and noise clip, a missing model degrades gracefully, the species extension kept every old class |
| `test_visits.py` | 16 | Video probing and frame selection, video summaries, live-camera visits, one alert per visit, settings, behaviour slot, upload with and without models |

Live end-to-end checks on 21 Dec (outputs in `diagnostics/final-check-20261221/` of the store):

| Check | Result |
|---|---|
| 7 documented demo records through `POST /api/observations` | 7 of 7 same decision, species and confidence as recorded (row 6 is a recorded wrong result) |
| Scenario 9: reviews → challenger → gate | Gate failed (test macro-F1 0.877 vs 0.883), promotion refused with HTTP 409, challenger marked rejected |
| Rollback through the admin API | Habitat model rolled back and forward; the species only the newer version covers was refused, then served again |
| Restart persistence | All 24 tables identical before and after a restart |
| Dashboard | All 11 tabs render, no error states, no script errors |
| Speed (`benchmark.json`) | 6.7 s median per record, 30.6 s at the 95th percentile |

## 14. Deployment status

| Target | Status | Evidence |
|---|---|---|
| Local, native (this laptop) | Works. `make run` serves the API and dashboard at http://127.0.0.1:8000, reachable from this computer only; `make stop` stops it. On start the server loads all 7 model parts with no errors | `/api/health`, `/api/ready`; restart check in section 13 |
| Local, Docker | Works. Image built and container checked on 21 Dec in WSL 2 (Docker 29.1.3): healthy, models loaded in about 50 s, 2.6 GB memory, keys required for admin actions | `diagnostics/final-check-20261221/docker_check.txt`; README "Run in Docker" |
| docker-compose | Written, not run | `infrastructure/docker-compose.yml` |
| Cloud or public URL | Not deployed. No paid service was provisioned, because none was approved (section 30). Nothing here is publicly reachable | — |

Access on the laptop: requests from the same computer get full access without a key (single-user mode). Any other
computer, and every request inside Docker, needs a valid key. The researcher key in `.env` is too short to be
accepted (section 3).

## 15. Remaining scientific limitations

The same list is served to the dashboard by `/api/transparency` (from `docs/limitations.json`). Process and data gaps are in `docs/BLOCKERS.md`.

- Species coverage: the photo model names 83 species (67 from the original training plus 16 added on 2026-12-20: three elephant species, leopard, tiger, sloth bear, wild boar, sambar, five snakes and three domestic animals) and the sound model names 30 species. Anything else is, by design, at best an 'unfamiliar biological pattern'.
- An unfamiliar pattern is a lead for expert review. It is never a confirmed new species: most will be known species outside the training set, unusual views or calls, or recording artefacts.
- Ecological suitability comes from presence-only data and is relative (percentile of the species' own records), not a probability of occurrence. iNaturalist sampling is biased toward roads and towns.
- Climate covariates are WorldClim 2.1 at 10 arc-minutes (about 18.5 km) and elevation at 2.5 arc-minutes (about 4.6 km): too coarse for micro-habitat in steep Western Ghats terrain.
- Animals are found by MegaDetector V6 (MDV6-apa-rtdetr-c), a camera-trap detector. On test camera locations its detection AP is 0.885 (night infrared 0.881, day 0.902), but its training data may include the Caltech Camera Traps frames used to test it, so these numbers may be optimistic; on 23 internet photos from India it counted 21 exactly. Telling empty night frames from frames with an animal is still weak (AUROC 0.583, day 0.896).
- Species sets that aim to contain the true species 90% of the time contained it for 84.9% of test photos; an empty set is shown as "no confident species".
- Privacy blurring uses the COCO detector's person boxes together with MegaDetector's, so a person either one scores at 0.6 or more is blurred. Langurs and macaques were boxed as people by COCO at 0.53-0.56 on held-out photos, which is why the cut-off is 0.6 (configs/privacy.json); a person both detectors score below 0.6 is not blurred, and how often that happens was not measured because there is no labelled set of photos with people.
- Animal counts are per picture and can be wrong: animals that overlap can share one box, a young animal on its mother's back can be missed, and a strip of ground or a rock is sometimes boxed and counted as 'Animal (not sure)'. Counts were exact on 85.4% of test camera-trap frames (67.5% with two or more animals). Individuals are never recognised, so one animal seen in two pictures is counted in both.
- Noise and overlap robustness numbers come from synthetic mixtures of real held-out recordings with real ESC-50 noise; field soundscapes can be harder. For two overlapping species, both were in the top two predictions for only 36% of test pairs.
- The sound model was trained on 666 recordings of 30 species. Its test top-1 accuracy is 76.1% (95% CI 61.0-85.9%, 188 recordings), so sound-only identifications are less reliable than photo identifications (90.2%).
- Confidence calibration was fitted on validation data from the same sources; it can be off for very different devices or habitats. Drift monitoring is in place to flag such shifts.
- Explanations (occlusion and attribution maps) show what influenced the model, not biological proof.
- Trends on the Ecological map are shares of Western Ghats iNaturalist research-grade records (reporting rates) corrected for the growth in recording; they describe recording patterns, not population sizes. After correcting for testing 77 species, none showed a significant rise or fall.
- All inference runs on CPU; analysis of long recordings and videos takes tens of seconds to minutes.
- Unfamiliar observations are grouped using the frozen BioCLIP and Perch embeddings. A self-supervised photo representation grouped unfamiliar species slightly better in tests (NMI 0.887 vs 0.882) but is not used, because it would have to run on every upload.
- Photo accuracy drops in poor conditions (synthetic tests on 200 held-out photos): 0.90 clean, 0.46 under heavy blur, 0.50 in very low light, 0.65–0.73 in simulated infrared. Worse photos are mostly answered 'ambiguous' rather than named, but some known species are then flagged unfamiliar (up to 33%).

## 16. Update 22 Dec 2026: animal numbering, counts and MegaDetector

**What was added**
- Every animal box gets a label such as "Tiger 1", "Tiger 2", numbered left to right per species (`echoes/services/counting.py`).
  Only boxes the open-set policy names as a known species get a species name; the others count as "Unfamiliar animal",
  "Animal (not sure)" or too small to name. The per-box decisions are grouped, never changed.
- A count line ("Asian Elephant: 2. Total 2 animals") on Live, upload results, every video frame, the observation page
  and its API (`media[].counts`, `detections[].label`), and a "busiest frame" line for videos.
- MegaDetector V6 (MDV6-apa-rtdetr-c, Apache-2.0) finds animals. It runs as ONNX: weights from Zenodo record 15398270
  (MD5 checked), converted by `scripts/export_megadetector.py` with the RT-DETRv2 code from the PytorchWildlife 1.3.1 wheel
  (unpacked, not installed). ONNX and PyTorch agree to within 0.015 px and 7e-6 in score on 4 real photos.
- The COCO detector still runs for people and vehicles, and its boxes are merged with MegaDetector's
  (`detect_for_app`), so blurring is never weaker than before. MegaDetector alone scored the small people in a roadside
  crowd below the 0.6 cut-off (0 of 8 blurred in one frame, against 8 with COCO).

**How it was chosen** (Caltech Camera Traps, validation camera locations; `camera_traps_coco.json`, `camera_traps_megadetector.json`)

| Measure | COCO | MegaDetector |
|---|---|---|
| Detector F1 at the fitted threshold (validation) | 0.53 (threshold 0.2) | 0.83 (threshold 0.6) |
| Detector AP50 (validation) | 0.414 | 0.844 |
| Exact animal count (validation) | 46.2% | 81.3% |
| Empty-frame model AUROC (validation) | 0.630 | 0.703 |
| Detector AP50 on test locations: all, day, night | 0.462, 0.584, 0.341 | 0.885, 0.902, 0.881 |
| Exact count on 89 test animal frames (40 with 2 or more animals) | 40.4% (30.0%) | 85.4% (67.5%) |
| Test animal frames where no animal was found | 25.8% | 1.1% |

MegaDetector's training data may include Caltech Camera Traps, so its numbers on these frames may be optimistic.
Promoted as `vision-activity/v20261222-092740`.

**Checks outside the training data**
- 23 internet photos (20 with animals, from India): exact count on 21 with MegaDetector, 16 with COCO
  (`12 hour mission/visual-guide/results/counts_megadetector.json`, true counts in `truth_counts.json`). The night leopard
  COCO missed is found and named. Wrong: two fighting peacocks in one box (1 for 2); a sloth bear with 2 cubs counted 4
  (one cub missed, a strip of ground and a rock boxed as "Animal (not sure)"). The elephant-family total of 3 was right
  by chance: both calves shared one box and a strip of ground was boxed. Photo decisions: unchanged on 20 photos, the
  leopard now named, and the jeeps and empty-forest photos answered "not sure" instead of "environmental noise".
- Caltech label audit: of the 50 validation and test frames the dataset labels empty, 25 show an animal and 8 are
  unclear (`cct_empty_label_audit.json`). On the 17 truly empty frames, MegaDetector boxed an animal in 3 (COCO 5); on
  the 25 hidden animals it boxed all 25 (COCO 17). The dataset labels are used unchanged in every number above.
- Elephant road video: frames with an animal box rose from 2 to 8 of 40; the farthest elephants are still missed and
  no species is named.

**Tests:** 102 passed on 22 Dec (10 new counting and detector tests in `tests/test_counting.py`).
