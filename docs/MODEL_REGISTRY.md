# Model registry

Generated 2026-12-22 09:57 by `make registry-docs` from `checkpoints/registry.json` and the model cards. Checkpoints live outside the repository (`$ECHOES_STORE/checkpoints`) and are verified by SHA-256 when loaded.

| Model | Champion | Versions | Key metrics (champion) | SHA-256 (first 12) |
|---|---|---|---|---|
| audio-activity | `v20261219-224603` | 1 | test_auroc 0.987, threshold 0.720, test_recall_animal 0.987, test_specificity_noise 0.918 | `1783d23e167a` |
| audio-env | `v20261219-224603` | 1 | esc50_test_clips 144, per_group_ap wildlife 0.784, per_group_ap domestic_animal 0.996, per_group_ap geophony 0.952 | `2f33de58b5b2` |
| audio-quality | `v20261219-224603` | 1 | test_auroc_predicting_correctness 0.746, confidence_only_auroc 0.845 | `` |
| audio-species | `v20261219-224603` | 1 | n 188, top1 0.761, top5 0.936, macro_f1 0.733 | `d25c92f19c1c` |
| ecology | `v20261221-070308` | 2 | added_species_models 12, added_mean_spatial_block_auc 0.692, species_models 129, existing_species_unchanged True | `` |
| fusion | `v20261220-085529` | 1 |  | `` |
| novelty | `v20261220-081638` | 2 | image auroc 0.847, image aupr 0.673, image fpr95 0.604, image oscr 0.791 | `` |
| ssl | `v20261221-130853` | 1 | audio knn_top1_known_test 0.697, audio few_shot5_unknown_val 0.737, audio unknown_auroc_knn_unknown_val 0.746, audio few_shot5_unknown_test 0.815 | `` |
| vision-activity | `v20261222-092740` | 3 | activity_test_auroc 0.746, detector_test_ap50 0.885, detector_night_ap50 0.881, detector_validation_ap50 0.844 | `` |
| vision-species | `v20261220-080520` | 3 | n 1261, top1 0.902, top5 0.976, macro_f1 0.883 | `9bd67229c60f` |

## Promotion history

- **audio-activity** 2026-12-19T17:23:56Z: None → v20261219-224603 (initial champion)
- **audio-env** 2026-12-19T17:23:56Z: None → v20261219-224603 (initial champion)
- **audio-quality** 2026-12-19T17:23:56Z: None → v20261219-224603 (initial champion)
- **audio-species** 2026-12-19T17:23:56Z: None → v20261219-224603 (initial champion)
- **ecology** 2026-12-19T14:49:29Z: None → v20261219-195731 (initial champion)
- **ecology** 2026-12-21T01:33:15Z: v20261219-195731 → v20261221-070308 (extend-ecology (ext-2026-12-20))
- **ecology** 2026-12-21T03:40:57Z: v20261221-070308 → v20261219-195731 (rollback from v20261221-070308)
- **ecology** 2026-12-21T03:40:57Z: v20261219-195731 → v20261221-070308 (rollback from v20261219-195731)
- **ecology** 2026-12-21T03:40:58Z: v20261221-070308 → v20261219-195731 (rollback from v20261221-070308)
- **ecology** 2026-12-21T03:41:12Z: v20261219-195731 → v20261221-070308 (rollback from v20261219-195731)
- **fusion** 2026-12-20T05:03:41Z: None → v20261220-085529 (initial champion)
- **novelty** 2026-12-19T18:08:14Z: None → v20261219-231959 (initial champion)
- **novelty** 2026-12-20T03:24:41Z: v20261219-231959 → v20261220-081638 (fit-open-set)
- **ssl** 2026-12-21T07:58:10Z: None → v20261221-130853 (initial champion)
- **vision-activity** 2026-12-19T15:39:38Z: None → v20261219-203314 (initial champion)
- **vision-activity** 2026-12-22T04:20:07Z: v20261219-203314 → v20261222-092740 (MegaDetector V6 (MDV6-apa-rtdetr-c) beats COCO on the validation camera locations: detector F1 0.83 vs 0.53, AP50 0.844 vs 0.414, exact animal count 0.813 vs 0.462, empty-frame model AUROC 0.703 vs 0.630. COCO still runs for people and vehicles so blurring is never weaker.)
- **vision-species** 2026-12-19T17:49:56Z: None → v20261219-225403 (initial champion)
- **vision-species** 2026-12-20T02:46:37Z: v20261219-225403 → v20261220-080520 (Phase 3: 67 -> 83 species, head extended from v20261219-225403 (frozen backbone); test top-1 existing 0.892 vs 0.897, added 0.912)

## Model cards

### audio-activity `v20261219-224603`

- **task**: biological activity detector
- **hardware**: {"cpu": "Intel64 Family 6 Model 151 Stepping 2, GenuineIntel", "cores": 8, "threads": 12, "ram_gb": 15.7, "torch": "2.14.1+cpu", "cuda": false, "device": "cpu", "os": "Windows-10-10.0.26300-SP0"}

### audio-env `v20261219-224603`

- **task**: environmental sound classes (multi-label)
- **data**: ESC-50 folds 1-3 + iNat train recordings + synthetic mixtures (flagged)
- **hardware**: {"cpu": "Intel64 Family 6 Model 151 Stepping 2, GenuineIntel", "cores": 8, "threads": 12, "ram_gb": 15.7, "torch": "2.14.1+cpu", "cuda": false, "device": "cpu", "os": "Windows-10-10.0.26300-SP0"}

### audio-quality `v20261219-224603`


### audio-species `v20261219-224603`

- **task**: multi-label species recognition (MIL over 5 s windows)
- **data**: {"train_recordings": 666, "val": 307, "test": 188, "species": 30, "negative_noise_clips": 294}
- **hardware**: {"cpu": "Intel64 Family 6 Model 151 Stepping 2, GenuineIntel", "cores": 8, "threads": 12, "ram_gb": 15.7, "torch": "2.14.1+cpu", "cuda": false, "device": "cpu", "os": "Windows-10-10.0.26300-SP0"}

### ecology `v20261221-070308`

- **task**: presence-only species distribution (relative suitability)
- **method**: champion plus LightGBM models for added species, same settings and background; spatial-block CV
- **data**: {"raw": 140801, "excluded_media_observations": 9673, "after_thinning": 60202, "presence_rows_appended": 10230, "fetched_per_species": {"43697": 1200, "357910": 0, "43694": 0, "41963": 623, "41967": 776, "41651": 449, "42134": 1089, "53492": 1200, "30687": 1098, "96224": 559, "32150": 541, "47144": 1200, "118552": 1200, "74113": 295}}

### novelty `v20261220-081638`


### ssl `v20261221-130853`

- **better on unknown-validation clustering**: {"audio": "frozen", "vision": "ssl"}
- **use**: evaluation only. Nothing in the analysis path loads it, and discovery clusters the frozen embeddings; results in `reports/training/self_supervised.json`

### vision-activity `v20261222-092740`

- **data**: Caltech Camera Traps subset, split by camera location

### vision-species `v20261220-080520`

- **task**: species recognition from images
- **method**: warm start from the parent's head: stage 1 new rows only, stage 2 whole head at lr 1e-4 with replay
- **selected**: frozen_probe (extended head)
- **data**: {"train": 7620, "val": 1128, "test": 1261, "test_added_species": 602}
- **hardware**: {"cpu": "Intel64 Family 6 Model 151 Stepping 2, GenuineIntel", "cores": 8, "threads": 12, "ram_gb": 15.7, "torch": "2.14.1+cpu", "cuda": false, "device": "cpu", "os": "Windows-10-10.0.26300-SP0"}

