# Experiment results

Generated 2026-12-22 09:57 by `make registry-docs` from the reports in `$ECHOES_STORE/reports`. Profile and hardware are recorded inside each report. Model and threshold choices were made on validation data; the test numbers below were measured afterwards.

## Visual species recognition
- Species: 83 (67 from the original training plus 16 added on 2026-12-20 by extending the trained head); photos train/val/test {'train': 7620, 'val': 1128, 'test': 1261, 'test_added_species': 602}
- Original 67-species training: photos train/val/test {'train': 5377, 'val': 798, 'test': 659}
- Zero-shot BioCLIP baseline (original 67-species test set, n = 659): top-1 86.3%, macro-F1 0.827
- Champion `frozen_probe (extended)` (ce+sampler): test top-1 90.2%, top-5 97.6%, macro-F1 0.883, balanced accuracy 0.891 (n = 1261)

| Head / loss | Val top-1 | Val macro-F1 |
|---|---|---|
| ce | 95.5% | 0.955 |
| ce_weighted | 95.4% | 0.954 |
| focal | 95.1% | 0.948 |
| class_balanced | 95.4% | 0.954 |
| ce+sampler | 96.1% | 0.956 |
| ce_weighted+mlp512 | 95.4% | 0.947 |

Last-block fine-tune: validation top-1 95.6%, macro-F1 0.949 (24 min on CPU). The best frozen-backbone head scored 0.956 on validation, so the frozen head was kept (the choice uses validation data only).

## Acoustic recognition
- Species (recording level, test): top-1 76.1%, macro-F1 0.733 (n = 188)
- Biological activity vs environmental noise: test AUROC 0.987
- Environmental sound groups (ESC-50 test fold): accuracy 87.5%; per-group AP {"wildlife": 0.784, "domestic_animal": 0.996, "geophony": 0.952, "human": 0.903, "machine": 0.958}

## Open-set recognition (held-out unknown-test species)
- image: methods ['prototype', 'knn']; AUROC 0.847, AUPR 0.673, FPR@95TPR 0.604, OSCR 0.791, unknown F1 0.642; near-OOD AUROC 0.804, far-OOD AUROC 0.948
  - four-way: coverage 77.4%, accuracy when decided 80.0%
- audio: methods ['max_logit', 'msp', 'entropy', 'prototype']; AUROC 0.817, AUPR 0.807, FPR@95TPR 0.710, OSCR 0.674, unknown F1 0.717; near-OOD AUROC 0.831, far-OOD AUROC 0.803
  - four-way: coverage 74.4%, accuracy when decided 75.5%

## Calibration
- image: ECE 0.0260 uncalibrated → temperature 0.0230, platt 0.0318, isotonic 0.0216 (test ECE; lowest: isotonic). The live system uses temperature scaling, fitted on validation; Platt and isotonic were compared on the same test split and are not used live
- audio: ECE 0.1278 uncalibrated → temperature 0.0843, platt 0.0732, isotonic 0.0883 (test ECE; lowest: platt). The live system uses temperature scaling, fitted on validation; Platt and isotonic were compared on the same test split and are not used live

## Ecological models
- 117 species; spatial-block CV AUC mean 0.736, median 0.730
- Independent eBird test: mean AUC 0.742; genuine records flagged unusual 1.1%
- Input reliance (AUC with inputs removed): {"all_inputs": 0.91, "no_season": 0.851, "no_elevation": 0.861, "no_climate": 0.633}

## Multimodal fusion
- Same-event test pairs: n = 18
  - image_only: reliability_fusion 44.4%, reliability_without_quality 44.4%, feature_concat 50.0%, attention 44.4%
  - audio_only: reliability_fusion 83.3%, reliability_without_quality 83.3%, feature_concat 88.9%, attention 83.3%
  - image+audio: naive_average 88.9%, product_of_experts 94.4%, reliability_fusion 100.0%, reliability_without_quality 100.0%, feature_concat 100.0%, attention 88.9%
  - image+ecology: reliability_fusion 44.4%, reliability_without_quality 44.4%, feature_concat 55.6%, attention 38.9%
  - audio+ecology: reliability_fusion 83.3%, reliability_without_quality 83.3%, feature_concat 83.3%, attention 88.9%
  - image+audio+ecology: reliability_fusion 94.4%, reliability_without_quality 100.0%, feature_concat 100.0%, attention 88.9%
- image_only_all_test: n = 1261, reliability fusion top-1 90.2%
- audio_only_all_test: n = 188, reliability fusion top-1 76.1%
- image+ecology_all_test: n = 1261, reliability fusion top-1 90.2%
- audio+ecology_all_test: n = 188, reliability fusion top-1 77.7%
- Ecology only (candidates, not detections): true species in top-5 13.7% (chance 6.0%)

## Pattern discovery (unknown-test species, parameters chosen on unknown-validation species)
- image: agglomerative {"threshold": 0.3}; NMI 0.877, ARI 0.677, purity 0.706, coverage 100.0%, stability 0.883
- audio: kmeans {"k": 15}; NMI 0.839, ARI 0.728, purity 0.928, coverage 100.0%, stability 0.648, noise rejection 73.5%

## Camera traps (Caltech Camera Traps, test camera locations)
- Animal finder: megadetector (threshold 0.600, fitted on validation camera locations; people and vehicles also use the COCO finder)
- Animal detection AP@0.5: all 0.885, day 0.902, night/IR 0.881
- Empty-frame model: test AUROC 0.746; empty frames flagged as noise 30.4%; animal frames kept 87.6%
- Animal counts (89 animal frames): exact 85.4%, with 2 or more animals exact 67.5% (40 frames), too high 1.1%, too low 13.5%, no animal found 1.1%, mean error 0.180 animals per frame
- Frames the dataset labels empty, checked by eye: 25 show an animal, 8 unclear, 17 truly empty (`cct_empty_label_audit.json`); the dataset labels are used unchanged above

## Robustness and uncertainty
- image test top-1 90.2% (95% CI 87.5%–92.5%), macro-F1 0.883 (95% CI 0.831–0.904), 344 observer groups
- audio test top-1 76.1% (95% CI 61.0%–85.9%), macro-F1 0.733 (95% CI 0.467–0.782), 41 observer groups
- Audio, synthetic mixtures of real test recordings with ESC-50 test noise: clean top-1 78.2%; -5 dB 68.1%, 0 dB 70.2%, 5 dB 73.9%, 10 dB 73.9%, 20 dB 79.3%; after spectral denoising -5 dB 69.1%, 0 dB 70.7%, 5 dB 73.4%, 10 dB 73.4%, 20 dB 78.7%
- Overlapping calls (two species): both in top-2 36.1% of 194 pairs
- Pure ESC-50 noise clips flagged non-biological: 90.8%
- Image degradation (real test photos): clean 90.0%; blur 2: 78.5% (ambiguous 33.0%), 6: 46.0% (ambiguous 81.0%); dark 0.35: 81.5% (ambiguous 17.0%), 0.15: 49.5% (ambiguous 49.0%); infrared 1.0: 73.0% (ambiguous 23.5%), 0.5: 64.5% (ambiguous 30.5%); occlusion 0.3: 82.0% (ambiguous 18.5%), 0.5: 55.5% (ambiguous 53.0%); lowres 0.25: 75.5% (ambiguous 36.5%), 0.1: 45.5% (ambiguous 81.0%); noise 0.08: 83.0% (ambiguous 15.5%), 0.2: 70.5% (ambiguous 29.5%)

## Self-supervised representations (frozen → self-supervised)
- photos: k-NN on known test species 0.888 → 0.889; 5-shot on unknown-test species 0.986 → 0.988; unknown detection AUROC (k-NN distance) 0.844 → 0.859; unknown-test clustering NMI 0.882 → 0.887
- sounds: k-NN on known test species 0.766 → 0.697; 5-shot on unknown-test species 0.911 → 0.815; unknown detection AUROC (k-NN distance) 0.866 → 0.689; unknown-test clustering NMI 0.810 → 0.718
- image → sound retrieval on 118 held-out same-event pairs: right species first 30.5%, in the top 5 45.8%
- Discovery clusters the frozen embeddings; the self-supervised ones are measured, not used (better on unknown-validation clustering: {"audio": "frozen", "vision": "ssl"})

## Latency and memory
- image: BioCLIP forward + species head (1 image): median 703 ms, p95 2070 ms (n = 10)
- image: animal/person detector (1 image): median 206 ms, p95 221 ms (n = 10)
- audio: Perch 2 (8 windows = 40 s): median 943 ms, p95 1014 ms (n = 10)
- full observation (sum of agent time, from traces): median 6685 ms, p95 30621 ms (n = 1114)
- Process memory after loading models: 3154 MB; hardware {"cpu": "Intel64 Family 6 Model 151 Stepping 2, GenuineIntel", "cores": 12, "ram_gb": 15.714714050292969, "gpu": null}
