# Implementation plan

**Goals:**
- Build every capability in the brief (sections A to F, the dashboard and the evaluation criteria) on real data, with
  real trained models, within the hackathon window (19–20 Dec 2026).
- Run on one CPU laptop (i5-12450HX, 16 GB RAM, no GPU).

**Principles:**
- No simulated predictions or metrics.
- Every choice is made on validation data, and test data is used once.
- Unknown-test species never influence any choice.
- Every gap is written down in BLOCKERS.md.

## Phases

Status column updated on 21 Dec 2026; the dated record of every stage is in [PROGRESS.md](PROGRESS.md) and the final state in [COMPLETION_REPORT.md](COMPLETION_REPORT.md).

| Phase | Content | Make targets | Status |
|---|---|---|---|
| 0. Foundations | Repository layout, configuration and profiles, data store outside Git, logging, CLI, registry, checkpoint checksums | `setup` | done |
| 1. Acquisition | See below | `data-discover`, `data-download` | done |
| 2. Validation and cleaning | Decoding check of every file, canonical observation table, near-duplicates (pHash / embedding), imputers fitted on train | `data-validate`, `preprocess` | done (`preprocessing_report.json`) |
| 3. Splits | Groups of observer plus near-duplicate cluster, StratifiedGroupKFold, cross-region filtering, unknown-species splits, leakage audits, frozen manifests | `create-splits` | done (`splits.json`; extended 20 Dec) |
| 4. Representations | Perch 2 windows (all recordings); BioCLIP 2 last-block input tokens (float16, all photos); CCT frames | `embed` | done |
| 5. Acoustic models | See below | `train-audio` | done (`audio.json`) |
| 6. Visual models | See below | `train-vision`, `train-vision-activity` | done; extended to 83 species on 20 Dec and 92 on 23 Dec (`vision_extension.json`) |
| 7. Ecology | See below | `train-ecology` | done |
| 8. Open-set and calibration | See below | `fit-open-set`, `calibrate` | done (`openset.json`, `calibration.json`) |
| 9. Self-supervised | Contrastive audio adapter, masked-token BioCLIP adaptation, cross-modal projections; k-NN, few-shot and unknown-clustering comparison | `train-self-supervised` | done 21 Dec (`self_supervised.json`); photo version measured, not adopted by discovery |
| 10. Fusion | See below | `train-fusion` | done (`fusion.json`) |
| 11. Discovery | Clustering method and parameters chosen on unknown-validation species; NMI, ARI, purity, coverage, stability, noise rejection on unknown-test | `discover-patterns` | done (`selection.json`, 21 Dec) |
| 12. Agents and orchestration | 12 agents, timeouts, retries, traces, persistence, failure isolation | — | done |
| 13. API and security | 43 endpoints, roles, rate limits, content sniffing, privacy, job queue with recovery, audit | `run`, `stop` | done (tested; access fix 21 Dec) |
| 14. Dashboard | 12 pages, validated colour-blind-safe palette, data table under every chart | — | done: 11 tabs render against the live API (21 Dec) |
| 15. Evaluation | Group-bootstrap confidence intervals, SNR sweep −5 to 20 dB, overlapping calls, image degradations, decisions under degradation, latency and memory | `evaluate`, `benchmark` | done (`evaluation.json`, `benchmark.json`; photo degradations 21 Dec) |
| 16. Seeding and docs | Held-out test records analysed by the full system for the demo; registries and results generated from the reports | `seed`, `registry-docs` | done (`refresh.json`, 21 Dec) |
| 17. Tests and CI | Unit, API, database and model tests; GitHub Actions | `test` | done: 76 of 76 pass on 21 Dec, none skipped |

### Phase details

**1. Acquisition sources:**
- iNaturalist: research grade, CC licences, Western Ghats photos and peninsular-India sounds.
- ESC-50, Caltech Camera Traps, WorldClim 2.1 with elevation, iNaturalist occurrences and target-group background.
- GBIF taxonomy, GBIF eBird, Open-Meteo weather.

**5. Acoustic models:**
- Species: multi-label head plus attention pooling over windows, with loss and head choices compared on validation.
- Biological activity.
- Environmental classes: ESC-50 folds 1–3 for training, fold 4 for validation, fold 5 for testing.
- A recording-quality model.

**6. Visual models:**
- Zero-shot baseline.
- Linear and MLP heads under several losses.
- Hierarchical head.
- Last-block fine-tune on cached tokens.
- Temperature scaling and a conformal set.
- Detector threshold and empty-frame model fitted on validation camera locations.

**7. Ecology:**
- LightGBM presence-only species distribution models with a target-group background.
- 5-fold spatial-block cross-validation and an independent eBird test.
- A missing-input sensitivity check.

**8. Open-set and calibration:**
- Novelty scores: MSP, energy, maximum logit, Mahalanobis, k-NN, prototype, and rank ensembles.
- The method and thresholds are selected on unknown-validation species.
- One final test on unknown-test species, near-OOD and far-OOD.
- Calibration: temperature, Platt and isotonic scaling compared, with reliability diagrams and risk-coverage curves.

**10. Fusion:**
- Label union with coverage-aware evidence.
- Naive average, product of experts, reliability fusion and an embedding MLP compared on same-event test pairs.
- Conflict classifier.

## Execution order on this machine

```
data-download → data-validate → embed → preprocess → create-splits →
train-audio → train-vision → train-vision-activity → train-ecology → fit-open-set → calibrate →
train-self-supervised → train-fusion → discover-patterns → evaluate → benchmark → seed → registry-docs → test → run
```

Long CPU stages, such as embedding 8,000 photos through BioCLIP 2 ViT-L/14, run in the background while other code is
written. Those stages take about 2 h in total.
