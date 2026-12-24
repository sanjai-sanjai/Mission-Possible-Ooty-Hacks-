# Ghost Lens: the Ghost Population bonus mission (PS2)

> Discover what is truly disappearing, not merely what is no longer being detected.

Between waves W0 and W3 the survey changed under the animals:
- Recorders were switched off more often.
- Visits ran for fewer minutes.
- Half the network moved to the new **F2 firmware**, which roughly doubles false alarms.

A naive count ("was the species detected at least once?") mixes those changes with real ones. Ghost Lens separates them. For every BLIND site and species it gives an exact probability of a real loss or gain, a plain-English label, and the reason for it. It also says where a field team should check first.

It is part of ECHOES: the pipeline lives in `echoes/ghost/`, the routes in `echoes/api/ghost.py`, and the dashboard tab is **Ghost Lens** (tab 12). It runs fully offline in about 30 seconds on a laptop. It uses no LLM and no internet, and never touches the BLIND sites' truth.

Results with every number: [RESULTS.md](RESULTS.md), generated from the latest run. How good it is and where it fails: [MODEL_CARD.md](MODEL_CARD.md). A 3-minute demo script: [DEMO.md](DEMO.md).

## Run it

```powershell
# from the project folder, with the ECHOES virtual environment
.\make.ps1 ghost            # pipeline + docs/ghost/RESULTS.md   (or: make ghost)
.\make.ps1 ghost-check      # re-checks every output against the contract
.\make.ps1 run              # dashboard at http://127.0.0.1:8000/#/ghost
```

Direct commands: `python -m echoes.ghost.run [--fast] [--boot N] [--budget N] [--check] [--out DIR] [--data DIR]`.
- `--fast` uses 5 bootstrap refits instead of 30, for a quick look.
- The inputs are the six mission CSVs in `data/ghost_population/`.
- The outputs go to `data/ghost_out/`, which git ignores; one command rebuilds them.
- The trained model itself is `data/ghost_out/model.json`. `python -m echoes.ghost.model` trains and saves only that file and checks it gives the published results; `--test` hides CAL sites and asks the saved model about them as new files. The **Try new data** box (`#/ghost/try`) uses it. New data is never stored.

## The eight steps

| Step | Module | What it does |
|---|---|---|
| Data Doctor | `clean.py` | Fixes and counts every defect: ID spelling, wave and category labels, 7 spellings of "missing", duplicate rows, out-of-range and impossible values, "true"/"false" text, **scores written as percentages**, and 269 missing detections recovered with the detector's own rule (`reported = model_score ≥ 0.55`, true on 99.998% of rows). Then it runs 14 consistency checks. |
| Tables | `features.py` | One row per visit (57,600), one per site-wave (480), and the CAL truth (2,400). **A visit with the recorder off (`active_minutes = 0`) is marked unusable and never counted as "not detected".** Impossible minutes are filled from similar visits and flagged. |
| Detection model | `detection.py` | Two logistic models trained on CAL only: P(detected \| present) and P(detected \| absent), the false alarms. Inputs: species, modality, firmware, minutes, noise, obstruction, rain, canopy and time of day. |
| 16 Stories | `occupancy.py` | Each site-species pair has 2⁴ = 16 possible present/absent stories over W0–W3. The posterior of each story is computed **exactly**: the visit likelihoods come from the detection model, the priors (start, loss and arrival) from habitat models fitted on CAL. Bootstrap refits over CAL sites give 90% bands. |
| Honest check | `evaluate.py` | 5-fold cross-validation by whole CAL site. Each hidden fold is treated exactly like BLIND. |
| Firmware Twins | `twins.py` | Compares the same site, wave, species and modality on F1 and on F2. The F2 bias is measured on BLIND sites **with no truth at all**, then compared with what the model predicts. |
| Trend Autopsy | `autopsy.py` | For each of the 30 species × region trends, an exact Shapley split of the change in detections into four parts: real change, recorder uptime, firmware and conditions. A verdict follows, e.g. "Hidden decline". |
| Labels | `calls.py` | Real loss, Ghost decline, Ghost increase, Real gain, Uncertain or Stable, each with a one-line reason built from that pair's own visits. |
| Truth Budget | `planner.py` | Chooses which BLIND sites to visit with 30 units, at least 2 per region. Value of a site = Σ species conservation weight × chance its label is wrong. It is an exact dynamic programme, checked against brute force. The dashboard re-plans live for any budget. |
| Report | `report.py`, `run.py`, `docs.py` | `report.json` (headline, regions, priorities, quality, provenance with input SHA-256) and the contract check. |

### Label rules (in this order)

1. Chance of a real loss ≥ 50% → **Real loss**. A real loss means present in W0 or W1 and absent in both W2 and W3 (stories 1000, 0100, 1100).
2. Chance of a real gain ≥ 50% → **Real gain**: absent in W0 and W1, present later (0010, 0001, 0011).
3. Naive pattern "seen early, silent late" but chance of loss < 20% → **Ghost decline**.
4. Naive pattern "silent early, seen late" but chance of gain < 20% → **Ghost increase**.
5. Both chances < 20% → **Stable**.
6. Anything else → **Uncertain**, which goes to the field-check plan.

A **hidden loss** is a real loss whose naive pattern is "seen early and late": the detector still "finds" the species late, usually through F2 false alarms.

## API (read-only, viewer access)

| Route | Returns |
|---|---|
| `GET /api/ghost/status` | Which output files exist, and the run log |
| `GET /api/ghost/summary` | `report.json` |
| `GET /api/ghost/quality` | Data Doctor fixes and checks |
| `GET /api/ghost/calls?region=&species_id=&call=&split=&site_id=` | Labels with reasons |
| `GET /api/ghost/autopsy?region=&species_id=` | The 30 trend autopsies |
| `GET /api/ghost/posterior?site_id=…` / `histories?…` | Per-wave chances / 16-story posteriors (a filter is required) |
| `GET /api/ghost/site/{site_id}` | Everything for one site. For CAL sites it adds the held-out answer and the true story. |
| `GET /api/ghost/model` | What the saved model learned from, its species and typical values |
| `POST /api/ghost/predict` | A fresh answer for one species at one new site (JSON: species, region, four rounds of 12 visits) |
| `POST /api/ghost/predict-files` | Fresh answers for new sites from four CSVs or one .zip (up to 300 sites, no answers needed; needs the researcher role) |
| `GET /api/ghost/example-files` | A .zip with two mission sites, to show the file layout |
| `GET /api/ghost/twins` · `metrics` · `plan?budget=N` | Twins, cross-validated quality, the field-check plan (re-planned for any budget) |

The API only reads files, so it loads no heavy models. Set `ECHOES_GHOST_OUT` to serve another output folder.

## Tests

Run `python -m pytest tests/test_ghost.py tests/test_ghost_model.py`. `tests/test_ghost.py` checks:
- every cleaning rule fires, and every consistency check passes
- the 20/20 split per region
- switched-off recorders are never evidence
- truth never contains a BLIND site
- the 16-story posterior against hand-computed values
- the planner against brute force, including infeasible budgets
- the label rules
- that the full pipeline runs **with every network connection blocked** and meets the contract
- that the autopsy parts add up exactly
- that the model beats naive counting on held-out CAL
- every API route

`tests/test_ghost_model.py` checks the saved model and new data:
- the saved model gives exactly the pipeline's answers, and its file holds no site data
- sites hidden from training, given as uploaded files, are answered better than by counting
- the tap-in form and the uploads: right answers, plain messages for bad input, nothing stored

The results page generator is tested too. To run the whole ECHOES suite: `python -m pytest`.

## Screenshots and the work report

With ECHOES running:
- `python scripts/ghost_screenshots.py docs/ghost/screenshots` re-takes the 13 screenshots, using a headless Chrome with its own profile.
- `python scripts/ghost_report_pdf.py . "<out>.pdf" <tests passed>` rebuilds the simple-English work report from them and from `report.json`.
