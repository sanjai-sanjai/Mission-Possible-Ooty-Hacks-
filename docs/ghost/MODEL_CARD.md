# Ghost Lens model card

## What it is for

It estimates, for each of the 60 BLIND sites × 10 species, whether the species was really lost, really gained, or neither between waves W0 and W3. It does this despite changes in recorder uptime, effort and firmware. It also ranks sites for a field check.

It is **not** for:
- individual counts or abundance
- sites outside this survey
- claims about why a species declined; the autopsy explains the *detections*, not the ecology

## Data

- The six mission CSVs: 120 sites, 10 species, 5,760 surveys, 57,600 detector rows, and habitat by wave.
- CAL sites (60) have truth by wave; BLIND sites (60) have none.
- Truth is used only to fit on CAL sites and to check them. The report records `blind_truth_used: false` and the SHA-256 of every input.

## Models

| Part | Model | Trained on |
|---|---|---|
| Detection when present / absent | Two L2 logistic regressions, 53 features (species, modality, firmware and its interactions, minutes, effort, noise, obstruction, rain, canopy, suitability, guild × time of day) | Usable CAL visits |
| Start, loss and arrival priors | L2 logistic regressions on site and habitat features, habitat change between waves, and wave | CAL truth |
| Posterior | Exact sum over the 16 presence stories per site-species pair | – |
| Uncertainty | 30 bootstrap refits over CAL sites, stratified by region; 90% bands | – |

Switched-off recorders contribute nothing to the likelihood, because a recorder that is off cannot detect anything.

## Quality on held-out CAL sites (5-fold cross-validation by site)

These numbers come from the run documented in [RESULTS.md](RESULTS.md).

| Measure | Ghost Lens | Naive count |
|---|---:|---:|
| Presence right per site, species and wave | 91.5% | 74.2% |
| Brier score | 0.063 | 0.258 |
| Region × wave occupancy error | 1.1 pts | 18.6 pts |
| Species trends pointing the wrong way (of 30) | 0 | 10 |
| Losses flagged that are real | 83% | 35% |
| Real losses found | 64% | 27% |

How often each label is right:

| Label | Right |
|---|---:|
| Ghost decline | 95% |
| Ghost increase | 96% |
| Stable | 94% |
| Real loss | 83% |
| Real gain | 68% |

90.7% of the decided labels are right. Detection model AUC on held-out CAL is 0.728 for present and 0.657 for absent: single visits are hard, and the 12 visits per wave are what make the answer reliable.

## The saved model and new sites

`python -m echoes.ghost.model` saves the weights (main fit and 30 refits) as `model.json`: numbers only, no survey rows and no answers. The saved model gives the published 1,200 labels exactly.

Tested as a user would use it (`--test`): CAL sites are hidden in 5 folds, the model trains on the rest, is saved and loaded, and gets the hidden sites as new CSV files. Over all 60 sites, presence is right 91.4% of the time (counting 74.2%); 84% of the losses it reports are real, and it finds 63% of the real losses.

Limits for new data: only species SP01 to SP10, the three regions, four rounds, and conditions like the mission's. Values outside the learned range get a warning. In the tap-in form, an entry left alone uses a typical value.

## Known weaknesses (not hidden)

- **Loss recall is 64%.** 30 of the 84 true losses on held-out CAL are not labelled "real loss". Most of them are "uncertain", which is exactly what the field-check plan targets.
- **Gains are harder.** "Real gain" is right 68% of the time.
- **The firmware effect is slightly high.** The model predicts F2 adds +4.8 points on BLIND twins, while the twins measure +3.4 (95% CI +1.9 to +5.0). That is inside the interval but at its upper edge.
- **South has no firmware twins.** It ran only F2 in W2 and W3, so its correction relies on the detection model, which is checked on the other regions' twins.
- **Single trends are noisy.** With 40 sites per region the autopsy's "chance" part reaches 21 points for one trend (SP04 North).
- **The bands describe model-fit uncertainty** (bootstrap over CAL sites), on top of the probability itself.
- **Truth Budget backtest.** On CAL, the plan's sites hold 33% of the weighted wrong-or-uncertain labels, against 17% for random plans of the same budget. Greedy does about the same at this budget, while the exact optimiser is guaranteed best for any budget.

## Responsible use

A "real loss" is a probability, not proof. The plan exists so that people check the doubtful cases in the field before acting on them.
