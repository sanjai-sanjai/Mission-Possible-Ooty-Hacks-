# Ghost Lens: 3-minute demo

Before you start:
1. Run `.\make.ps1 ghost`, then `.\make.ps1 run`.
2. Open `http://127.0.0.1:8000/#/ghost`. Everything works without internet.

| Time | Show | Say |
|---|---|---|
| 0:00 | The Ghost Lens page, the four numbers (they count all 120 sites) | "The survey changed under the animals: recorders were switched off more often, and the new F2 firmware doubles false alarms. So a naive count lies. Ghost Lens finds **91 real losses** on the 60 BLIND sites. **64 of them are hidden**: the species is gone, but false alarms keep 'detecting' it. 30 apparent losses and 47 apparent arrivals are ghosts." |
| 0:25 | Open **Losses by region**, South | "The naive count says South went **up 13 points**. Corrected, it went **down 3**. 79% of South's change in the count is ghosts." |
| 0:45 | Open **Why simple counting misleads**, choose SP01 South | "This waterfall splits the count's change exactly into real change, recorder uptime, firmware and conditions. For SP01 in South, the count rose 10 points, but the animals declined 17 points. The firmware alone added 23 points of detections." |
| 1:10 | Same section, old software against new | "How do we know F2 is the problem without any truth? We compare the same site, wave, species and modality on F1 and on F2: 1,590 twin pairs on BLIND sites. F2 detects **3.4 points more** (95% CI 1.9 to 5.0). Our model, trained only on CAL sites, predicts 4.8, inside that interval." |
| 1:35 | Open `#/ghost/SITE-110` | "SITE-110 is a calibration site, so we know the truth. The detector 'found' SP01 six times in W2 and W3, all on F2. Ghost Lens says real loss. The held-out model, which never saw this site's truth, says 55% loss. The true story is **1100**: present, present, gone, gone." |
| 2:05 | Open **How we know, and what it cannot do** | "On CAL sites hidden fold by fold: presence right **91.5% vs 74.2%** for naive counting. Trends pointing the wrong way: **0 of 30 vs 10**. Losses flagged that are real: 83% vs 35%. And we list our weaknesses: loss recall is 64%, gains are harder." |
| 2:30 | Open **Where to check first**, drag the slider | "The uncertain cases become a field plan: 30 units buy 19 BLIND sites, with at least 2 per region, chosen by an exact optimiser. It removes 39% of all the doubt. Move the slider and it re-plans live." |
| 2:50 | Open **Problems found in the data** | "Underneath: 19,656 data fixes in 10 rules, 14 of 14 checks passed, and switched-off recorders are never counted as 'not detected'. One command, 30 seconds, offline." |

## Live proof that it is a model (30 seconds)

Open `http://127.0.0.1:8000/#/ghost/try`.

1. Click **Recorders switched off later**. Counting says "it looks gone"; the model says ghost decline.
2. Click **Recorders on, but silent later**. Counting says exactly the same; the model now says real loss.
3. Let a judge tap any squares. The answer is calculated on the spot by the saved model.

## If asked

- **"Did you use the BLIND truth?"** There is none in the data, and the code checks that no BLIND site ever enters the truth table (`blind_truth_used: false` in the report, plus a test).
- **"Why 16 stories?"** Four waves, present or absent in each: 2⁴ = 16 possible histories. We compute the probability of every one exactly, so a "real loss" is the total probability of stories 1000, 0100 and 1100.
- **"Why not just drop F2 visits?"** Because South ran only F2 in W2 and W3. Dropping them would leave South with no late data. The model corrects for F2 instead.
- **"How sure is 'Uncertain'?"** Its chance of a real loss or of a real gain is between 20% and 50%, so the evidence is mixed. These cases are what the field plan sends people to check.
