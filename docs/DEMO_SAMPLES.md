# Demo samples (2026-12-20)

Real held-out records run through the live analysis path (`POST /api/observations`, the same path as the upload box)
with the extended vision model `v20261220-080520` (83 species), novelty policy `v20261220-081638` and the fusion model
`v20261220-085529` switched on for the demo. Each record is the first of its kind by observation id, so none was picked
by its result. The one exception is the second photo + sound record, run because the first one used only its sound
(see row 6). Every result below is the actual output, wrong ones included.

**How to run one:** open **8 Live camera** → *Upload a video, photos or a sound recording* → choose the file(s) listed
(photo and sound together for rows 6–7) → **Analyse**. These files were already analysed once, so the box says
*"These files were already analysed"*: click **Analyse again anyway**. To see a stored result without re-running, paste
the observation id into the search box at the top, or open `http://127.0.0.1:8000/#/obs/<id>`.

Files are under `C:\Users\sanja\echoes-store\raw\`.

| # | Example | File(s) | Observation id | Actual result | Correct? |
|---|---|---|---|---|---|
| 1 | Newly added species, test photo (iNat 400706178, Asian Elephant) | `inat/photos/735370330.jpg` | `obs-68eeb76194a64ba6` | **Known species: Asian Elephant**, 98.3% (photo alone 98.9%) | Yes |
| 2 | Original species, test photo (iNat 410044758, Bonnet Macaque) | `inat/photos/754126582.jpg` | `obs-abfae973b1694b1d` | **Known species: Bonnet Macaque**, 100.0% | Yes |
| 3 | Known bird sound, test (iNat 180581795, Shikra) | `inat/sounds/801588.wav` | `obs-ee0e84df7d36415b` | **Known species: Shikra**, 91.4% (sound alone 99.8%) | Yes |
| 4 | ESC-50 fold 5 noise clip (rain) | `esc50/audio/5-181766-A-10.wav` | `obs-eaf6ce87febc4e29` | **Environmental noise / false detection**, no species | Yes |
| 5 | Unknown-test species photo (iNat 129353812, Gray-breasted Prinia, not in any model) | `inat/photos/219812498.jpeg` | `obs-d0738a0b63a840c8` | **Ambiguous / insufficient evidence**, no species named (top guess shown in the evidence card: Forest Elephant 68%) | Partly: not named wrongly, but not flagged as *unfamiliar* either; the top guess is far off |
| 6 | Photo + sound, same event (iNat 116000054, Greater Coucal) | `inat/photos/195781243.jpeg` + `inat/sounds/429344.m4a` | `obs-2d932934d8af41e0` | **Known species: Purple Sunbird**, 84.9%. The photo was judged noise (House Crow 28%), so fusion used the sound only; the sound model ranked Greater Coucal second (12%) | **No**: wrong species (sound-model error; Greater Coucal is not in the image model) |
| 7 | Photo + sound, same event (iNat 140030405, Rufous Treepie) | `inat/photos/239629154.jpeg` + `inat/sounds/561150.m4a` | `obs-5193bfdedf8a4cb8` | **Known species: Rufous Treepie**, 99.9%, fused from image + audio (photo alone *ambiguous*, 71.7%; sound alone 98.2%) | Yes: this is the fusion example |

Notes
- Confidence is the calibrated probability shown in the app; nothing was rounded up or edited.
- In row 6 the wrong name comes from the sound model, which this work did not change (its own test top-1 is 76%).
- Raw outputs: `C:\Users\sanja\echoes-store\diagnostics\phase5-tests\demo_results_first6.json` and
  `demo_results_pair2.json` (script: `demo_samples.py`).
- Re-run on 21 Dec at 09:04, after the demo records were refreshed with the current models: all 7 rows gave the same
  decision, species and confidence as above (row 6 still wrong). Each run took 4–32 s. Output:
  `C:\Users\sanja\echoes-store\diagnostics\final-check-20261221\demo_rehearsal.json`.
