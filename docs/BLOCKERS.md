# Blockers, deviations and known gaps

These are written down rather than worked around silently. Each item says what is affected and what was done instead.

## Environment

| Item | Effect | What was done |
|---|---|---|
| No GPU (CPU-only laptop, 16 GB RAM) | Full fine-tuning of ViT-L/14 is not feasible | See below |
| Docker was not installed on Windows | Until 21 Dec the Dockerfile had never been built | Docker 29.1.3 was installed inside WSL 2 Ubuntu on 21 Dec. The image built and the container passed health, readiness, data and access checks (`diagnostics/final-check-20261221/docker_check.txt`). `docker-compose.yml` itself was not run |
| GNU make is not installed on the build machine | `Makefile` is unverified here | `make.ps1` provides the same targets on Windows and was run. Both call the same CLI |
| No cloud deployment | Nothing is deployed publicly; no paid services were provisioned (none approved) | Local deployment only |

**What was done about the missing GPU:**
- The last transformer block was fine-tuned on cached inputs, which is identical to end-to-end training of those layers with the earlier blocks frozen (3 epochs, 24 minutes). It reached validation macro-F1 0.949, below the frozen-backbone head (0.956), so the frozen head was kept; the choice used validation data only.
- The Perch 2 encoder stays frozen, with trained heads on top.
- Embedding all photos takes about 2 h on this CPU.

## Data

| Item | Effect | What was done |
|---|---|---|
| No licensed field soundscapes or camera-trap data from the Nilgiris | Field conditions are approximated | See below |
| iNaturalist media is CC BY-NC for many records | Non-commercial research use only | Licence and attribution kept per record; the dataset registry states it |
| Unequal sampling effort (presence-only occurrences) | Suitability is relative, not a probability | Target-group background; percentile outputs; spatial-block cross-validation and an independent eBird test |
| WorldClim climate at 10 arc-minutes (about 18.5 km); elevation at 2.5 arc-minutes (about 4.6 km) | No micro-habitat resolution | Stated in limitations; elevation and season profiles added (an earlier version of this file said 2.5 arc-minutes for climate; the downloaded rasters are `wc2.1_10m_bio_*`) |
| Weather for training records | Open-Meteo history was fetched for a capped number of locations (1,503 calls) | Missing weather is handled by imputers fitted on train, with missing-value indicators |
| Sound species coverage | Only species with at least 25 open-licence recordings in India could be trained | Others are treated as unknown by design |

**What was done about the missing field data:**
- Caltech Camera Traps (CDLA-Permissive-1.0), from different locations, is used for empty-frame and day/night detection.
- ESC-50 provides environmental noise.
- Robustness is measured on synthetic mixtures of real held-out recordings with real noise, labelled synthetic in every report.

## Models

| Item | Effect | What was done |
|---|---|---|
| MegaDetector V6 finds animals (since 22 Dec) | Its training data may include Caltech Camera Traps, so its scores on those frames may be optimistic | MDV6-apa-rtdetr-c (Apache-2.0) runs as ONNX with a pinned checksum (`scripts/export_megadetector.py`, `scripts/setup.py`). It replaced COCO because it scored higher on the validation camera locations: F1 0.83 vs 0.53, exact animal count 81% vs 46%. As an independent check it counted 21 of 23 internet photos from India exactly (COCO: 16). Its threshold (0.6) is fitted on validation locations. Species still come from BioCLIP crops |
| Camera-trap empty frames | The empty-frame model keeps 87.6% of animal frames on test camera locations but calls only 30% of the frames the dataset labels empty "empty" | Half of those labels are wrong: of the 50 validation and test frames labelled empty, 25 show an animal and 8 are unclear when checked by eye (`reports/training/cct_empty_label_audit.json`). On the 17 truly empty frames, 15 are called empty. Frames called noise are still stored and can be reviewed |
| Perch 2 used as ONNX conversion (`justinchuby/Perch-onnx`) | Not the official TensorFlow release | Checksum pinned in `scripts/setup.py`; embeddings validated through downstream accuracy |
| No language model in the loop | Narration is template-based from model values | Deliberate, so no text can contradict the models |
| Privacy blur relies on the COCO person class | Langurs and macaques were boxed as people at 0.53-0.56 on held-out photos; real people below the cut-off would not be blurred | Cut-off 0.6 chosen on 406 held-out photos (`reports/evaluation/privacy_blur.json`): at 0.6, 4 photos with people blurred, 3 false blurs, 3 unclear; vehicles blurred too (1 vehicle photo, a real car). No labelled photo set with people exists, so missed people are not measured. Since 22 Dec, MegaDetector's person boxes are added to COCO's, so blurring is never weaker than before: MegaDetector alone scored the small people in a roadside crowd below 0.6 (0 of 8 blurred in one frame), which is why COCO still runs |
| Distant animals | Animals around 30 px wide are usually not detected, so a frame can be "no animal" although one is visible | Found on the elephant road video (2026-12-20). On 22 Dec MegaDetector boxed the nearer elephants (about 50 px wide) in 8 of its 40 frames (COCO: 2), but still missed the farthest ones (20-30 px), and the crops were too small to name a species ("Animal detected, species uncertain"). Tiled detection is the next fix; not done |
| Sound model coverage and accuracy | 30 species, 666 training recordings, test top-1 76.1% | The 2026-12-20 species extension changed only the photo model; sound errors are unchanged |
| Conformal sets under-cover | At a 90% target, photo sets covered the true species in 84.9% of test photos (12.5% of sets empty) | Reported as measured; empty sets are shown as "no confident species" |
| Night camera-trap frames | Detection is now strong at night (AP50 0.881, day 0.902), but telling empty night frames from animal frames is still weak (empty-frame AUROC 0.583, day 0.896) | Night results are flagged as less reliable in the limitations list |
| Animal counts are per picture | Two animals that overlap can share one box (two fighting peacocks; two elephant calves side by side); a cub on its mother's back can be missed; a strip of ground or a rock is sometimes boxed and shown as "Animal (not sure)" | Exact count on 85.4% of test camera-trap frames (67.5% of frames with 2 or more animals) and 21 of 23 internet photos. Only boxes whose species is clear get a name ("Tiger 1"); the rest are counted as not sure or unfamiliar. Video counts are the most animals in one frame, never a sum. Individuals are never re-identified, so the same animal in two pictures counts in both |

## Security

| Item | Effect | What was done |
|---|---|---|
| Local single-user mode (found 2026-12-21) | Added on 20 Dec so the dashboard would stop asking for a key. It gave admin rights to every request, including requests from other computers and inside the Docker container, and ignored the key a request carried | Since 21 Dec 09:18 full access without a key applies only to requests from this computer (a loopback address). Other addresses need a valid key and get its role. The Docker image sets `ECHOES_OPEN_ACCESS=0`. Since 23 Dec docker-compose sets `all` (no key), which is safe because its port is published on 127.0.0.1 only. Tests: `test_local_full_access_is_only_for_this_computer` |
| `.env` saved with Windows line endings | `docker run --env-file` keeps the carriage return, so inside the container every key ended in an invisible character and could not match (found in the first container check on 21 Dec) | Keys are now trimmed when read (test `test_key_with_trailing_carriage_return_still_works`); the second container check passed with the unchanged file |
| Researcher key too short | The researcher key in `.env` is 8 characters. Keys shorter than 16 characters are ignored, so it is not accepted from other computers (on this laptop no key is needed) | The server now logs the variable's name at start-up, never the key. Fixed on 22 Dec at the owner's request: replaced by a random 43-character key. On this laptop no key is needed |

## Process

- **Novelty test species:** used only for the final reports. All thresholds and method choices use unknown-validation species (enforced in code and checked by tests).
- **Smoke and local profiles:** their reports are flagged `final_metrics_allowed: false` and must not be quoted as results.
- **Pipeline stages:** a stage is reported as done only after its report file exists; the final state of every stage is in [COMPLETION_REPORT.md](COMPLETION_REPORT.md).
- **Background jobs stopped for low memory:** on this 16 GB laptop, long jobs were stopped by the system when memory ran low (the first training trial on 19 Dec, and the evaluation and habitat jobs on the night of 20 Dec). The evaluation saves each section as it finishes, so only unfinished sections were re-run.
- **LightGBM hang (2026-12-21):** habitat-model training once stopped making progress inside LightGBM's parallel section with two copies of the MSVC OpenMP runtime loaded. `extend-ecology` now trains single-threaded (`ECHOES_LGB_THREADS=1`), which takes minutes for a few species; `train-ecology` keeps 3 threads, which completed normally on 19 Dec.
- **Photo degradation sweep stopped again (2026-12-21 07:30):** the evaluation now saves each condition as it finishes, so a re-run continues instead of starting over.
- **WSL and memory:** the WSL virtual machine holds about 0.7 GB of RAM even when idle, so the Docker test runs only when no other heavy job is running.
