<div align="center">

<img src="docs/assets/banner.webp" alt="ECHOES, Beyond the Canopy: AI that watches and listens to the forest, names each animal, and says so when it is not sure" width="100%" />

<br /><br />

<img src="https://img.shields.io/badge/Python-3.10-17503f?style=flat-square&logo=python&logoColor=white" alt="Python 3.10" />
<img src="https://img.shields.io/badge/FastAPI-17503f?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
<img src="https://img.shields.io/badge/PyTorch-CPU_only-17503f?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch, CPU only" />
<img src="https://img.shields.io/badge/ONNX_Runtime-17503f?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime" />
<img src="https://img.shields.io/badge/Three.js-17503f?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
<img src="https://img.shields.io/badge/tests-224-5746c6?style=flat-square" alt="224 tests" />

**[What it does](#what-it-does)** &nbsp;·&nbsp; **[Counting](#several-species-in-one-picture)** &nbsp;·&nbsp; **[Unknown patterns](#unknown-patterns)** &nbsp;·&nbsp; **[Screens](#screens)** &nbsp;·&nbsp; **[How it works](#how-it-works)** &nbsp;·&nbsp; **[Ghost Lens](#ghost-lens)** &nbsp;·&nbsp; **[Results](#results)** &nbsp;·&nbsp; **[Run it](#run-it)** &nbsp;·&nbsp; **[Docs](#documentation)**

</div>

## What it does

ECHOES is a wildlife monitoring app for the Western Ghats. Give it a photo, a video, a sound or a live phone camera. It finds the animals, names them and counts them, all on one ordinary laptop.

<img src="docs/assets/counting.webp" alt="Animation: ECHOES marks each animal in four photos one by one while the count for each species goes up, for example 3 common mynas and 4 house crows" width="100%" />

When it is not sure, it says so instead of guessing.

<img src="docs/assets/real-answer.webp" alt="A forest pond photo where ECHOES marked three peafowl, two chital and one animal it is not sure about, next to the four possible answers: known animal, unfamiliar animal, not sure, no animal" width="100%" />

It was built to answer three questions:

| The problem | What ECHOES does |
| :--- | :--- |
| **We learn too late** that a dangerous animal is near | Phones become live forest cameras, and an alarm sounds when a tiger or another listed animal is seen |
| **Is the animal really gone**, or did the recorder miss it? | Ghost Lens separates real losses from recorder faults |
| **Where should we look first?** | A 3D map, a searchable history and a field-check plan show where to start |

<img src="docs/assets/numbers.png" alt="92 species named from photos, 30 species named from sounds, 91.4% of test photos named right, 76.1% of test sounds named right, 0 cloud services or LLMs used to identify" width="100%" />

## Several species in one picture

ECHOES marks every animal it finds, gives each species its own colour and counts each one separately: "Chital 1, Chital 2, House Crow 1". It does the same in videos and on the live camera.

<img src="docs/assets/several-species.webp" alt="Six photos with a box around each animal and a count per species: 3 peafowl and 2 chital; 3 mynas and 4 crows; 3 chital and 1 crow; 1 chital and 1 sambar; 2 wild boar and 1 sambar with 3 animals left unnamed; 2 gaur with 1 not sure" width="100%" />

These are real answers from 22 December, mistakes included. Across 12 group photos with 80 clearly visible animals, compared with a count made by eye (not by an expert):

| Named right | Found, but not named | Named wrong | Missed |
| :---: | :---: | :---: | :---: |
| **49** | 14 | 3 | 14 |

Packed herds and animals hidden in grass are the hardest. In a video, the count is the most animals seen at one moment, so the same animal is not counted twice.

## Unknown patterns

What if ECHOES meets an animal it was never taught? It does not force a name on it.

<img src="docs/assets/unknown-patterns.webp" alt="Animation in five steps: a grey langur is compared with every known animal, found too different and marked unfamiliar, grouped with four similar photos, shown beside its closest known animals, and passed to an expert" width="100%" />

1. **Compare** it with every animal ECHOES knows.
2. **Refuse a name** if it is too different from all of them.
3. **Group** the unknown photos and sounds that look or sound alike.
4. **Show the closest known animals** as a clue.
5. **Pass the group to an expert**, the most important first. Once an expert names it, ECHOES can be taught that animal.

The five langur photos above are a real group from ECHOES, of a species it was never taught. A group is a lead to check, not proof of a new species.

## Screens

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screens/map-3d.webp" alt="3D satellite map of the Nilgiris with animal sightings and gold areas around threatened species" width="100%" />
      <br /><b>3D map.</b> Sightings on the real mountains. Threatened animals show only as a rough gold area.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screens/ghost-landscape.webp" alt="Drawn 3D landscape with three forest regions, showing 153 real losses and 164 ghosts" width="100%" />
      <br /><b>Ghost Landscape.</b> All 120 survey sites. Switch between what the recorders say and our best estimate.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screens/ghost-lens.webp" alt="Ghost Lens page: 153 really gone, 104 hidden losses, 164 only ghosts, 91% right on hidden answers" width="100%" />
      <br /><b>Ghost Lens.</b> Enter what the recorders reported at a new site and get an answer at once.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screens/species.webp" alt="Species page with photo cards for leopard, elephant, tiger, sambar and other animals" width="100%" />
      <br /><b>Species.</b> A page for each animal, with its photo, conservation status and sources.
    </td>
  </tr>
</table>

The app also has **Live camera**, **Center Hub** (up to 9 phones on one screen), **History**, **Alerts** and **Unknown patterns**. The [guide](docs/GUIDE.md#dashboard--features) covers every page.

## How it works

<img src="docs/assets/architecture.png" alt="ECHOES architecture: pictures, sounds and place are analysed and weighed together into four answers; unfamiliar animals are grouped and reach an expert; Ghost Lens checks survey data; everything runs on one laptop" width="100%" />

1. **Find.** MegaDetector and D-FINE find each animal, and MobileSAM outlines it. Sounds are cut into 5-second pieces.
2. **Name.** BioCLIP 2 (photos) and Perch 2 (sounds), each with a layer we trained, suggest a species.
3. **Check.** A habitat model asks whether that animal could live there, then all the evidence is weighed together.
4. **Answer.** ECHOES gives a name only when it is sure enough. Unfamiliar animals are grouped with look-alikes for an expert.

No LLM makes any prediction or explanation. The 12 agents and the exact decision rules are in the [guide](docs/GUIDE.md#architecture).

## Ghost Lens

*Bonus mission: The Ghost Population.* Forest recorders get switched off, and new software can raise false alarms. A simple count then shows animals disappearing that are still there, or hides ones that are gone. Ghost Lens corrects for this.

<img src="docs/assets/ghost-lens-chart.png" alt="Bar chart. Animal present or not: Ghost Lens 91.5% right, simple counting 74.2%. Flagged losses that are real: 83% against 35%. Real losses found: 64% against 27%." width="100%" />

Across all 120 sites it estimates **153 real losses, 104 of them hidden** from simple counting. On the 60 sites whose answers were kept from us, the figures are 91 and 64. It still misses about a third of real losses, which the [model card](docs/ghost/MODEL_CARD.md) explains.

[How Ghost Lens works](docs/ghost/README.md) &nbsp;·&nbsp; [All results](docs/ghost/RESULTS.md) &nbsp;·&nbsp; [Demo script](docs/ghost/DEMO.md)

## Results

All scores come from photos, sounds and sites the models did not train on.

| Task | Score | Tested on |
| :--- | :--- | :--- |
| Name the animal in a photo | **91.4%** right | 1,532 photos, 92 species |
| Name the animal in a sound | **76.1%** right | 188 recordings, 30 species |
| Find animals in camera-trap pictures | **0.885** AP@0.5 | Caltech Camera Traps, unseen locations |
| Tell animal sounds from noise | **0.987** AUROC | Held-out recordings and ESC-50 noise |
| Spot a species it has never seen, in photos | **0.867** AUROC | Species kept out of training |
| Spot a species it has never seen, in sounds | **0.817** AUROC | Species kept out of training |

> [!NOTE]
> The photo scores are for the newest model (24 December). The [`checkpoints/`](checkpoints/) folder holds the earlier photo model, which knows 83 species and scores 90.2%.

**Known limits.** Sound is weaker than photos. Very blurred, dark or tiny animals are often answered "not sure". Groups of unknown animals are leads for an expert, not new species, and no expert has checked them yet. More in [Blockers](docs/BLOCKERS.md) and [Experiment results](docs/EXPERIMENT_RESULTS.md).

## Run it

You need **Python 3.10** and about **25 GB** of free disk. No graphics card is needed.

**Windows (PowerShell)**

```powershell
git clone https://github.com/sanjai-sanjai/Mission-Possible-Ooty-Hacks-.git
cd Mission-Possible-Ooty-Hacks-
.\make.ps1 setup        # installs packages and downloads the public models

# copy in our trained models (first install only: this replaces the model registry)
New-Item -ItemType Directory -Force "$HOME\echoes-store\checkpoints" | Out-Null
Copy-Item .\checkpoints\* "$HOME\echoes-store\checkpoints" -Recurse -Force

.\make.ps1 ghost        # prepares Ghost Lens, about 30 seconds
.\make.ps1 run          # then open http://127.0.0.1:8000
```

<details>
<summary><b>macOS and Linux</b></summary>

```bash
git clone https://github.com/sanjai-sanjai/Mission-Possible-Ooty-Hacks-.git
cd Mission-Possible-Ooty-Hacks-
make setup

# first install only: this replaces the model registry
mkdir -p "$HOME/echoes-store/checkpoints"
cp -r checkpoints/* "$HOME/echoes-store/checkpoints/"

make ghost
make run
```

</details>

Stop the app with `.\make.ps1 stop` or `make stop`. For Docker, the 3D terrain download and retraining, see the [guide](docs/GUIDE.md#more-ways-to-run-it).

## Privacy and safety

- **Runs locally.** Photos, sounds and results stay on your computer.
- **People are blurred** in the pictures it shows.
- **Rare animals are protected.** Threatened species are shown as a rough area, not an exact point, unless the owner turns this off on their own computer.
- **Remote access needs a key.** Only the computer running ECHOES gets in without one.

## Documentation

| Read this | To find |
| :--- | :--- |
| [Guide](docs/GUIDE.md) | Every page, agent, command and setting |
| [Architecture](docs/ARCHITECTURE.md) | How the system is designed |
| [Ghost Lens](docs/ghost/README.md) | The bonus mission, step by step |
| [Experiment results](docs/EXPERIMENT_RESULTS.md) | Every measured number |
| [Models](docs/MODEL_REGISTRY.md) and [datasets](docs/DATASET_REGISTRY.md) | Versions, sources and licences |
| [Requirements](docs/REQUIREMENTS_TRACEABILITY.md) | Where each part of the brief was met |
| [Completion report](docs/COMPLETION_REPORT.md) | What is done, partly done and not done |

## Team Mission Possible

**Sanjai, Pranavi, Iniya and Chandralekha**<br />
Sri Krishna College of Engineering and Technology

## Credits

Built on BioCLIP 2, Perch 2, MegaDetector, D-FINE and MobileSAM, with open data from iNaturalist, GBIF, eBird, ESC-50 and Caltech Camera Traps. Photo and map credits for this page are in [docs/assets/CREDITS.md](docs/assets/CREDITS.md). Many photos and the satellite map allow **non-commercial use only**.
