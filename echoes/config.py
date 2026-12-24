"""Paths, profiles and settings. Heavy data lives outside the repository (and outside OneDrive)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from the git-ignored .env file without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(REPO / ".env")
STORE = Path(os.environ.get("ECHOES_STORE", Path.home() / "echoes-store"))

RAW = STORE / "raw"
PROCESSED = STORE / "processed"
EMB = STORE / "embeddings"
CKPT = STORE / "checkpoints"
REPORTS = STORE / "reports"
MODELS = STORE / "models"
DBDIR = STORE / "db"
LOGS = STORE / "logs"
CACHE = STORE / "cache"
UPLOADS = STORE / "uploads"

MANIFESTS = REPO / "data" / "manifests"
SPLITS = REPO / "data" / "splits"
CONFIGS = REPO / "configs"
DOCS = REPO / "docs"

# Where the practice cache keeps the same public pretrained weights. Only used as a local
# source for hard links, so 2.2 GB of public model files are not downloaded twice.
LOCAL_WEIGHT_SOURCES = [Path.home() / ".cache" / "echoes-models"]

DATABASE_URL = os.environ.get("ECHOES_DATABASE_URL", f"sqlite:///{(DBDIR / 'echoes.db').as_posix()}")

# Western Ghats and the Nilgiris on iNaturalist (verified with /v1/places/autocomplete).
INAT_PLACE_WESTERN_GHATS = 53229
INAT_PLACE_NILGIRIS = 100697
# Peninsular India box used for ecological occurrence data (lat, lon ranges).
ECO_BBOX = dict(lat=(8.0, 21.5), lon=(72.5, 80.5))
NILGIRIS_BBOX = dict(lat=(11.1, 11.7), lon=(76.2, 77.1))


@dataclass
class Profile:
    """How much data to acquire and how hard to train. Smoke metrics are never final results."""

    name: str = "hackathon"
    final_metrics_allowed: bool = True
    known_photo_species: int = 45
    known_sound_species: int = 30
    min_photo_obs: int = 60
    min_sound_obs: int = 25
    photo_obs_per_species: int = 100
    sound_obs_per_species: int = 35
    per_user_cap: int = 8
    unknown_photo_species_per_split: int = 15
    unknown_sound_species_per_split: int = 10
    unknown_photo_obs: int = 30
    unknown_sound_obs: int = 20
    min_unknown_photo_obs: int = 25
    min_unknown_sound_obs: int = 12
    paired_obs_per_species: int = 25
    sound_max_bytes: int = 900_000
    sound_container_max_bytes: int = 2_500_000
    gbif_per_species: int = 1200
    gbif_background: int = 15000
    weather_max_calls: int = 1500
    camera_trap_images: int = 700
    epochs_scale: float = 1.0
    extra: dict = field(default_factory=dict)


def load_profile(name: str | None = None) -> Profile:
    name = name or os.environ.get("ECHOES_PROFILE", "hackathon")
    path = CONFIGS / "profiles" / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"No profile {name!r} at {path}")
    data = json.loads(path.read_text(encoding="utf8"))
    known = {f for f in Profile.__dataclass_fields__}
    extra = {k: v for k, v in data.items() if k not in known}
    p = Profile(**{k: v for k, v in data.items() if k in known})
    p.extra.update(extra)
    return p


def ensure_dirs() -> None:
    for d in (RAW, PROCESSED, EMB, CKPT, REPORTS, MODELS, DBDIR, LOGS, CACHE, UPLOADS, MANIFESTS, SPLITS):
        d.mkdir(parents=True, exist_ok=True)


def extension_lists() -> list[dict]:
    """The approved lists of species added to the first model, oldest first (configs/extension_species*.json)."""
    import json

    return [json.loads(p.read_text(encoding="utf8")) for p in sorted(CONFIGS.glob("extension_species*.json"))]


def added_species() -> list[dict]:
    """Every species of those lists."""
    return [s for doc in extension_lists() for s in doc.get("species", [])]
