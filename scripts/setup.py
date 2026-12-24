"""`make setup`: install dependencies, create the data store, generate local API keys, migrate the database and fetch
the pretrained foundation-model weights (checksum-verified). Safe to re-run: existing keys and files are kept.

Pretrained weights (public, licensed for this use):
  BioCLIP 2      https://huggingface.co/imageomics/bioclip-2      MIT
  Perch 2 (ONNX) https://huggingface.co/justinchuby/Perch-onnx    Apache-2.0 (conversion of google/perch v2)
  Detector       torchvision fasterrcnn_mobilenet_v3_large_fpn     BSD-3-Clause (COCO weights)
  MegaDetector   MDV6-apa-rtdetr-c, Zenodo record 15398270          Apache-2.0 (model zoo) / CC BY 4.0 (record);
                 exported to ONNX by scripts/export_megadetector.py with the RT-DETRv2 code (Apache-2.0) bundled in
                 the PytorchWildlife 1.3.1 wheel (MIT), which is unpacked, never installed
  D-FINE-L       onnx-community/dfine_l_obj365-ONNX (Objects365)     Apache-2.0; finds animals in herds and small ones
  MobileSAM      ChaoningZhang/MobileSAM at a fixed commit            Apache-2.0; animal outlines, exported to ONNX by
                 scripts/export_mobilesam.py
"""
from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

WEIGHTS = [  # (relative path in $ECHOES_STORE/models, hub repo, file, sha256)
    ("bioclip2/open_clip_config.json", "imageomics/bioclip-2", "open_clip_config.json",
     "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8"),
    ("bioclip2/open_clip_model.safetensors", "imageomics/bioclip-2", "open_clip_model.safetensors",
     "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"),
    ("perch2/perch_v2.onnx", "justinchuby/Perch-onnx", "perch_v2.onnx",
     "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f"),
    ("perch2/labels.csv", "justinchuby/Perch-onnx", "labels.csv",
     "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057"),
]
DETECTOR_SHA = "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533"
MD_ONNX_SHA = "1df3980e4403dd38265bc27203f8f6c82456741b51a3f7324a9be2bd0acc95d0"  # sha256 of the exported ONNX used for the reports (torch 2.14.1, opset 17)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def step(msg):
    print(f"\n== {msg}", flush=True)


def install(dev: bool):
    step("installing Python dependencies")
    req = REPO / ("requirements-dev.txt" if dev else "requirements.txt")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req), "--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.check_call(cmd)


def env_file():
    step("local configuration (.env, git-ignored)")
    env = REPO / ".env"
    have = {}
    if env.exists():
        for line in env.read_text(encoding="utf8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                have[k.strip()] = v.strip()
    add = {}
    for role in ("ADMIN", "RESEARCHER"):
        k = f"ECHOES_{role}_KEY"
        if not have.get(k):
            add[k] = secrets.token_urlsafe(32)
    if "ECHOES_STORE" not in have and "ECHOES_STORE" not in os.environ:
        add["ECHOES_STORE"] = str(Path.home() / "echoes-store")
    if add:
        with open(env, "a", encoding="utf8") as f:
            for k, v in add.items():
                f.write(f"{k}={v}\n")
        print(f"added {', '.join(add)} to {env}. Keys are shown once here and stored only in .env:")
        for k, v in add.items():
            if k.endswith("_KEY"):
                print(f"  {k} = {v}")
    else:
        print(".env already complete; keys unchanged")


def store_and_db():
    step("data store and database")
    from echoes import db
    from echoes.config import STORE, ensure_dirs

    ensure_dirs()
    db.init_db()
    print(f"store {STORE}; database migrated to head")


def weights(skip_download: bool):
    step("pretrained foundation-model weights")
    from echoes.config import MODELS

    for rel, repo, fname, want in WEIGHTS:
        p = MODELS / rel
        if p.exists() and sha256(p) == want:
            print(f"ok       {rel}")
            continue
        if skip_download:
            print(f"MISSING  {rel} (run without --no-download, or place it manually from https://huggingface.co/{repo})")
            continue
        from huggingface_hub import hf_hub_download

        p.parent.mkdir(parents=True, exist_ok=True)
        got = Path(hf_hub_download(repo, fname, local_dir=str(p.parent)))
        if got != p:
            got.replace(p)
        h = sha256(p)
        if h != want:
            print(f"WARNING  {rel}: checksum {h[:12]} differs from the pinned {want[:12]}; the upstream file changed. "
                  "Results in the reports were produced with the pinned file.")
        else:
            print(f"fetched  {rel} (checksum verified)")
    os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
    det = MODELS / "torch" / "hub" / "checkpoints" / "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
    if not det.exists() and not skip_download:
        from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights

        FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1.get_state_dict(progress=True)
    if det.exists():
        print("ok       detector" if sha256(det) == DETECTOR_SHA else "WARNING  detector checksum differs")
    else:
        print("MISSING  detector weights")


def megadetector(skip_download: bool):
    """MegaDetector V6 ONNX: download the weights (MD5 checked against Zenodo), unpack the PytorchWildlife wheel into
    a temporary folder for its RT-DETRv2 code, export and compare ONNX with PyTorch (scripts/export_megadetector.py)."""
    step("MegaDetector V6 (camera-trap animal / person / vehicle detector)")
    import tempfile
    import urllib.request
    import zipfile

    from echoes.config import MODELS

    onnx = MODELS / "megadetector" / "MDV6-apa-rtdetr-c.onnx"
    if onnx.exists():
        h = sha256(onnx)
        print("ok       megadetector" if h == MD_ONNX_SHA else
              f"ok       megadetector (checksum {h[:12]} differs from the pinned {MD_ONNX_SHA[:12]}: exported with another "
              "torch version; the parity check is in MDV6-apa-rtdetr-c.json)")
        return
    if skip_download:
        print("MISSING  megadetector (run without --no-download); ECHOES keeps the COCO detector until it is built")
        return
    sys.path.insert(0, str(REPO / "scripts"))
    import export_megadetector as ex

    w = MODELS / "megadetector" / "MDV6-apa-rtdetr-c.pth"
    w.parent.mkdir(parents=True, exist_ok=True)
    if not w.exists():
        req = urllib.request.Request(ex.ZENODO_URL, headers={"User-Agent": "EchoesSetup/1.0 (offline wildlife monitor)"})
        with urllib.request.urlopen(req, timeout=60) as r, open(w.with_suffix(".part"), "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        w.with_suffix(".part").replace(w)
    if ex.digest(w, "md5") != ex.WEIGHTS_MD5:
        print("WARNING  megadetector weights MD5 differs from Zenodo; not exported")
        return
    with tempfile.TemporaryDirectory() as t:
        subprocess.check_call([sys.executable, "-m", "pip", "download", "PytorchWildlife==1.3.1", "--no-deps", "-d", t])
        whl = next(Path(t).glob("*.whl"))
        src = Path(t) / "src"
        zipfile.ZipFile(whl).extractall(src)
        subprocess.check_call([sys.executable, str(REPO / "scripts" / "export_megadetector.py"), "--pw-src", str(src)])
    print("fetched  megadetector" + (" (checksum verified)" if sha256(onnx) == MD_ONNX_SHA else ""))


def _fetch(url: str, to: Path):
    import urllib.request

    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "EchoesSetup/1.0 (offline wildlife monitor)"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
    part.replace(to)


def finder_and_outlines(skip_download: bool):
    """D-FINE-L (animal finder) and MobileSAM (outlines). Without them ECHOES still runs with MegaDetector's boxes."""
    step("animal finder (D-FINE-L) and outlines (MobileSAM)")
    import tempfile

    from echoes.ml.vision import finder, segment

    if finder.FILE.exists():
        print("ok       d-fine" if sha256(finder.FILE) == finder.SHA256 else "WARNING  d-fine checksum differs from the pinned one")
    elif skip_download:
        print("MISSING  d-fine (run without --no-download)")
    else:
        _fetch(finder.URL, finder.FILE)
        if sha256(finder.FILE) != finder.SHA256:
            finder.FILE.unlink()
            print("WARNING  d-fine: the downloaded file does not match the pinned checksum; removed, not used")
        else:
            print("fetched  d-fine (checksum verified)")
    if segment.available():
        print("ok       mobilesam")
    elif skip_download:
        print("MISSING  mobilesam (run without --no-download)")
    else:
        sys.path.insert(0, str(REPO / "scripts"))
        import export_mobilesam as ex

        with tempfile.TemporaryDirectory() as t:
            for f in ex.FILES:
                _fetch(f"{ex.SOURCE}/{f}", Path(t) / f)
            # the export script refuses a weight file whose checksum differs
            subprocess.check_call([sys.executable, str(REPO / "scripts" / "export_mobilesam.py"), "--src", t])
        print("fetched  mobilesam (exported to ONNX)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    if not a.no_install:
        install(a.dev)
    env_file()
    from echoes import config  # noqa: F401  (loads .env)
    store_and_db()
    weights(a.no_download)
    megadetector(a.no_download)
    finder_and_outlines(a.no_download)
    print("\nNext: make data-download, then the stages in README.md (or `make all`).")


if __name__ == "__main__":
    main()
