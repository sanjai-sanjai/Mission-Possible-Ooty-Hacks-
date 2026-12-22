"""Build the MegaDetector V6 ONNX file ECHOES runs (one-time, needs internet; the result runs offline).

Model: MDV6-apa-rtdetr-c (Microsoft AI for Good Lab, MegaDetector V6). Model-zoo licence Apache-2.0; the weight file
is published in Zenodo record 15398270 under CC BY 4.0. Architecture: RT-DETRv2 with a ResNet-18-vd backbone,
640x640 input, classes 0 animal, 1 person, 2 vehicle. The architecture code is the RT-DETRv2 implementation
(lyuwenyu, Apache-2.0) bundled in the PytorchWildlife 1.3.1 wheel (MIT); this script imports only that folder from an
unpacked wheel and never installs PytorchWildlife (its other dependencies are not needed).

Steps: check the weight file's MD5 against Zenodo, build the model, export model + post-processor to ONNX (opset 17),
compare ONNX Runtime with PyTorch on real images, write a card with checksums and the comparison.

  python scripts/export_megadetector.py --pw-src <unpacked wheel dir> [--weights ...] [--images a.jpg b.jpg]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ZENODO_URL = "https://zenodo.org/records/15398270/files/MDV6-apa-rtdetr-c.pth?download=1"
WEIGHTS_MD5 = "3992888e26f627ee5a4ff9f116be97c3"  # from the Zenodo record's file list
NAME = "MDV6-apa-rtdetr-c"
SIZE = 640


def digest(p: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(pw_src: Path, weights: Path):
    import torch
    import torch.nn as nn

    pkg = pw_src / "PytorchWildlife" / "models" / "detection" / "rtdetr_apache"
    cfg_path = pkg / "rtdetrv2_pytorch" / "configs" / "rtdetrv2" / "rtdetrv2_r18vd_120e_megadetector.yml"
    if not cfg_path.exists():
        raise SystemExit(f"RT-DETRv2 config not found under {pkg}; pass the unpacked PytorchWildlife 1.3.1 wheel")
    sys.path.insert(0, str(pkg))
    try:  # the bundled config module imports TensorBoard for training logs only; inference never uses it
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        import types

        stub = types.ModuleType("torch.utils.tensorboard")
        stub.SummaryWriter = object
        sys.modules["torch.utils.tensorboard"] = stub
    from rtdetrv2_pytorch.src.core import YAMLConfig  # noqa: E402  (bundled Apache-2.0 code)

    # pretrained backbone off: every weight comes from the MegaDetector checkpoint, nothing else is downloaded
    cfg = YAMLConfig(str(cfg_path), PResNet={"pretrained": False})
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.post(self.model(images), orig_target_sizes)

    return Deploy().eval()


def preprocess(path: Path):
    """Exactly what PytorchWildlife does: RGB, resize to 640x640 (PIL bilinear), scale to [0, 1]."""
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("RGB")
    W, H = im.size
    x = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, np.array([[W, H]], np.int64)


def main():
    from echoes.config import MODELS

    ap = argparse.ArgumentParser()
    ap.add_argument("--pw-src", type=Path, required=True, help="unpacked PytorchWildlife-1.3.1 wheel")
    ap.add_argument("--weights", type=Path, default=MODELS / "megadetector" / f"{NAME}.pth")
    ap.add_argument("--out", type=Path, default=MODELS / "megadetector" / f"{NAME}.onnx")
    ap.add_argument("--images", type=Path, nargs="*", default=[])
    a = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch

    if not a.weights.exists():
        raise SystemExit(f"weights missing: download {ZENODO_URL} to {a.weights}")
    md5 = digest(a.weights, "md5")
    if md5 != WEIGHTS_MD5:
        raise SystemExit(f"weight file MD5 {md5} does not match Zenodo ({WEIGHTS_MD5})")
    model = build(a.pw_src, a.weights)
    x0 = torch.rand(1, 3, SIZE, SIZE)
    sz0 = torch.tensor([[SIZE, SIZE]])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.onnx.export(model, (x0, sz0), str(a.out), input_names=["images", "orig_target_sizes"],
                      output_names=["labels", "boxes", "scores"], opset_version=17, do_constant_folding=True,
                      dynamo=False)
    sess = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    parity = []
    for p in a.images:
        x, sz = preprocess(p)
        with torch.inference_mode():
            tl, tb, ts = [t.numpy() for t in model(torch.from_numpy(x), torch.from_numpy(sz))]
        t1 = time.time()
        ol, ob, os_ = sess.run(None, {"images": x, "orig_target_sizes": sz})
        ms = (time.time() - t1) * 1000
        keep = ts[0] >= 0.2
        d = np.abs(tb[0] - ob[0]).max(1)
        # candidates with near-equal scores may swap rank between runtimes: also match each box to the closest
        # box of the same class regardless of order
        free = max(float(np.min(np.abs(ob[0][ol[0] == tl[0][k]] - tb[0][k]).max(1))) for k in range(tb.shape[1]))
        parity.append(dict(image=p.name, boxes_at_0_2=int(keep.sum()), onnx_boxes_at_0_2=int((os_[0] >= 0.2).sum()),
                           labels_equal=bool((tl == ol).all()), max_score_diff=float(np.abs(ts - os_).max()),
                           max_box_diff_px_score_ge_0_05=float(d[ts[0] >= 0.05].max()) if (ts[0] >= 0.05).any() else None,
                           order_free_max_box_diff_px=free, onnx_ms=round(ms)))
        print(parity[-1])
    card = dict(name=NAME, file=a.out.name, sha256=digest(a.out, "sha256"), bytes=a.out.stat().st_size,
                source=dict(weights=ZENODO_URL, weights_md5=md5, weights_sha256=digest(a.weights, "sha256"),
                            code="PytorchWildlife 1.3.1 wheel, rtdetr_apache/rtdetrv2_pytorch (RT-DETRv2, Apache-2.0)"),
                licence="MegaDetector model zoo: Apache-2.0 (MDV6-apa-*); Zenodo record 15398270: CC BY 4.0",
                credit="MegaDetector V6, Microsoft AI for Good Lab (Pytorch-Wildlife)",
                input=dict(name="images", shape=[1, 3, SIZE, SIZE], preprocessing="RGB, PIL bilinear resize to 640x640, /255"),
                outputs="labels [1,300] (0 animal, 1 person, 2 vehicle), boxes [1,300,4] xyxy pixels of the original image, "
                        "scores [1,300]", opset=17, exported=time.strftime("%Y-%m-%dT%H:%M:%S"),
                export_seconds=round(time.time() - t0, 1), parity=parity)
    a.out.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf8")
    print(json.dumps({k: card[k] for k in ("file", "sha256", "bytes")}))


if __name__ == "__main__":
    main()
