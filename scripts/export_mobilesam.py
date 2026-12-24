"""Build the two MobileSAM ONNX files ECHOES uses for animal outlines (one-time; the result runs offline).

Model: MobileSAM (Zhang et al. 2023: the Segment Anything decoder with a TinyViT image encoder). Code and weights
Apache-2.0, https://github.com/ChaoningZhang/MobileSAM. It knows no species: given a box, it returns the outline of the
thing in that box. The weight file is loaded as plain tensors (weights_only) and nothing is installed.

  encoder   image [1,3,1024,1024] (long side 1024, normalised, padded right/bottom)  -> embedding [1,256,64,64]
  decoder   embedding, points [N,P,2] and labels [N,P] in the 1024 frame              -> masks [N,4,256,256] logits, iou [N,4]
            labels: 2 and 3 are the two corners of a box, 1 a point on the thing, 0 a point beside it, -1 unused.
            Mask 0 is the one for a box or several points; masks 1 to 3 are part, part and whole for a single point.

  python scripts/export_mobilesam.py --src <folder with mobile_sam/ and weights/mobile_sam.pt>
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

COMMIT = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"
SOURCE = f"https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/{COMMIT}"
WEIGHTS_SHA = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
FILES = ["LICENSE", "weights/mobile_sam.pt"] + [f"mobile_sam/{f}.py" for f in (
    "__init__", "build_sam", "predictor", "automatic_mask_generator", "modeling/__init__", "modeling/common",
    "modeling/image_encoder", "modeling/mask_decoder", "modeling/prompt_encoder", "modeling/sam",
    "modeling/tiny_vit_sam", "modeling/transformer", "utils/__init__", "utils/amg", "utils/onnx", "utils/transforms")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    from echoes.config import MODELS

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=MODELS / "mobilesam")
    a = ap.parse_args(argv)

    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    w = a.src / "weights" / "mobile_sam.pt"
    if sha(w) != WEIGHTS_SHA:
        raise SystemExit(f"weight file checksum {sha(w)} does not match {WEIGHTS_SHA}")
    sys.path.insert(0, str(a.src))
    from mobile_sam.build_sam import build_sam_vit_t

    sam = build_sam_vit_t(None)
    sam.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    sam.eval()
    for p in sam.parameters():
        p.requires_grad_(False)

    class Encoder(nn.Module):
        def forward(self, image):
            return sam.image_encoder(image)

    class Decoder(nn.Module):
        def forward(self, embedding, points, labels):
            pe = sam.prompt_encoder
            sparse = pe.pe_layer._pe_encoding((points + 0.5) / 1024.0)
            lab = labels.unsqueeze(-1)
            sparse = sparse * (lab != -1) + pe.not_a_point_embed.weight * (lab == -1)
            for i in range(pe.num_point_embeddings):
                sparse = sparse + pe.point_embeddings[i].weight * (lab == i)
            dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(points.shape[0], -1, 64, 64)
            masks, iou = sam.mask_decoder.predict_masks(image_embeddings=embedding, image_pe=pe.get_dense_pe(),
                                                        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense)
            return masks, iou

    a.out.mkdir(parents=True, exist_ok=True)
    enc_p, dec_p = a.out / "encoder.onnx", a.out / "decoder.onnx"
    x = torch.rand(1, 3, 1024, 1024)
    pts = torch.tensor([[[100.0, 100.0], [500.0, 600.0]], [[300.0, 50.0], [420.0, 200.0]], [[60.0, 40.0], [0.0, 0.0]]])
    lab = torch.tensor([[2.0, 3.0], [2.0, 3.0], [1.0, -1.0]])
    with torch.no_grad():
        emb = Encoder()(x)
        torch.onnx.export(Encoder(), (x,), str(enc_p), input_names=["image"], output_names=["embedding"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        torch.onnx.export(Decoder(), (emb, pts, lab), str(dec_p), input_names=["embedding", "points", "labels"],
                          output_names=["masks", "iou"], dynamic_axes={"points": {0: "n", 1: "p"}, "labels": {0: "n", 1: "p"},
                                                                       "masks": {0: "n"}, "iou": {0: "n"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
        m, i = Decoder()(emb, pts[:2], lab[:2])
        # the box prompt must give exactly what MobileSAM's own prompt encoder gives
        ref = sam.mask_decoder.predict_masks(image_embeddings=emb, image_pe=sam.prompt_encoder.get_dense_pe(),
                                             sparse_prompt_embeddings=sam.prompt_encoder._embed_boxes(pts[:2].reshape(2, 4)),
                                             dense_prompt_embeddings=sam.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(2, -1, 64, 64))
    e, d = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in (enc_p, dec_p))
    t0 = time.time()
    oe = e.run(None, {"image": x.numpy()})[0]
    t1 = time.time()
    om, oi = d.run(None, {"embedding": oe, "points": pts[:2].numpy(), "labels": lab[:2].numpy()})  # another number than at export
    parity = dict(embedding_max_diff=float(np.abs(oe - emb.numpy()).max()), mask_max_diff=float(np.abs(om - m.numpy()).max()),
                  mask_pixels_differing=int(((om > 0) != (m.numpy() > 0)).sum()), iou_max_diff=float(np.abs(oi - i.numpy()).max()),
                  box_prompt_vs_mobilesam=float((ref[0] - m).abs().max()),
                  encoder_s=round(t1 - t0, 2), decoder_s=round(time.time() - t1, 3))
    card = dict(name="MobileSAM", encoder=dict(file=enc_p.name, sha256=sha(enc_p)), decoder=dict(file=dec_p.name, sha256=sha(dec_p)),
                source=SOURCE, weights_sha256=WEIGHTS_SHA, licence="Apache-2.0",
                credit="MobileSAM, Chaoning Zhang et al. 2023; Segment Anything, Meta AI", opset=17,
                exported=time.strftime("%Y-%m-%dT%H:%M:%S"), parity=parity)
    (a.out / "mobilesam.json").write_text(json.dumps(card, indent=1), encoding="utf8")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
