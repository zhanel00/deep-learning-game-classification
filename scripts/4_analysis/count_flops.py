"""Forward cost per 224x224 image for every compared model, counted with torch.utils.flop_counter.
Reported as GMACs (multiply-adds), the same convention as torchvision's "GFLOPS" column.
Writes outputs/models/gflops.json: {model_key: gmacs}. CPU only, batch 2.
"""
import json

import open_clip
import torch
from torch.utils.flop_counter import FlopCounterMode

from experiments import MODEL_GRID
from networks import build
from paths import OUT_MODELS

BATCH = 2


def gmacs(forward, x):
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        forward(x)
    return counter.get_total_flops() / 2 / BATCH / 1e9      # FLOP -> MAC, per image


def main():
    x = torch.randn(BATCH, 3, 224, 224)
    out = {}
    for key in MODEL_GRID:
        model, _ = build(key, 11)
        model.train()  # train mode: the fused eval path of nn.MultiheadAttention is not counted by FlopCounterMode
        out[key] = gmacs(model, x)
        print(f"{key:20s} {out[key]:.2f} GMACs", flush=True)
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    out["clip_vitb16"] = gmacs(clip.encode_image, x)
    print(f"clip_vitb16          {out['clip_vitb16']:.2f} GMACs")
    json.dump(out, open(OUT_MODELS / "gflops.json", "w"), indent=1)


if __name__ == "__main__":
    main()
