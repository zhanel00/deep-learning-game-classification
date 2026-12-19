"""Models: build a pretrained network with a new 11-class head, load a trained run, and predict.

`predict` is the ONLY inference function of the project: training saves its predictions with it, and the notebook
uses it for embeddings and new photos, so every number comes from the same preprocessing and the same forward pass.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models as tv


def build(name, n_classes):
    """Pretrained backbone + a new linear head with n_classes outputs. Returns (model, parameters of the head)."""
    if name == "scratch_resnet18":                       # the from-scratch baseline: no pretrained weights
        m = tv.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        head = m.fc
    elif name == "resnet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        head = m.fc
    elif name == "efficientnet_v2_s":
        m = tv.efficientnet_v2_s(weights=tv.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        head = m.classifier[1]
    elif name == "convnext_tiny":                        # the chosen model
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.DEFAULT)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
        head = m.classifier[2]
    elif name == "regnet_y_3_2gf":
        m = tv.regnet_y_3_2gf(weights=tv.RegNet_Y_3_2GF_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        head = m.fc
    elif name == "vit_b_16":
        m = tv.vit_b_16(weights=tv.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
        head = m.heads.head
    elif name == "swin_t":
        m = tv.swin_t(weights=tv.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, n_classes)
        head = m.head
    elif name == "dinov2_vits14":                        # self-supervised ViT-S/14 (LVD-142M) from timm
        import timm
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=n_classes, img_size=224)
        head = m.head
    else:
        raise ValueError(f"unknown model: {name}")
    return m, list(head.parameters())


def load_trained(run_dir, device="cuda"):
    """Rebuild the network of a finished run and load its weights. Returns (model in eval mode, class names, args)."""
    run_dir = Path(run_dir)
    info = json.load(open(run_dir / "metrics.json"))
    model, _ = build(info["args"]["model"], len(info["classes"]))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.to(device).eval(), info["classes"], info["args"]


def _convnext_forward(model, x):
    """ConvNeXt forward that also returns the 768-d embedding before the last linear layer."""
    emb = model.classifier[:2](model.avgpool(model.features(x)))   # LayerNorm + Flatten
    return model.classifier[2](emb), emb


@torch.no_grad()
def predict(model, data, batch_size=64, workers=4, embeddings=False):
    """Softmax probabilities for every item of `data` (a Dataset, or a ready DataLoader), bf16 on the GPU like training.
    With embeddings=True (ConvNeXt only) also returns the 768-d embeddings."""
    model.eval()
    if isinstance(data, DataLoader):
        loader = data
    else:
        loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    device = next(model.parameters()).device             # cuda in the project; cpu also works (then in float32)
    probs, embs = [], []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if embeddings:
                logits, emb = _convnext_forward(model, x)
                embs.append(emb.float().cpu())
            else:
                logits = model(x)
        probs.append(logits.float().softmax(1).cpu())
    probs = torch.cat(probs).numpy()
    return (probs, torch.cat(embs).numpy()) if embeddings else probs


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def save_predictions(path, classes, val_rows, val_prob, dev_rows, dev_prob):
    """preds.npz: the file every analysis reads (web val + phone DEV only)."""
    c2i = {c: i for i, c in enumerate(classes)}
    np.savez_compressed(path, classes=np.array(classes),
                        val_prob=val_prob, val_y=np.array([c2i[r["class"]] for r in val_rows]),
                        val_path=np.array([r["path"] for r in val_rows]),
                        val_source=np.array([r["source"] for r in val_rows]),
                        dev_prob=dev_prob, dev_file=np.array([r["file"] for r in dev_rows]),
                        dev_class=np.array([r["class"] for r in dev_rows]))
