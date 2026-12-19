"""Shared helpers for the domain-gap analysis (web screenshots vs phone-DEV photos).

Model: runs/pilot_v3c_s0, the pilot ConvNeXt-T (screen-aug, corner mask) on which the gap was first studied.
Data and preprocessing come from repo/src/data.py; phone DEV rows only (data.dev_rows never returns test rows).
"""
import json

import torch
from torch import nn
from torchvision import models, transforms

from data import IMG_SIZE, MEAN, OOD, RESIZE_RATIO, SHORT, STD, dev_rows, load_dev, load_web, mask_corner  # noqa: F401
from data import web_rows as _web_rows
from metrics import confusion_matrix, macro_f1 as _macro_f1
from paths import LABELS, OUT_GAP as OUT, PHONE, PHONE_SPLIT, RUNS, TD, WEB_SPLIT  # noqa: F401

RUN = RUNS / "pilot_v3c_s0"

# data.eval_transform split in two, so the analysis can change the image between cropping and normalising
crop = transforms.Compose([transforms.Resize(round(IMG_SIZE * RESIZE_RATIO)), transforms.CenterCrop(IMG_SIZE)])
to_t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def classes():
    return json.load(open(RUN / "metrics.json", encoding="utf-8"))["classes"]


def web_rows(split):
    return _web_rows(split)


def model_input(img, mask=True):
    """PIL image -> normalised tensor exactly as in evaluation (mask, resize, centre crop)."""
    img = img.copy()
    if mask:
        img = mask_corner(img)
    return to_t(crop(img))


def load_model(run=RUN):
    """The pilot runs were saved as convnext_tiny_pilot.pt (the later runs as model.pt, see networks.load_trained)."""
    m = models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(classes()))
    m.load_state_dict(torch.load(run / "convnext_tiny_pilot.pt", map_location="cpu"))
    return m.cuda().eval()


@torch.no_grad()
def forward(model, x):
    """x: (B, 3, 224, 224) on cuda -> (logits, 768-d embedding before the last Linear)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.classifier[:2](model.avgpool(model.features(x)))
        logits = model.classifier[2](emb)
    return logits.float(), emb.float()


def photographer(file):
    return {"me": "A", "friend": "B"}[file.split("/")[0]]


def content_type(file):
    """Scene type from the folder name, e.g. 'me/skyrim/03_dialogue ...' -> 'dialogue'."""
    parts = file.split("/")
    if parts[1] == OOD:
        return "ood"
    return parts[2].split(" ")[0].split("_", 1)[1]


def macro_f1(y, p, k):
    """(macro-F1, confusion matrix), as the gap scripts expect."""
    return _macro_f1(y, p, k)[0], confusion_matrix(y, p, k)