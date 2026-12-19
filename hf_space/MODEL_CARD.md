---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: image-classification
tags: [image-classification, convnext, video-games, domain-shift, course-project]
---

# dssc5113-game-cls: which game is on the screen (DRAFT)

ConvNeXt-T that predicts which of 11 video games a photo or screenshot shows. Course project (DSSC5113, deep
learning). Main question of the project: how much accuracy is lost when a model trained on clean web screenshots
is used on phone photos of a screen (moiré, glare, angle, frame of the monitor).

## Classes
Baldur's Gate 3, Genshin Impact, Honkai: Star Rail, Metaphor: ReFantazio, The Elder Scrolls IV: Oblivion,
Onimusha: Way of the Sword, Pathfinder: Wrath of the Righteous, Persona 3 Reload, Persona 5 Royal,
Phantom Blade Zero, The Elder Scrolls V: Skyrim.

## Model and training
* torchvision `convnext_tiny` (ImageNet-1k weights), new 11-way linear head; 27.8 M parameters, 106 MB.
* AdamW (lr 1e-4, weight decay 0.05), linear warm-up + cosine, 10 epochs, batch 64, bf16, 224 px.
* Augmentation: random resized crop, flip, colour jitter, light blur/JPEG. The bottom-right corner is painted grey in
  every image (watermarks, player UIDs), so the model cannot use it.
* Chosen from 8 architectures (ResNet-50, EfficientNetV2-S, RegNetY-3.2GF, ViT-B/16, Swin-T, DINOv2 ViT-S/14,
  CLIP linear probe, ResNet-18 from scratch) by macro-F1 on the phone **dev** set; then 11 hyper-parameter variants
  were tried, none beat the baseline.
* This file: seed 0 of the final run on split v3 (`nb_20261219_1929_v3_convnext_tiny_lr0.0001_s0`).

## Files and usage
* `model.pt`: PyTorch state dict for `torchvision.models.convnext_tiny` with `classifier[2] = nn.Linear(768, 11)`.
* `model.onnx`: the same weights exported to ONNX (input `1x3x224x224`, output logits). Used by the browser demo
  [Zhanel00/dssc5113-game-demo](https://huggingface.co/spaces/Zhanel00/dssc5113-game-demo).
* `config.json`: class order, display names, temperature T and threshold τ.

```python
import json, torch
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision import models

cfg = json.load(open(hf_hub_download("Zhanel00/dssc5113-game-cls", "config.json")))
m = models.convnext_tiny(weights=None)
m.classifier[2] = nn.Linear(768, len(cfg["classes"]))
m.load_state_dict(torch.load(hf_hub_download("Zhanel00/dssc5113-game-cls", "model.pt"), map_location="cpu"))
# preprocessing: grey corner (x >= 84 %, y >= 88 %), Resize(256), CenterCrop(224), ImageNet mean/std;
# probabilities = softmax(logits / cfg["temperature"]); abstain if max < cfg["tau"]
```

## Data
Training and validation (web, 11 112 + 19 images):
* Steam store screenshots and trailer frames, official press kits, Fandom wiki galleries;
* frames of YouTube gameplay videos (17 videos; used for non-commercial research only, YouTube ToS apply);
* 7 BG3 location maps from bg3.wiki (CC BY-NC-SA 4.0, © Larian Studios) and 12 own BG3 screenshots.

Game images remain © their publishers; they are used here for non-commercial teaching and research only. Web val is
split by video chunk / gallery so that near-identical frames are not on both sides (with a gap and pHash dedup).

Evaluation on the phone:
* 499 photos of screens taken by two people (monitors, TV, Steam Deck), UIDs and nicknames blurred.
* 112 of them are **dev** (used for model choice); the rest are the held-out **test** set.
* Redacted copies (no EXIF/GPS, UIDs and player names pixelated, eye-checked by the author) are published in `phone_set/` at the tag `test-set-v1`; the originals are not published.

## Results (mean ± std over 3 seeds; dev CI = group bootstrap by photo series)
| | macro-F1 |
|---|---|
| web val (2 293 images) | 0.882 ± 0.002 |
| phone dev (104 photos, 11 games) | 0.773 ± 0.020, 95% CI [0.663, 0.870] |
| domain drop val → dev | 0.109, 95% CI [0.005, 0.228] |

* Calibration: temperature T = 1.268 (fitted on web val). ECE on phone dev goes from 0.105 to 0.085 with it.
* Abstaining: below τ = 0.764 the demo says "not sure". At that threshold the model answers 67 % of the dev photos
  with 91 % accuracy.
* OOD (photos of other games): AUROC of max-softmax ≈ 0.8 on 8 photos only.
* **Test-set results are not reported yet.** The test set is opened once, after the git tag `test-set-v1`.

## Intended use and limitations
* Intended use: a course demo, i.e. upload a screenshot or a photo of a screen of one of the 11 games.
* Not for any other game: other games get a wrong label, or "not sure" if the confidence is low enough.
* Weak classes on phone photos:
  * Honkai: Star Rail is often taken for Genshin Impact;
  * Oblivion, and dark Skyrim scenes, are confused (light, look-alike scenes).
* Upload upright photos. The project's OCR-based auto-rotation is not part of the demo.
* Small dev set (104 photos, few series per game): the confidence intervals are wide.
