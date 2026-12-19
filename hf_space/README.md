---
title: Which game is on the screen?
emoji: 🎮
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: ConvNeXt-T that recognises 11 games from screen photos
---

# Which game is on the screen? (DSSC5113 course project demo)

Upload a photo of a monitor/TV/Steam Deck or a screenshot. The model returns the 3 most likely games out of 11.
If its confidence is below τ = 0.764 it answers "not sure" instead of guessing.

* Model: ConvNeXt-T (ImageNet pretrained), fine-tuned on web screenshots and trailer/gameplay frames,
  run `nb_20261219_1929_v3_convnext_tiny_lr0.0001_s0` (seed 0 of the final configuration). Details: `MODEL_CARD.md`.
* Preprocessing (same as in the project): EXIF rotation, grey bottom-right corner (watermark/UID), resize 256,
  centre crop 224, ImageNet normalisation. Probabilities use temperature T = 1.268 fitted on web val.
* The project's text-based auto-rotation (EasyOCR) is not used here: please upload upright photos.
* Examples are web validation screenshots (Steam store pages, Fandom). No phone photo of the project is included.
* Uploaded images are processed in memory and not stored.

Files: `app.py`, `config.json` (classes, T, τ), `examples/`. Weights `model.pt` are loaded from the model repo.
