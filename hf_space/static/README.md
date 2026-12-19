---
title: Which game is on the screen?
emoji: 🎮
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-sa-4.0
short_description: ConvNeXt-T that recognises 11 games from screen photos
models:
  - Zhanel00/dssc5113-game-cls
---

# Which game is on the screen? (DSSC5113 course project demo)

Upload a photo of a monitor/TV/Steam Deck or a screenshot. The model returns the 3 most likely games out of 11.
If its confidence is below τ = 0.764 it answers "not sure" instead of guessing.

* The model runs **in the browser** (ONNX Runtime Web), so the photo never leaves your device. The first visit downloads
  `model.onnx` (about 110 MB) from the model repo [Zhanel00/dssc5113-game-cls](https://huggingface.co/Zhanel00/dssc5113-game-cls).
* Model: ConvNeXt-T (ImageNet pretrained) fine-tuned on web screenshots and video frames of 11 games; seed 0 of the final
  configuration on split v3. The ONNX file is an export of the same weights (max difference of probabilities vs PyTorch < 1e-6).
* Preprocessing as in the project: EXIF rotation, grey bottom-right corner (watermark/UID), resize 256, centre crop 224,
  ImageNet normalisation; temperature T = 1.268 fitted on web val. The browser resizes with its own filter, so
  probabilities can differ from the Python pipeline by about 0.01.
* The project's text-based auto-rotation (EasyOCR) is not used here: please upload upright photos.
* Examples are the project author's own Baldur's Gate 3 screenshots (metadata removed). They are part of the training
  data, so their high confidence says nothing about accuracy. No phone photo of the project is included.

Files: `index.html`, `config.json` (classes, T, τ), `examples/`.
