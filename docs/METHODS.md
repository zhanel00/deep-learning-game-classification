# Methods

The defence is about **what was done and why**. Every step is listed in the order the data flows. Each step names the file that does it.

## 1. Task

The input is a phone photo of a screen showing one of 11 games. The output is the game: Baldur's Gate 3, Genshin Impact,
Honkai: Star Rail, Metaphor: ReFantazio, Oblivion, Onimusha: Way of the Sword, Pathfinder: WotR, Persona 3 Reload,
Persona 5 Royal, Phantom Blade Zero or Skyrim. Photos of other games (`ood_other_games`) have no class. They are used
only to check whether the model's confidence can flag an unknown game.

**Domain shift.** We train on clean web screenshots (the source domain) and test on photos of screens (the target domain).
A photo of a screen adds a monitor bezel and room background, perspective, glare, moiré, colour shift, blur and JPEG noise.
Most of the method is about narrowing that gap without ever training on phone photos.

## 2. Data

| Set | What | Size | Used for |
|---|---|---|---|
| web train | Steam screenshots, fandom wikis, press kits, YouTube frames, own BG3 map screenshots | 7 168 | training (split v3; 7 149 in split v2 before the 19 BG3 maps) |
| web val | Steam trailers (presskit for Genshin / HSR) | 2 293 | early checks, temperature fitting, val-F1 |
| web gap | video chunks next to a val chunk | 1 670 | buffer: excluded from both train and val, so neighbouring video frames cannot leak from train to val |
| phone dev | 104 photos of the 11 games + 8 OOD photos | 112 | model choice, tuning, all analysis |
| phone test | the rest of the phone photos | 387 | **locked**: opened once, after git tag `test-set-v1` |

* Web split (`scripts/1_data/make_pilot_split.py`, rule in `configs/split.json`): the split is by **groups**, never by single images.
  A group is one video, or one 15-minute chunk of a long video. This keeps consecutive frames of one video from landing in both train and val.
  All images were cached at 448 px on the short side (`make_cache.py`). Near-duplicates were **not** removed by perceptual hash in this split.
  `dedup_and_split.py` (pHash, union-find clusters) is the planned final split, to be run after the test set is frozen.
  Group splitting removes the main leak (neighbouring video frames), but the same screenshot published on two sites could still sit in both train and val, so val may be slightly optimistic.
  Checked afterwards (`notebooks/check_phash_train_val.ipynb`): 32 of 2 293 val images (1.4 %) have a train image within
  pHash distance 8, mostly the same Steam store screenshot in two languages; without them web val F1 of v3 is 0.880 instead
  of 0.882 and T is 1.243 instead of 1.239, so the effect is negligible.
* Phone photos: `make_provenance.py` writes the SHA-256, device and photographer of each photo. `make_tracker_labels.py` records
  the scene, light, angle and screen of each photo. `select_phone_dev.py` draws the dev set by whole **scenes** (a burst of
  photos of one screen), stratified by class. Photos of one scene are never split between dev and test.

## 3. Privacy and preprocessing (`scripts/2_privacy/`, `src/orient.py`, `src/data.py`)

1. **Redaction** (`redact_uid.py`): it finds in-game UIDs and player nicknames with OCR (EasyOCR) plus fixed boxes for known HUD layouts,
   then blurs them. Every photo was checked by eye (`uid_review.csv`). The models read only these redacted copies.
2. **Orientation** (`orient.py`): EXIF rotation first. Then OCR reads the photo at 0/90/180/270° and counts real words
   (≥ 3 letters, confidence ≥ 0.5). The photo is rotated only if the best angle has ≥ 2 words and more than twice the words found at 0°.
   For screens with no text (combat scenes) there is a manual override list. Check against an eye-checked list of 26 rotated
   Steam Deck photos: 21 found automatically, 0 false rotations, the other 5 in the override list. It uses no labels, so the same function runs on dev, test and new photos.
3. **Corner mask** (`mask_corner`): a grey rectangle over the bottom-right 16 % × 12 % of every image, web and phone alike.
   This is where some games print the UID. The model therefore cannot learn a shortcut from it, and both domains look the same there.

## 4. Model (`src/networks.py`)

**ConvNeXt-Tiny** (28 M parameters, ImageNet-1k weights from torchvision): a convolutional network with transformer-style design choices
(large 7×7 depthwise kernels, LayerNorm, GELU, inverted bottleneck). The classification head is replaced by an 11-way linear layer and the whole network is fine-tuned.

Why fine-tune a pretrained model: with about 7 k training images, training from scratch overfits to the web domain.
ResNet-18 trained from scratch for 30 epochs reaches dev F1 0.40, against 0.76 for the pretrained model (see EXPERIMENTS).

## 5. Training protocol (the same for every model; `src/training.py`, `train_model(config)`)

| | |
|---|---|
| input | 224 px, ImageNet normalisation |
| augmentation (train only, `screen_aug.py`) | ScreenBorder (synthetic bezel + background) → RandomPerspective → RandomResizedCrop → Glare → Moiré → ColorJitter + gamma → GaussianBlur → JPEG. It imitates a "photo of a screen" from a clean screenshot |
| loss | cross-entropy with class weights (classes are unbalanced: 196 to 1 935 images) |
| optimiser | AdamW, weight decay 0.05; lr 1e-4 for ConvNeXt-T (picked from {1e-4, 3e-4} on web val) |
| schedule | 1 epoch linear warm-up, then cosine decay to 0; 10 epochs; batch 64 |
| precision | bf16 autocast on GPU |
| seeds | 3 (0, 1, 2): every number is a mean over seeds |
| logging | Trackio (local), including GPU/CPU metrics; numbers only, never phone images (the first runs also wrote TensorBoard logs) |

## 6. Evaluation (`src/metrics.py`, `scripts/4_analysis/compare_models.py`)

Every prediction comes from `networks.predict` (corner mask, Resize 256, CentreCrop 224, bf16), the same function that
writes `preds.npz` after training; the tables and the notebook read those files.

* **Macro-F1** over the 11 classes on the 104 in-distribution dev photos: every class counts equally, whatever its size. Accuracy is reported too.
* **Domain drop** = val macro-F1 − dev macro-F1.
* **Uncertainty**: a **group bootstrap**, 2 000 resamples. Whole scenes (`scene_id`) are resampled within each class, because photos
  of one scene are not independent. Paired differences between two models use the same resamples, giving a 95 % CI of the difference.
* **Calibration**: ECE with 8 bins on dev (it is small) and 15 on web val, reliability diagrams, and temperature scaling with T fitted on **web val** only.
* **OOD**: AUROC of max-softmax confidence, known vs `ood_other_games`. There are only 8 OOD photos, so the number is indicative only.
* **Selective prediction**: the model abstains when confidence < τ. We show the coverage / accuracy trade-off and the AURC.

## 7. How decisions were made (all fixed before seeing the numbers)

* **Model choice**: the best mean dev F1. Models whose 95 % CI overlaps the best one count as tied. A tie is broken by the smaller
  domain drop, then the lower ECE, then fewer parameters.
* **Tuning**: one factor at a time around the ConvNeXt-T baseline, 3 seeds each. A variant **wins** only if dev F1 ≥ baseline + 0.01
  **and** val F1 ≥ baseline − 0.005. One combined run is made only if ≥ 2 factors win. Otherwise the baseline stays.
* **Test set**: used once, for the final model only, after the tag `test-set-v1`.

## 8. Domain-gap analysis (`scripts/4_analysis/gap/`)

These scripts were run on the earlier pilot model (`runs/pilot_v3c_s*`) to find **why** dev is worse than val:
(a) the confusion pairs that appear only on dev, (b) low-level image statistics (brightness, contrast, sharpness, colour), Wasserstein distance,
(c) controlled corruptions of web val (blur, JPEG, glare, perspective, …) to see which ones hurt, (d) UMAP of the embeddings
plus a logistic-regression domain classifier, (e) Grad-CAM on the hardest cases. These findings motivated the screen-photo augmentations (blur, JPEG, moiré, colour). The results are in EXPERIMENTS §7.

## 9. Adding training data (`src/build_data.py`)

The split used for every reported number (`pilot_split_v2.csv`) is frozen. New web or game images (never phone photos)
are registered with `register_folder(folder, cls, source, group)`, which copies them into `data/raw/<class>/` and appends rows
to `data/extra_manifest.csv`. `build_split()` then adds only the new rows: new groups go to train, images of an existing val
group or of a video chunk next to a val chunk go to gap, exact duplicates (SHA-256) are dropped, and near-duplicates of web
val/gap images and phone **dev** photos (pHash, ≤ 8 of 64 bits differ) are dropped. Val and dev therefore stay the same,
and a model trained on more data is compared with the old one on identical images. The new split is
`pilot_split_v3_cache.csv`; notebook section 2.1 shows the steps.