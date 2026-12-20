# Experiments and results

All numbers come from phone **dev** (112 photos: 104 of the 11 games + 8 OOD) and web **val** (2 293).

Sections 1–4 and 6 describe the model comparison and tuning on split v2. After them, 19 BG3 map screenshots were added to
train (split v3, 7 168 images), which raised dev F1 of the same ConvNeXt-T setup from 0.763 to 0.773; this **v3** model is
the final one. Its test result (evaluated once at tag `test-set-v1`): macro-F1 0.710 on the 326 photos of the 11 games
(`results/test/`). Section 5 gives the numbers of v3. Post-hoc test runs are in `docs/POSTHOC_*_PROTOCOL.md`.
Each number is a mean over 3 seeds unless noted. CIs are 95 % group-bootstrap CIs (2 000 resamples of whole scenes), see METHODS §6.
Every dev photo is upright (automatic orientation, METHODS §3). Pre-rotation numbers are kept in `outputs/*/prerot_20261218/`.

Tables: `results/models/results.csv`, `results/tuning/tuning_results.csv`. Plots are in the same folders. The demo notebook shows everything with images.

## 1. Model comparison (same protocol for all, `src/training.py`)

lr picked per model on web val from {1e-4, 3e-4} (DINOv2 / ViT / Swin: {3e-5, 1e-4}). 10 epochs (scratch: 30).

| Model | params (M) | GMACs | val F1 | dev F1 [95 % CI] | drop | ECE dev | OOD AUROC |
|---|---|---|---|---|---|---|---|
| **ConvNeXt-T** | 27.8 | 4.5 | 0.883 | **0.763** [0.652, 0.870] | **0.120** | 0.126 | 0.77 |
| RegNetY-3.2GF | 17.9 | 3.2 | 0.897 | 0.718 [0.576, 0.831] | 0.179 | 0.177 | 0.75 |
| ResNet-50 | 23.5 | 4.1 | 0.878 | 0.715 [0.612, 0.816] | 0.162 | 0.212 | 0.80 |
| DINOv2 ViT-S/14 | 21.6 | 6.1 | 0.897 | 0.691 [0.556, 0.793] | 0.206 | 0.188 | 0.81 |
| Swin-T | 27.5 | 4.5 | 0.888 | 0.688 [0.552, 0.804] | 0.200 | 0.200 | 0.79 |
| EfficientNetV2-S | 20.2 | 2.8 | 0.872 | 0.673 [0.511, 0.816] | 0.199 | 0.181 | 0.80 |
| ViT-B/16 | 85.8 | 17.6 | 0.877 | 0.654 [0.517, 0.769] | 0.222 | 0.221 | 0.81 |
| CLIP ViT-B/16 linear probe (1 run) | 86.2 | 17.6 | 0.903 | 0.616 [0.482, 0.717] | 0.287 | 0.082 | 0.46 |
| ResNet-18 from scratch, 30 ep | 11.2 | 1.8 | 0.668 | 0.402 [0.295, 0.484] | 0.266 | 0.235 | 0.74 |
| CLIP ViT-B/16 zero-shot (1 run) | 86.2 | 17.6 | 0.306 | 0.282 [0.211, 0.354] | 0.024 | 0.187 | 0.59 |

**Choice: ConvNeXt-T.** It has the best mean dev F1 and the smallest domain drop. Its dev CI overlaps seven others, so by the
pre-registered rule this is formally a tie, broken by the smaller drop. The **paired** bootstrap (same resamples for both models) is
sharper: ConvNeXt-T beats RegNetY by +0.052 [0.013, 0.094], ResNet-50 by +0.046 [0.018, 0.072], Swin-T by +0.078 and DINOv2 by +0.080.

Notes for the defence:
* A higher val F1 does not mean a higher dev F1. RegNetY, DINOv2 and CLIP-probe beat ConvNeXt on val but lose on dev, because what matters is robustness to the domain shift.
* CLIP zero-shot has almost no drop, but it is weak on both domains. The linear probe fits web val best of all (0.903) and drops the most.
* Pretraining is the biggest single factor: training from scratch costs 0.36 dev F1.

## 2. Tuning of ConvNeXt-T (one factor at a time, 3 seeds each)

Baseline: lr 1e-4, 10 epochs, wd 0.05, 224 px, class-weighted CE, screen-aug. Δ = paired bootstrap difference in dev F1 vs the baseline.
Rule (fixed before the runs): a variant wins if Δ ≥ +0.01 **and** val ≥ baseline − 0.005.

| Variant | val F1 | dev F1 ± std (seeds) | Δ dev [95 % CI] | ECE dev |
|---|---|---|---|---|
| **baseline** | 0.883 | **0.763** ± 0.038 | – | 0.126 |
| 5 epochs | 0.854 | 0.730 ± 0.012 | −0.033 [−0.062, −0.010] | 0.070 |
| 20 epochs | 0.888 | 0.738 ± 0.022 | −0.026 [−0.045, −0.009] | 0.156 |
| lr 5e-5 | 0.862 | 0.737 ± 0.032 | −0.026 [−0.070, 0.000] | 0.107 |
| lr 2e-4 | 0.887 | 0.757 ± 0.012 | −0.006 [−0.036, +0.016] | 0.133 |
| weight decay 0.01 | 0.882 | 0.762 ± 0.043 | −0.001 [−0.011, +0.009] | 0.131 |
| weight decay 0.1 | 0.882 | 0.762 ± 0.035 | −0.001 [−0.005, +0.005] | 0.127 |
| label smoothing 0.1 | 0.881 | 0.741 ± 0.030 | −0.022 [−0.050, −0.006] | 0.106 |
| stronger blur / gray / JPEG aug | 0.870 | 0.744 ± 0.010 | −0.019 [−0.048, +0.001] | 0.113 |
| balanced sampler | 0.877 | 0.758 ± 0.004 | −0.005 [−0.026, +0.016] | 0.100 |
| input 288 px | 0.891 | 0.762 ± 0.016 | −0.001 [−0.030, +0.026] | 0.120 |
| layer-wise lr decay 0.7 | 0.872 | 0.732 ± 0.020 | −0.031 [−0.054, −0.014] | 0.135 |

**Result: no variant wins, so the final model is the baseline.** There was no combined run (that needs ≥ 2 winners).
* Before the orientation fix, 288 px was the only winner (+0.012). Once the 26 sideways Steam Deck photos were turned upright, the baseline rose
  from 0.751 to 0.763 and the advantage disappeared (−0.001). Part of the "gain" of the larger input was just coping with rotated photos.
* Training longer (20 epochs) raises val but lowers dev: it **overfits to the web domain**. This is a clear sign of the domain gap.
* Label smoothing and fewer epochs give better calibration (lower ECE) but worse dev F1.

## 3. Effect of the orientation fix (dev F1, before → after)

| Model | before | after |
|---|---|---|
| ConvNeXt-T | 0.751 | 0.763 |
| RegNetY-3.2GF | 0.708 | 0.718 |
| ResNet-50 | 0.701 | 0.715 |
| DINOv2 ViT-S/14 | 0.676 | 0.691 |
| Swin-T | 0.688 | 0.688 |
| EfficientNetV2-S | 0.646 | 0.673 |
| ViT-B/16 | 0.637 | 0.654 |
| CLIP linear probe | 0.608 | 0.616 |
| ResNet-18 scratch | 0.389 | 0.402 |
| CLIP zero-shot | 0.296 | 0.282 |

Only 13 of the 112 dev photos were rotated, so the changes are small, but they point the same way for almost every model. The model ranking did not change.

## 4. Calibration (ConvNeXt-T, seed 0)

| | n | accuracy | ECE before | ECE after T-scaling (T = 1.27, fitted on web val) |
|---|---|---|---|---|
| web val | 2 293 | 0.891 | 0.033 | 0.012 |
| phone dev | 104 | 0.798 | 0.138 | 0.145 |

Temperature scaling fixes calibration **in the source domain** but not on phone photos. Even a T fitted on dev itself (cross-fitted by scene)
gives ECE 0.162. Overconfidence under domain shift is not a global temperature problem: some photos are confidently wrong.

## 5. Selective prediction (abstain below confidence τ)

τ is the lowest confidence threshold (after T) with ≥ 90 % selective accuracy on phone dev, OOD photos included.
For the **final model v3** (`nb_20261219_1929_v3_convnext_tiny_lr0.0001_s0`, T = 1.268) this is **τ = 0.764**, the value
frozen for the test (`docs/TEST_PROTOCOL.md`). Seed 0:

| | n | accuracy (no abstain) | coverage at τ | selective accuracy | AURC |
|---|---|---|---|---|---|
| web val | 2 293 | 0.893 | 0.828 | 0.966 | 0.016 |
| phone dev, 11 games | 104 | 0.760 | 0.673 | 0.914 | 0.072 |
| phone dev, incl. OOD | 112 | 0.705 | 0.634 | 0.901 | 0.092 |
| **phone test, 11 games** | 326 | | 0.583 | **0.926** | 0.083 |
| phone test, incl. OOD | 387 | | 0.525 | 0.867 | 0.148 |

On dev only 1 of the 8 OOD photos passes τ. On test 13 of the 61 unseen-game photos pass (21 %; 19 % over 3 seeds), mostly
as the most similar known game (Rogue Trader → Pathfinder / BG3, Silver Palace and AC Odyssey → Onimusha); OOD AUROC 0.73.
Details: notebook section 11.2.

Earlier, for the comparison model of sections 1–4 (`cmp_convnext_tiny_lr0.0001_s0`, split v2, T = 1.27), the same rule gave
τ = 0.833: coverage 0.529 and selective accuracy 0.927 on the 104 dev photos of the 11 games.

## 6. Failure analysis (dev errors of ConvNeXt-T seed 0)

There are 21 errors. Each has a proposed cause (`data/phone_work/failure_causes_dev.csv`; the `confirmed_cause` column is for a human check):
light 8, look-alike class 7, rare content 5, angle 1. The two "background" errors (Metaphor → P3R) were sideways Steam Deck photos and disappeared after the orientation fix.
Main confusions: **Oblivion → Onimusha** in dark scenes, and **HSR → Genshin** (the same studio and art style).

## 7. Domain-gap analysis (pilot model, before the final protocol)

`scripts/4_analysis/gap/`, outputs in `outputs/gap/`. These ran on the pilot ConvNeXt-T (`runs/pilot_v3c_s*`) before rotation and are kept as the motivation for the method.
The analysis found:
* **Which classes:** HSR contributes most to the val→dev gap (val F1 0.93 → dev 0.35), then Skyrim, Genshin, Oblivion and Onimusha. P3R and P5R were even better on dev.
* **Low-level statistics:** phone photos are brighter (0.40 vs 0.31), have more contrast (0.23 vs 0.16) and less saturation (0.28 vs 0.40),
  and score higher on the Laplacian sharpness measure (moiré and sensor noise add edges). Train and dev distributions are 0.7–1.0 standard deviations apart (Wasserstein-1),
  against 0.04–0.16 between train and val.
* **Controlled corruptions of web val** (F1 drop at the strongest level): blur −0.18, grayscale −0.15, JPEG −0.11, moiré −0.05.
  Glare, colour shift, brightness, contrast, perspective and a screen border cost ≤ 0.02. So the model is hurt most by losing fine texture and colour,
  not by geometry.
* **Embeddings:** a linear domain classifier separates val from dev with AUROC 0.83 (train vs val: 0.54, close to chance).
  Wrongly classified dev photos lie further from their nearest training image (median cosine distance 0.51 vs 0.31 for correct ones).