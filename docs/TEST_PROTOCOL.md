# Test protocol (fixed before the git tag `test-set-v1`)

Written and committed **before** the test set was opened. The test set is evaluated **once**, by
`scripts/5_test/evaluate_test.py`, and nothing (model, data, thresholds, augmentations) is changed after seeing the result.

## What is evaluated
* **Model:** ConvNeXt-T, lr 1e-4, 10 epochs, AdamW wd 0.05, 224 px, trained on web split v3. It was chosen on phone
  **dev** by the rules written before the results (model comparison, then tuning; no tuning variant beat the baseline).
  Three seeds:

| run | sha256 of model.pt |
|---|---|
| `nb_20261219_1929_v3_convnext_tiny_lr0.0001_s0` | `142b9b3b6eb73239e3dec20261125c2a260966048db9572b0376b92910607e1b` |
| `nb_20261219_1929_v3_convnext_tiny_lr0.0001_s1` | `4ab0ac9ba2d49035c79eff2d608c48237d71d00593bac96bd20de18b78cff1ff` |
| `nb_20261219_1929_v3_convnext_tiny_lr0.0001_s2` | `f32c3f84a2238a8338bb4f46dfe322d3e0b0c88c35daec69e42ad3a1a97bb63f` |

* **Temperature T** = the value fitted on web val of seed 0 (notebook section 5): **1.268**.
* **Threshold τ** = the lowest threshold with ≥ 90 % selective accuracy on phone dev incl. OOD, seed 0, after T
  (notebook section 6): **0.764**. The script recomputes both from the saved val/dev predictions with the same code.
* **Test set:** `phone_set/labels.csv`, `split == test`: **387 photos** = 326 photos of the 11 games + 61 OOD photos
  (3 games the model does not know).

## Subsets
* **all:** all 387 test photos (326 of the 11 games for F1/accuracy).
* **clean:** without the 36 test photos listed in `phone_set/test_overlap_scenes.csv` (351 photos; 291 of the 11 games).
  These are test photos whose hand-labelled scene (`scene_tracker`) also occurs in dev. The dev/test split was made by
  capture bursts (`scene_id`), so the same in-game scene photographed at another moment can be on both sides. The
  model was chosen on dev, so these photos may give a slightly optimistic number. Both numbers are reported.

## Metrics
1. Macro-F1 and accuracy on the 11 games: mean ± std over the 3 seeds; 95 % group-bootstrap CI (2000 resamples,
   seed 2026, capture bursts resampled within each class), for **all** and **clean**.
2. Per-class recall (mean over seeds), all and clean; confusion matrix pooled over the seeds.
3. Calibration (seed 0, 11 games): ECE (8 bins) before and after the fixed T.
4. Selective prediction (seed 0, T applied) at the fixed τ: coverage, selective accuracy and AURC for the 11 games,
   the clean subset, and all photos incl. OOD (an accepted OOD photo counts as an error); share of OOD photos accepted.
5. OOD detection (seed 0): AUROC of max-softmax and of the mean cosine distance to the 5 nearest training embeddings
   (the same 150 train images per class as in notebook section 7).
6. For the domain-drop table: web val and phone dev macro-F1 of the same runs.

## Outputs
* `results/test/test_results.json`, `test_per_class.csv`, `test_confusion_pooled_3seeds.csv`, `test_confusion.png`
  (numbers and plots only).
* `private/test/test_preds.npz`: per-photo probabilities (outside git).
* The script refuses to run a second time once `results/test/test_results.json` exists.
