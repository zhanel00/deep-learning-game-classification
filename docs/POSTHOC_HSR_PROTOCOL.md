# Post-hoc experiment: HSR clean-up and hard mining

Written on 2026-12-20, **before any training of this experiment**, after the single official test evaluation
(`docs/TEST_PROTOCOL.md`, tag `test-set-v1`).

## Rules fixed in advance

1. **v3 stays the official final model** (`nb_20261219_1929_v3_convnext_tiny_lr0.0001_s0..2`, T = 1.268, τ = 0.764),
   whatever this experiment shows. The reported test numbers (0.710 all / 0.702 clean) do not change.
2. Variants are compared **only on web val and phone dev**, with 3 seeds each and the same training configuration
   as v3 (ConvNeXt-T, lr 1e-4, 10 epochs, AdamW wd 0.05, 224 px, batch 64).
3. Decision rule on val + dev (set now): a variant counts as better than v3 if its phone dev macro-F1 (mean over seeds)
   is at least **+0.01** higher **and** its web val macro-F1 drops by at most **0.005**.
4. After all variants are trained, **each variant is evaluated on test once**. These test numbers are reported as
   **post-hoc / reference only**. They are never used to choose a variant, a threshold, the data, or to change anything.
5. Only web train images are removed or reweighted. Web val, phone dev, the phone test set and split v3 itself stay
   unchanged; the cleaned split is a new file.

## Variants

| | train data | sampling |
|---|---|---|
| (a) v3 baseline | split v3 | uniform (as trained) — the existing runs |
| (b) cleaned | split v3 minus the HSR images removed after review (chest screenshots and the author's marked high-loss images) | uniform |
| (c) cleaned + hard mining | as (b) | per-epoch loss-weighted sampler: weight ∝ the sample's loss in the previous epoch, clipped |

Hard mining can amplify label noise (it oversamples exactly the images the model cannot fit), so cleaning comes first
and (c) is only run on the cleaned data.
