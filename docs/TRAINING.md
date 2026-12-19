# Training all models and using the saved weights

All commands run from `C:\dssc` with the project venv: `.venv\Scripts\python.exe` (written `python` below; there is
no need to activate the venv). One-time setup: `python -m pip install -e repo`.

## 1. What trains where

| What | Where | Runs | Time on the RTX 5080 |
|---|---|---|---|
| The final model only (ConvNeXt-T, lr 1e-4, 10 epochs, seeds 0-2) | notebook section 3, `TRAIN = True` | 3 | ~15 min |
| One model by hand | `python repo\scripts\3_train\train_cmp.py --model convnext_tiny --lr 1e-4 --seed 0` | 1 | 4-5 min (scratch, 30 epochs: ~11 min) |
| The whole model comparison | `repo\tools\resume_cmp.bat` (driver `scripts\3_train\run_cmp.py`) | 32 + CLIP | ~6 h |
| The ConvNeXt-T tuning | `repo\tools\resume_tune.bat` (driver `scripts\3_train\run_tune.py`) | 11 variants x 3 seeds = 33 | ~3 h |

The notebook never retrains the 8 compared models or the tuning variants. Its comparison and tuning tables are read
from `outputs\models\` and `outputs\tuning\`.

## 2. Retraining the model comparison (`run_cmp.py`)

Models, learning rates and epochs are set in `src/experiments.py` (`MODEL_GRID`):

| Model | lr tried | Epochs | Head lr x |
|---|---|---|---|
| convnext_tiny, resnet50, efficientnet_v2_s, regnet_y_3_2gf | 1e-4, 3e-4 | 10 | 1 |
| vit_b_16, swin_t, dinov2_vits14 | 3e-5, 1e-4 | 10 | 10 |
| scratch_resnet18 (no pretraining) | 1e-3, 3e-3 | 30 | 1 |

What the driver does:
- **Step A:** seed 0 for every lr. The lr is chosen by web val macro-F1 of the last epoch and saved to
  `outputs\models\chosen_lr.json`.
- **Step B:** seeds 1 and 2 at the chosen lr.
- **CLIP:** `clip_eval.py` (zero-shot and linear probe).
- **Table:** `scripts\4_analysis\compare_models.py` writes `outputs\models\results.csv`, the bootstrap files and the
  figures.

```
repo\tools\resume_cmp.bat            :: start or resume (minimised window "run_cmp" - do not close it)
repo\tools\pause_cmp.bat             :: stop after the current run (a run is never cut in the middle)
```

Progress is written to `outputs\models\run_log.txt`; each run's own log is `runs\<run>.log`. **A finished run is
skipped** (it has both `metrics.json` and `preds.npz`). To redo a model, move its `runs\cmp_<model>_...` folders to
`archive\` first.

**Limitation.** `run_cmp.py` and `train_cmp.py` always train on the frozen split `pilot_split_v2_cache.csv` and name
runs `cmp_*`. So they reproduce the reported comparison, but they do not retrain all models on a new split (v3). That
needs a `--split-file` / `--tag` option, so the new runs and tables get their own names and nothing reported is
overwritten. It is not implemented yet. With new data, retrain the final model in the notebook (section 3).

The tuning queue (`run_tune.py`, `TUNING_GRID` in `src/experiments.py`) works the same way:
- runs go to `runs\tune_<variant>_s<seed>`; the baseline is the `cmp_convnext_tiny_lr0.0001_s*` runs;
- the table is made by `scripts\4_analysis\tune_compare.py`, outputs in `outputs\tuning\`;
- pause and resume with `repo\tools\pause_tune.bat` and `repo\tools\resume_tune.bat`.

### Trackio
Every run logs to the local Trackio project `dssc5113-game-cls` (`repo\tools\start_trackio.bat`). Nothing is uploaded.

| Group | Runs |
|---|---|
| `pretrained` | the chosen lr of the pretrained models, 3 seeds |
| `scratch` | ResNet-18 from scratch, 30 epochs |
| `lr_search` | the lr that was not chosen |
| `convnext_tuning` | tuning variants |
| `notebook` | runs started from the notebook |

To compare curves with the same x-axis, filter by group (e.g. only `pretrained`).

## 3. Where the weights are

Every run is one folder `runs\<run name>\`:
- `model.pt`: the weights (state dict). About 106 MB for ConvNeXt-T.
- `metrics.json`: the training config (`args`), the class list, the per-epoch history and the val confusion matrix.
- `preds.npz`: softmax probabilities on web val and on phone **dev** (never test), with labels and file names.

Run names:
- `cmp_<model>_lr<lr>_s<seed>`: the comparison runs; `cmp_convnext_tiny_lr0.0001_s0..2` is the final model.
- `tune_<variant>_s<seed>`: the tuning runs.
- `nb_<date>_<split>_<model>_lr<lr>_s<seed>`: runs started in the notebook (e.g. `nb_20261219_1647_v3_...`).

The weights are not in git (too large; `runs\` is outside the repo). They are planned for a Hugging Face model repo
later, next to the code.

## 4. Which weights the notebook uses

- `TRAIN = False`: `FINAL_RUNS = demo_utils.final_runs()`, i.e. `cmp_convnext_tiny_lr0.0001_s0..2`.
- `TRAIN = True`: the three new `runs\nb_<date>_..._s0..2` from this session.

Section 4.2 then compares them with the old runs.

To reuse runs trained in an earlier session without retraining, keep `TRAIN = False` and add a cell right after
section 3:
```python
FINAL_RUNS = sorted(RUNS.glob("nb_20261219_1647_v3_convnext_tiny_lr0.0001_s*"))   # your folder names
```
Everything below (val, dev, calibration, selective prediction, OOD, error analysis) then uses those runs. One
exception: the cached embeddings in section 7 are named after `RUN_TAG`, which is `convnext_s0` whenever
`TRAIN = False`, so delete `outputs\demo_cache\emb_convnext_s0_150_v2.npz` and `corruptions_convnext_s0_40.json`
first (they are rebuilt in a few minutes).

## 5. Using a trained model in Python

```python
from pathlib import Path

import data, networks
from demo_utils import open_photo            # EXIF + automatic upright rotation, as for the dev photos
from paths import RUNS

model, classes, args = networks.load_trained(RUNS / "cmp_convnext_tiny_lr0.0001_s0")   # eval mode, on cuda
photos = sorted(Path(r"C:\some\folder").glob("*.jpg"))
dataset = data.ImageListDataset([open_photo(p) for p in photos], data.eval_transform(args.get("img_size", 224)))
prob = networks.predict(model, dataset, workers=0)          # (n, 11) softmax probabilities
for p, row in zip(photos, prob):
    print(p.name, classes[row.argmax()], f"{row.max():.2f}")
```
- `ImageListDataset` applies the same corner mask and transform as training.
- `networks.predict` is the only inference function in the project.
- Use `load_trained(run, device="cpu")` on a machine without a GPU.
- Notebook section 10 (`predict_photo`) does the same for one photo and also abstains below the confidence threshold
  τ.

Never run this on the phone test photos before the `test-set-v1` tag: the notebook's last section does that once,
for the final report.
