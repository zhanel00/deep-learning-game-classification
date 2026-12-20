# DSSC5113: which game is on the screen?

Image classification of **11 video games** (plus an "other games" out-of-distribution group) from **phone photos of a screen**.
The model is trained **only on web screenshots** (Steam, wikis, press kits, YouTube frames). It is evaluated on photos
of monitors, TVs and a Steam Deck taken with phones. The difference between the two domains is the main problem of the project.

Final model: **ConvNeXt-Tiny** (ImageNet-pretrained, torchvision), fine-tuned for 10 epochs at 224 px with screen-photo augmentations.
Its macro-F1 is 0.882 on web validation, 0.773 on the phone dev set and **0.710** (95% CI 0.624–0.778) on the phone test set, evaluated once.
The whole experiment, from the data to the (locked) test, is in [notebooks/experiment_demo.ipynb](notebooks/experiment_demo.ipynb).
Details: [docs/METHODS.md](docs/METHODS.md) (what and why) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (all numbers); how to retrain and use the weights: [docs/TRAINING.md](docs/TRAINING.md).

## Folder layout

```
C:\dssc\
├── repo\                  <- this git repository: code + docs + small result tables
│   ├── src\               importable modules (pip install -e repo), used by the scripts and the notebook
│   │   ├── paths.py           every folder of the project, in one place
│   │   ├── data.py            class names, corner mask, evaluation transform, datasets (phone: dev rows only)
│   │   ├── build_data.py      adds new web images to the frozen split (pHash near-duplicate check)
│   │   ├── screen_aug.py      "photo of a screen" augmentations (train only)
│   │   ├── networks.py        build / load models; predict() = the only inference function
│   │   ├── training.py        train_model(config) = the only training loop
│   │   ├── metrics.py         macro-F1, ECE, temperature scaling, AUROC, risk-coverage, group bootstrap
│   │   ├── experiments.py     model grid, tuning grid, decision rules, run folder names
│   │   ├── corruptions.py     controlled corruptions for the robustness analysis
│   │   ├── orient.py          puts a phone photo upright (EXIF + OCR vote)
│   │   ├── tracking.py        Trackio logging (local only)
│   │   └── demo_utils.py      figures of the notebook
│   ├── scripts\           run in this order
│   │   ├── 1_data\            collect web data, deduplicate, split, cache; phone provenance / labels / dev split
│   │   ├── 2_privacy\         UID and nickname redaction of phone photos, orientation check
│   │   ├── 3_train\           train_cmp (one run), comparison queue, tuning queue, CLIP baselines, dev re-evaluation
│   │   └── 4_analysis\        comparison table, tuning analysis, FLOPs, domain-gap analysis of the pilot model (gap\)
│   ├── notebooks\         experiment_demo.ipynb: the experiment (commit with outputs cleared)
│   ├── configs\           data-collection sources and the split rule
│   ├── results\           aggregate tables and plots (no photos, no file names)
│   ├── tools\             .bat files: Trackio, Jupyter, pause / resume the training queues
│   └── docs\              METHODS, EXPERIMENTS, TRAINING, DATA_PRIVACY, TEST_PROTOCOL, POSTHOC_HSR_PROTOCOL
├── data\                  NOT in git: train_data (web images), phone_redacted, phone_work (tables)
├── runs\                  NOT in git: one folder per training run (model.pt, preds.npz, metrics.json)
├── outputs\               NOT in git: full analysis outputs (some show phone photos)
├── phone_originals\       NOT in git, private: iPhone originals (contain GPS), used only by the redaction step
├── private\               NOT in git: nicknames list, review previews, executed notebook
└── archive\               old versions and one-off scripts, kept for history
```

## How to run

All commands from `C:\dssc` with the project venv (`.venv\Scripts\python.exe`, written `python` below).
Once: `python -m pip install -e repo` (makes `import data, training, ...` work everywhere).
To move the project, set `DSSC_ROOT`; every path comes from [src/paths.py](src/paths.py).

| Step | Command |
|---|---|
| The experiment, end to end | `repo\tools\start_jupyter.bat`, open `repo\notebooks\experiment_demo.ipynb` |
| Add new training images | notebook section 2.1 (`build_data.register_folder`, then `build_data.build_split`) |
| Train one model | `python repo\scripts\3_train\train_cmp.py --model convnext_tiny --lr 1e-4 --seed 0` (or `TRAIN = True` in the notebook) |
| Whole model comparison (skips finished runs) | `repo\tools\resume_cmp.bat` (pause: `pause_cmp.bat`) |
| ConvNeXt-T tuning queue | `repo\tools\resume_tune.bat` (pause: `pause_tune.bat`) |
| Comparison table and plots | `python repo\scripts\4_analysis\compare_models.py` |
| Tuning table and plots | `python repo\scripts\4_analysis\tune_compare.py` |
| Live training dashboard | `repo\tools\start_trackio.bat` |
| The one test evaluation (after tag `test-set-v1`) | `python repo\scripts\5_test\evaluate_test.py` ([protocol](docs/TEST_PROTOCOL.md)) |

Retraining every compared model, where the weights are and how to use them: [docs/TRAINING.md](docs/TRAINING.md).

Online demo (inference in the browser): https://huggingface.co/spaces/Zhanel00/dssc5113-game-demo. Weights and model card: https://huggingface.co/Zhanel00/dssc5113-game-cls. Sources of both: [hf_space/](hf_space/).

## Rules this code keeps

* The phone **test** rows (`split == "test"` in `phone_split.csv`, 387 photos) are never read, until the git tag `test-set-v1` exists.
  Model choice and tuning use **dev** only (112 photos); `data.dev_rows()` is the only way the code reads phone rows.
* The models read only **redacted** photos (UIDs and nicknames blurred, upright). Redacted copies (no EXIF/GPS, UIDs and player names pixelated, eye-checked by the author) are published in `phone_set/` at the tag `test-set-v1`; the originals are not published.
* New training images come from the web or the games, never from the phone sets; near-duplicates of val and dev are dropped.
* No phone photo, test file list or GPS value is logged, uploaded or committed. Trackio is local.

## Credits
Some Baldur's Gate 3 map images are from bg3.wiki (https://bg3.wiki), CC BY-NC-SA 4.0; game content © Larian Studios. Training images come from Steam (screenshots, trailers), Fandom wikis, official press kits and YouTube gameplay videos (the channel of every video is kept in the manifest). YouTube's Terms of Service do not allow downloading: the frames are used only for this non-commercial course project, are not redistributed, and the source can be left out (`source=youtube`).
