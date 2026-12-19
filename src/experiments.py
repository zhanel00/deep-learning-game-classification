"""The experiment plan in one place: which models and settings were run, and where each run is saved.

Read by the training queues (scripts/3_train), the analysis scripts and the notebook.
"""
from paths import RUNS

SEEDS = (0, 1, 2)

# ---- model comparison: model -> (learning rates tried with seed 0, epochs, head lr multiplier)
# The lr with the best last-epoch WEB VAL macro-F1 is kept (outputs/models/chosen_lr.json); then seeds 1 and 2.
MODEL_GRID = {
    "convnext_tiny": ([1e-4, 3e-4], 10, 1),
    "resnet50": ([1e-4, 3e-4], 10, 1),
    "efficientnet_v2_s": ([1e-4, 3e-4], 10, 1),
    "regnet_y_3_2gf": ([1e-4, 3e-4], 10, 1),
    "vit_b_16": ([3e-5, 1e-4], 10, 10),
    "swin_t": ([3e-5, 1e-4], 10, 10),
    "dinov2_vits14": ([3e-5, 1e-4], 10, 10),
    "scratch_resnet18": ([1e-3, 3e-3], 30, 1),       # no pretraining: more epochs and a larger lr
}
MODEL_NAMES = {"scratch_resnet18": "ResNet-18 scratch, 30 ep", "resnet50": "ResNet-50", "efficientnet_v2_s": "EffNetV2-S",
               "convnext_tiny": "ConvNeXt-T", "regnet_y_3_2gf": "RegNetY-3.2GF", "vit_b_16": "ViT-B/16",
               "swin_t": "Swin-T", "dinov2_vits14": "DINOv2 ViT-S/14", "clip_zeroshot": "CLIP B/16 zero-shot",
               "clip_linprobe": "CLIP B/16 lin. probe"}
FAMILY = {"resnet50": "CNN", "efficientnet_v2_s": "CNN", "convnext_tiny": "CNN", "regnet_y_3_2gf": "CNN",
          "scratch_resnet18": "CNN", "vit_b_16": "transformer", "swin_t": "transformer", "dinov2_vits14": "transformer",
          "clip_zeroshot": "CLIP", "clip_linprobe": "CLIP"}

# ---- final model (after the comparison and the tuning)
FINAL_MODEL, FINAL_LR = "convnext_tiny", 1e-4

# ---- tuning of the final model: one factor at a time, every variant with 3 seeds.
# variant -> settings that differ from the baseline (= the comparison runs of ConvNeXt-T at lr 1e-4).
TUNING_GRID = {
    "epochs": {"ep5": {"epochs": 5}, "ep20": {"epochs": 20}},
    "lr": {"lr5e-5": {"lr": 5e-5}, "lr2e-4": {"lr": 2e-4}},
    "wd": {"wd0.01": {"wd": 0.01}, "wd0.1": {"wd": 0.1}},
    "label_smoothing": {"ls0.1": {"label_smoothing": 0.1}},
    "extra_aug": {"extraaug": {"extra_aug": True}},
    "sampler": {"balanced": {"balanced": True}},
    "img_size": {"img288": {"img_size": 288}},
    "llrd": {"llrd0.7": {"llrd": 0.7}},
}
TUNING_DESCRIPTION = {
    "baseline": "baseline (lr 1e-4, 10 ep, wd 0.05, 224 px)", "ep5": "5 epochs", "ep20": "20 epochs",
    "lr5e-5": "lr 5e-5", "lr2e-4": "lr 2e-4", "wd0.01": "weight decay 0.01", "wd0.1": "weight decay 0.1",
    "ls0.1": "label smoothing 0.1", "extraaug": "stronger blur/gray/JPEG aug", "balanced": "balanced sampler",
    "img288": "input 288 px", "llrd0.7": "layer-wise lr decay 0.7", "combined": "combined winners"}
# Rule fixed before the tuning runs: a variant wins if mean dev F1 >= baseline + 0.01 AND mean val F1 >= baseline - 0.005.
WIN_DEV_GAIN, MAX_VAL_LOSS = 0.01, 0.005


def comparison_run(model, lr, seed):
    return RUNS / f"cmp_{model}_lr{lr:g}_s{seed}"


def tuning_run(name, seed):
    if name == "baseline":
        return comparison_run(FINAL_MODEL, FINAL_LR, seed)
    return RUNS / f"tune_{name}_s{seed}"


def is_done(run_dir):
    return (run_dir / "metrics.json").exists() and (run_dir / "preds.npz").exists()
