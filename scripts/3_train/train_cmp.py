"""Train one model from the command line (used by the comparison and tuning queues).

All the work is done by training.train_model; this file only turns command-line flags into a TrainConfig.
Example (from C:\\dssc):
  python repo/scripts/3_train/train_cmp.py --model convnext_tiny --lr 1e-4 --seed 0
Out: runs/cmp_<model>_lr<lr>_s<seed>/ {metrics.json, model.pt, preds.npz}
"""
import argparse

from training import TrainConfig, train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="lr of the new head = lr * this (10 for ViT/Swin/DINOv2)")
    ap.add_argument("--out", default=None, help="run folder (default runs/cmp_<model>_lr<lr>_s<seed>)")
    ap.add_argument("--group", default="pretrained", help="Trackio group")
    # tuning variants (the defaults are the comparison protocol)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--extra-aug", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--llrd", type=float, default=None)
    a = ap.parse_args()
    train_model(TrainConfig(model=a.model, lr=a.lr, seed=a.seed, epochs=a.epochs, head_lr_mult=a.head_lr_mult,
                            out=a.out, group=a.group, wd=a.wd, label_smoothing=a.label_smoothing,
                            extra_aug=a.extra_aug, balanced=a.balanced, img_size=a.img_size, llrd=a.llrd))


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    main()
