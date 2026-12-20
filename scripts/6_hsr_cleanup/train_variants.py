"""Train the variants of the post-hoc HSR experiment (docs/POSTHOC_HSR_PROTOCOL.md): 3 seeds each, v3 configuration.

  b    split v3_hsrclean        (HSR press-kit images without a game screen removed, 200 of 645 chest screenshots kept)
  bl   split v3_hsrclean_loss1  (b + every train image with mean v3 loss > 1 removed, all classes)
  c    split v3_hsrclean        + hard mining (loss-weighted sampler)

Every run saves per_sample_loss.npy (epochs x N, loss of each image in the training pass). A finished run
(metrics.json exists) is skipped, so the script can be restarted. No test photo is used here.
"""
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import training  # noqa: E402
from paths import RUNS, TD  # noqa: E402

BASE = training.TrainConfig(model="convnext_tiny", lr=1e-4, epochs=10, wd=0.05, img_size=224, batch=64,
                            group="hsr_cleanup", workers=8, save_sample_loss=True)
VARIANTS = {
    "c": dict(split_file=str(TD / "pilot_split_v3_hsrclean_cache.csv"), hard_mining=True),
    "b": dict(split_file=str(TD / "pilot_split_v3_hsrclean_cache.csv")),
    "bl": dict(split_file=str(TD / "pilot_split_v3_hsrclean_loss1_cache.csv")),
}


def main(only=None):
    for name, kw in VARIANTS.items():
        if only and name not in only:
            continue
        for seed in (0, 1, 2):
            out = RUNS / f"hsr_{name}_convnext_tiny_lr0.0001_s{seed}"
            if (out / "metrics.json").exists():
                print("skip", out.name, flush=True)
                continue
            training.train_model(dataclasses.replace(BASE, seed=seed, out=str(out), **kw))


if __name__ == "__main__":
    main(sys.argv[1:])
