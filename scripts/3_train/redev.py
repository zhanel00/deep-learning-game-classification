"""Recompute the phone-DEV probabilities of finished runs from their saved weights (no retraining),
e.g. after the dev photos were rotated upright. Test rows are never read.
The old preds.npz is kept once as preds_prerot.npz.
Usage: python redev.py <run dir> [<run dir> ...]
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from data import PhoneDevDataset, dev_rows, eval_transform
from networks import load_trained, predict


def main():
    rows = dev_rows()
    for run in map(Path, sys.argv[1:]):
        model, _, args = load_trained(run)
        dev_prob = predict(model, PhoneDevDataset(rows, eval_transform(args.get("img_size", 224))))
        z = dict(np.load(run / "preds.npz"))
        assert list(z["dev_file"]) == [r["file"] for r in rows]
        if not (run / "preds_prerot.npz").exists():
            shutil.copy2(run / "preds.npz", run / "preds_prerot.npz")
        changed = (z["dev_prob"].argmax(1) != dev_prob.argmax(1)).sum()
        z["dev_prob"] = dev_prob
        np.savez_compressed(run / "preds.npz", **z)
        print(f"{run.name}: changed argmax on {changed} of {len(dev_prob)} dev photos", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    main()
