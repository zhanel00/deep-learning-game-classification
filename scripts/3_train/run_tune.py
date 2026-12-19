"""ConvNeXt-T tuning queue (unattended, resumable). Decisions use web val + phone DEV only; test is never read.

One factor at a time from the baseline (experiments.TUNING_GRID), 3 seeds each. Baseline = the comparison runs of
ConvNeXt-T at lr 1e-4. Rule fixed before the results: a variant wins its factor if mean dev macro-F1 >= baseline + 0.01
and mean val macro-F1 >= baseline - 0.005. A combined run of the winners is made only if at least 2 factors win.
Pause between runs: repo/tools/pause_tune.bat. Log: outputs/tuning/tune_log.txt
"""
import json
import subprocess
import sys
import time

import numpy as np

from experiments import (FINAL_LR, FINAL_MODEL, MAX_VAL_LOSS, SEEDS, TUNING_GRID, WIN_DEV_GAIN, is_done,
                         tuning_run)
from metrics import macro_f1
from paths import OUT_TUNING, RUNS, SCRIPTS, TD

PY = sys.executable
LOG = OUT_TUNING / "tune_log.txt"
PAUSE = OUT_TUNING / "PAUSE"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def as_flags(settings):
    """{"img_size": 288, "extra_aug": True} -> ["--img-size", "288", "--extra-aug"]"""
    flags = []
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        flags += [flag] if value is True else [flag, str(value)]
    return flags


def train(name, settings, seed):
    run = tuning_run(name, seed)
    if is_done(run):
        log(f"skip (done) {run.name}")
        return
    if PAUSE.exists():
        log("PAUSE: stopping between runs. Resume: repo\\tools\\resume_tune.bat")
        sys.exit(0)
    log(f"start {run.name}")
    t = time.time()
    base = {"model": FINAL_MODEL, "lr": FINAL_LR, "epochs": 10, "group": "convnext_tuning"}
    with open(RUNS / f"{run.name}.log", "w", encoding="utf-8") as f:
        r = subprocess.run([PY, str(SCRIPTS / "3_train" / "train_cmp.py"), *as_flags({**base, **settings}),
                            "--seed", str(seed), "--out", str(run)], cwd=TD, stdout=f, stderr=subprocess.STDOUT)
    log(f"end {run.name} exit={r.returncode} {(time.time() - t) / 60:.1f} min")


def mean_scores(name):
    """(mean web val macro-F1, mean phone dev macro-F1) over the 3 seeds."""
    val, dev = [], []
    for seed in SEEDS:
        z = np.load(tuning_run(name, seed) / "preds.npz")
        classes = list(z["classes"])
        val.append(macro_f1(z["val_y"], z["val_prob"].argmax(1), len(classes))[0])
        y = np.array([classes.index(c) if c in classes else -1 for c in z["dev_class"]])
        known = y >= 0
        dev.append(macro_f1(y[known], z["dev_prob"][known].argmax(1), len(classes))[0])
    return float(np.mean(val)), float(np.mean(dev))


def main():
    log("=== tuning: one factor at a time ===")
    for variants in TUNING_GRID.values():
        for name, settings in variants.items():
            for seed in SEEDS:
                train(name, settings, seed)

    base_val, base_dev = mean_scores("baseline")
    log(f"baseline: val {base_val:.4f} dev {base_dev:.4f}")
    winners, table = {}, {"baseline": {"val": base_val, "dev": base_dev}}
    for factor, variants in TUNING_GRID.items():
        best = None
        for name, settings in variants.items():
            val, dev = mean_scores(name)
            table[name] = {"val": val, "dev": dev}
            wins = dev >= base_dev + WIN_DEV_GAIN and val >= base_val - MAX_VAL_LOSS
            log(f"{factor:15s} {name:10s} val {val:.4f} dev {dev:.4f} {'WIN' if wins else ''}")
            if wins and (best is None or dev > best[1]):
                best = (name, dev, settings)
        if best:
            winners[factor] = best
    combined = {k: v for _, _, settings in winners.values() for k, v in settings.items()}
    json.dump({"baseline": table["baseline"], "table": table,
               "winners": {f: name for f, (name, _, _) in winners.items()}, "combined_settings": combined},
              open(OUT_TUNING / "tune_selection.json", "w"), indent=1)
    if len(winners) >= 2:            # a single winner already is the combined config
        log(f"=== combined: {' + '.join(name for name, _, _ in winners.values())} ===")
        for seed in SEEDS:
            train("combined", combined, seed)
    else:
        log(f"combined run skipped: winners = {[name for name, _, _ in winners.values()] or 'none'}")

    r = subprocess.run([PY, str(SCRIPTS / "4_analysis" / "tune_compare.py")], cwd=OUT_TUNING,
                       stdout=open(OUT_TUNING / "compare_log.txt", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    log(f"analysis exit={r.returncode}")
    log("=== TUNING DONE ===")


if __name__ == "__main__":
    main()
