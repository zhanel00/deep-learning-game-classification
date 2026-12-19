"""Model comparison queue (unattended, resumable: a finished run is skipped).

Step A: seed 0 for every lr of experiments.MODEL_GRID; the lr is chosen by WEB VAL macro-F1 of the last epoch.
Step B: the chosen lr with seeds 1 and 2.
Then CLIP (zero-shot + linear probe) and the comparison table (compare_models.py).
Pause between runs: repo/tools/pause_cmp.bat. Log: outputs/models/run_log.txt
"""
import json
import subprocess
import sys
import time

from experiments import MODEL_GRID, SEEDS, comparison_run, is_done
from paths import OUT_MODELS, RUNS, SCRIPTS, TD

PY = sys.executable
LOG = OUT_MODELS / "run_log.txt"
PAUSE = OUT_MODELS / "PAUSE"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def stop_if_paused():
    """The PAUSE file is checked only BETWEEN runs: a run is never cut in the middle."""
    if PAUSE.exists():
        log("PAUSE: stopping between runs. Resume: repo\\tools\\resume_cmp.bat")
        sys.exit(0)


def train(model, lr, seed, group):
    _, epochs, head_mult = MODEL_GRID[model]
    run = comparison_run(model, lr, seed)
    if is_done(run):
        log(f"skip (done) {run.name}")
        return
    stop_if_paused()
    log(f"start {run.name}")
    t = time.time()
    with open(RUNS / f"{run.name}.log", "w", encoding="utf-8") as f:
        r = subprocess.run([PY, str(SCRIPTS / "3_train" / "train_cmp.py"), "--model", model, "--lr", str(lr),
                            "--seed", str(seed), "--epochs", str(epochs), "--head-lr-mult", str(head_mult),
                            "--group", group], cwd=TD, stdout=f, stderr=subprocess.STDOUT)
    log(f"end {run.name} exit={r.returncode} {(time.time() - t) / 60:.1f} min")


def last_val_f1(model, lr, seed=0):
    path = comparison_run(model, lr, seed) / "metrics.json"
    return json.load(open(path))["history"][-1]["val_macro_f1"] if path.exists() else -1


def main():
    log("=== Step A: seed 0, every lr ===")
    for model, (lrs, _, _) in MODEL_GRID.items():
        for lr in lrs:
            train(model, lr, 0, "lr_search")
    chosen = {}
    for model, (lrs, _, _) in MODEL_GRID.items():
        scores = {lr: last_val_f1(model, lr) for lr in lrs}
        chosen[model] = max(scores, key=scores.get)
        log(f"lr choice {model}: " + ", ".join(f"{lr:g}->{v:.4f}" for lr, v in scores.items()) + f" => {chosen[model]:g}")
    json.dump(chosen, open(OUT_MODELS / "chosen_lr.json", "w"), indent=1)

    log("=== Step B: seeds 1 and 2 at the chosen lr ===")
    for model, lr in chosen.items():
        group = "scratch" if model.startswith("scratch") else "pretrained"
        for seed in SEEDS[1:]:
            train(model, lr, seed, group)
    stop_if_paused()

    log("=== CLIP ===")
    r = subprocess.run([PY, str(SCRIPTS / "3_train" / "clip_eval.py")], cwd=TD,
                       stdout=open(RUNS / "cmp_clip.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    log(f"clip exit={r.returncode}")
    log("=== comparison table ===")
    r = subprocess.run([PY, str(SCRIPTS / "4_analysis" / "compare_models.py")], cwd=OUT_MODELS,
                       stdout=open(OUT_MODELS / "compare_log.txt", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    log(f"compare exit={r.returncode}")
    log("=== ALL DONE ===")


if __name__ == "__main__":
    main()
