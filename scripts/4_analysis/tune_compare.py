"""ConvNeXt-T tuning: table + figures. Web val and phone DEV only (test is never read).

Per variant (3 seeds): web val macro-F1 mean +- std, phone dev macro-F1 (104 photos of the 11 games) mean +- std,
paired group bootstrap against the baseline (dev photo series resampled within each class, the same resample for every
variant), ECE on dev, seconds per epoch.
Final choice = the rule fixed before the tuning runs (experiments.WIN_DEV_GAIN / MAX_VAL_LOSS): the best winning variant,
otherwise the baseline stays.
Outputs (outputs/tuning/): tuning_results.csv, tuning_dev_f1.png, tuning_curves.png, tuning_summary.json
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import read_csv
from experiments import MAX_VAL_LOSS, SEEDS, TUNING_DESCRIPTION, TUNING_GRID, WIN_DEV_GAIN, tuning_run
from metrics import BOOT_SEED, N_BOOT, ece, groups_by_class, macro_f1, resample_groups
from paths import LABELS, OUT_TUNING


def main():
    names = ["baseline"] + [n for variants in TUNING_GRID.values() for n in variants] + ["combined"]
    names = [n for n in names if all((tuning_run(n, s) / "preds.npz").exists() for s in SEEDS)]
    preds = {n: [np.load(tuning_run(n, s) / "preds.npz") for s in SEEDS] for n in names}
    infos = {n: [json.load(open(tuning_run(n, s) / "metrics.json")) for s in SEEDS] for n in names}

    first = preds["baseline"][0]
    classes = list(first["classes"])
    k = len(classes)
    y_dev = np.array([classes.index(c) if c in classes else -1 for c in first["dev_class"]])
    known = y_dev >= 0
    y_val = first["val_y"]
    for n in names:
        assert all(list(z["dev_file"]) == list(first["dev_file"]) for z in preds[n])
    stem = lambda f: f.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    scene = {stem(r["file"]): r["scene_id"] for r in read_csv(LABELS)}
    dev_groups = np.array([scene[stem(f)] for f in first["dev_file"]])

    # paired bootstrap: the same resampled dev series for every variant
    by_class = groups_by_class(y_dev, dev_groups, known)
    rng = np.random.default_rng(BOOT_SEED)
    dev_pred = {n: [z["dev_prob"].argmax(1) for z in preds[n]] for n in names}
    boot = np.zeros((N_BOOT, len(names)))
    for b in range(N_BOOT):
        idx = resample_groups(by_class, rng)
        for j, n in enumerate(names):
            boot[b, j] = np.mean([macro_f1(y_dev[idx], p[idx], k)[0] for p in dev_pred[n]])

    rows = []
    for j, n in enumerate(names):
        val_f1 = [macro_f1(y_val, z["val_prob"].argmax(1), k)[0] for z in preds[n]]
        dev_f1 = [macro_f1(y_dev[known], z["dev_prob"][known].argmax(1), k)[0] for z in preds[n]]
        ece_dev = [ece(z["dev_prob"][known].max(1), z["dev_prob"][known].argmax(1) == y_dev[known]) for z in preds[n]]
        diff = boot[:, j] - boot[:, 0]
        rows.append({"config": n, "description": TUNING_DESCRIPTION.get(n, n),
                     "val_f1": np.mean(val_f1), "val_f1_std": np.std(val_f1),
                     "dev_f1": np.mean(dev_f1), "dev_f1_std": np.std(dev_f1),
                     "dev_diff_vs_base": np.mean(dev_f1) - rows[0]["dev_f1"] if rows else 0.0,
                     "diff_ci_lo": np.percentile(diff, 2.5), "diff_ci_hi": np.percentile(diff, 97.5),
                     "p_not_better": float((diff <= 0).mean()) if n != "baseline" else np.nan,
                     "ece_dev": np.mean(ece_dev), "epochs": infos[n][0]["args"]["epochs"],
                     "sec_per_epoch": float(np.median([m["sec_per_epoch"] for m in infos[n]]))})

    base = rows[0]
    for r in rows:
        r["winner"] = (r["config"] != "baseline" and r["dev_f1"] >= base["dev_f1"] + WIN_DEV_GAIN
                       and r["val_f1"] >= base["val_f1"] - MAX_VAL_LOSS)
    final = max([r for r in rows if r["winner"]], key=lambda r: r["dev_f1"], default=base)

    with open(OUT_TUNING / "tuning_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{key: (round(v, 4) if isinstance(v, float) else v) for key, v in r.items()} for r in rows])

    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        color = "#c0504d" if r is final else ("#7f7f7f" if r["config"] == "baseline" else "#4f81bd")
        ax.errorbar(r["dev_diff_vs_base"], yy, fmt="o", color=color, capsize=3,
                    xerr=[[r["dev_diff_vs_base"] - r["diff_ci_lo"]], [r["diff_ci_hi"] - r["dev_diff_vs_base"]]])
        ax.text(0.205, yy, f"dev {r['dev_f1']:.3f}  val {r['val_f1']:.3f}", va="center", fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.axvline(WIN_DEV_GAIN, color="k", ls=":", lw=.8)
    ax.set_yticks(y, [r["description"] for r in rows])
    ax.set_xlim(-.2, .2)
    ax.set_xlabel("phone-dev macro-F1 minus baseline (mean of 3 seeds), paired bootstrap 95% CI")
    ax.set_title(f"ConvNeXt-T tuning (red = final choice: {final['description']})")
    fig.tight_layout()
    fig.savefig(OUT_TUNING / "tuning_dev_f1.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    cmap = plt.get_cmap("tab20")
    for i, n in enumerate(names):
        hist = [m["history"] for m in infos[n]]
        length = min(len(h) for h in hist)
        mean_val = np.mean([[e["val_macro_f1"] for e in h[:length]] for h in hist], 0)
        ax.plot(100 * np.arange(1, length + 1) / length, mean_val, "-", lw=2.5 if n in ("baseline", final["config"]) else 1.2,
                color="k" if n == "baseline" else cmap(i), label=TUNING_DESCRIPTION.get(n, n))
    ax.set_xlabel("training progress, % of epochs")
    ax.set_ylabel("web val macro-F1 (mean of 3 seeds)")
    ax.set_ylim(.6, .92)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Web val curves of the tuning configs")
    fig.tight_layout()
    fig.savefig(OUT_TUNING / "tuning_curves.png", dpi=130)
    plt.close(fig)

    selection = OUT_TUNING / "tune_selection.json"
    winners = json.load(open(selection)).get("winners") if selection.exists() else None
    json.dump({"final": final["config"], "final_description": final["description"], "winners_rule": winners,
               "rows": rows}, open(OUT_TUNING / "tuning_summary.json", "w"), indent=1, default=float)
    for r in rows:
        print(f"{r['description']:42s} val {r['val_f1']:.3f}+-{r['val_f1_std']:.3f}  dev {r['dev_f1']:.3f}+-{r['dev_f1_std']:.3f}"
              f"  diff {r['dev_diff_vs_base']:+.3f} [{r['diff_ci_lo']:+.3f},{r['diff_ci_hi']:+.3f}]  ECE {r['ece_dev']:.3f}")
    print("final:", final["description"])


if __name__ == "__main__":
    main()
