"""Model comparison table and figures (web val + phone DEV only; phone test rows are never read).

Final runs: the chosen lr of every model (outputs/models/chosen_lr.json) with seeds 0, 1, 2; CLIP zero-shot and linear
probe: one run each. Per model (mean over seeds): web val macro-F1 (all / YouTube / Steam trailer / other web),
phone dev macro-F1 (104 photos of the 11 games), domain drop = val F1 - dev F1, ECE on dev, OOD AUROC by max softmax
(8 OOD photos: indicative only), parameters, GMACs, seconds per epoch, peak GPU memory.

Uncertainty: group bootstrap (metrics.N_BOOT resamples). Dev: photo series resampled within each class, the SAME
resample for every model (paired). Val: video groups resampled within each class.
Selection rule (fixed before the results): best mean dev macro-F1; models whose 95 % CI overlaps the best one's are
tied, and a tie is broken by the smaller domain drop, then lower ECE, then fewer parameters.
Outputs (outputs/models/): results.csv, pairwise_vs_best.csv, bootstrap_dev_f1.csv, summary.json and 4 figures.
"""
import csv
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import SHORT, read_csv
from experiments import MODEL_NAMES, SEEDS, comparison_run
from metrics import (BOOT_SEED, ECE_BINS_DEV, ECE_BINS_VAL, N_BOOT, auroc, ece, groups_by_class, macro_f1,
                     percentile_ci, reliability_points, resample_groups)
from paths import LABELS, OUT_MODELS, RUNS, WEB_SPLIT

N_TRAIN_IMAGES = len([r for r in read_csv(WEB_SPLIT) if r["split"] == "train"])
GMACS = json.load(open(OUT_MODELS / "gflops.json"))     # forward GMACs per 224 px image (count_flops.py)


def load_runs():
    """{model: [run folders]} for the chosen lr of every model, plus the two CLIP runs."""
    chosen = json.load(open(OUT_MODELS / "chosen_lr.json"))
    runs = {}
    for model, lr in chosen.items():
        runs[model] = [d for d in (comparison_run(model, lr, s) for s in SEEDS) if (d / "preds.npz").exists()]
    for model in ("clip_zeroshot", "clip_linprobe"):
        d = RUNS / f"cmp_{model}_s0"
        if (d / "preds.npz").exists():
            runs[model] = [d]
    return {m: r for m, r in runs.items() if r}, chosen


def scene_of_dev_files(dev_files):
    """Photo series (scene_id) of every dev photo, from tracker_labels.csv."""
    stem = lambda f: f.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    scene = {stem(r["file"]): r["scene_id"] for r in read_csv(LABELS)}
    return np.array([scene[stem(f)] for f in dev_files])


def main():
    runs, chosen = load_runs()
    first = np.load(next(iter(runs.values()))[0] / "preds.npz")
    classes = list(first["classes"])
    k = len(classes)
    y_dev = np.array([classes.index(c) if c in classes else -1 for c in first["dev_class"]])
    known = y_dev >= 0                                  # the 104 photos of the 11 games (the other 8 are OOD)
    y_val, source = first["val_y"], first["val_source"]
    web_group = {r["path"]: r["group"] for r in read_csv(WEB_SPLIT)}
    val_groups = np.array([web_group[p] for p in first["val_path"]])
    dev_groups = scene_of_dev_files(first["dev_file"])

    # ---- load every run
    preds = {}
    for model, dirs in runs.items():
        preds[model] = []
        for d in dirs:
            z = np.load(d / "preds.npz")
            assert list(z["dev_file"]) == list(first["dev_file"]) and list(z["val_path"]) == list(first["val_path"])
            info = json.load(open(d / "metrics.json"))
            preds[model].append({"val": z["val_prob"], "dev": z["dev_prob"], "params": info.get("params"),
                                 "sec": info.get("sec_per_epoch"), "mem": info.get("peak_mem_GB")})

    # ---- point estimates (per seed, then mean +- std)
    rows, per_seed = [], {}
    source_masks = [("val_f1_youtube", source == "youtube"), ("val_f1_trailer", source == "steam_trailer"),
                    ("val_f1_otherweb", ~np.isin(source, ["youtube", "steam_trailer"]))]
    for model, seed_runs in preds.items():
        vals = defaultdict(list)
        for r in seed_runs:
            pred_val, pred_dev = r["val"].argmax(1), r["dev"].argmax(1)
            conf_dev = r["dev"].max(1)
            vals["val_f1"].append(macro_f1(y_val, pred_val, k)[0])
            for name, mask in source_masks:
                vals[name].append(macro_f1(y_val[mask], pred_val[mask], k)[0])
            f1_dev, recall_dev = macro_f1(y_dev[known], pred_dev[known], k)
            vals["dev_f1"].append(f1_dev)
            vals["dev_recall"].append(recall_dev)
            vals["dev_acc"].append((pred_dev[known] == y_dev[known]).mean())
            vals["drop"].append(vals["val_f1"][-1] - f1_dev)
            vals["ece_dev"].append(ece(conf_dev[known], pred_dev[known] == y_dev[known]))
            vals["ood_auroc"].append(auroc(conf_dev[known], conf_dev[~known]) if (~known).any() else np.nan)
            for key in ("params", "sec", "mem"):
                vals[key].append(r[key] if r[key] is not None else np.nan)
        per_seed[model] = vals
        row = {"model": MODEL_NAMES.get(model, model), "key": model, "lr": chosen.get(model, ""),
               "n_seeds": len(seed_runs)}
        for key in ("val_f1", "val_f1_youtube", "val_f1_trailer", "val_f1_otherweb", "dev_f1", "dev_acc", "drop",
                    "ece_dev", "ood_auroc"):
            row[key] = np.mean(vals[key])
            row[key + "_std"] = np.std(vals[key]) if len(seed_runs) > 1 else np.nan
        gmacs = GMACS.get("clip_vitb16" if model.startswith("clip") else model, np.nan)
        epochs = 0 if model.startswith("clip") else (30 if model == "scratch_resnet18" else 10)
        row.update(params_M=np.nanmean(vals["params"]) / 1e6, gmacs_fwd=gmacs, epochs=epochs,
                   gmacs_x_epochs=gmacs * epochs,
                   # whole training ~ 3 x forward (forward + backward) x train images x epochs, in PFLOP (1 MAC = 2 FLOP)
                   train_PFLOP_approx=3 * 2 * gmacs * 1e9 * N_TRAIN_IMAGES * epochs / 1e15,
                   # median, not mean: one ConvNeXt run shared the GPU with the CLIP job and was slower
                   sec_per_epoch=np.nanmedian(vals["sec"]), peak_mem_GB=np.nanmean(vals["mem"]))
        rows.append(row)

    # ---- group bootstrap (paired over models)
    rng = np.random.default_rng(BOOT_SEED)
    dev_by_class = groups_by_class(y_dev, dev_groups, known)
    val_by_class = groups_by_class(y_val, val_groups)
    models = list(preds)
    dev_pred = {m: [r["dev"].argmax(1) for r in preds[m]] for m in models}
    val_pred = {m: [r["val"].argmax(1) for r in preds[m]] for m in models}
    boot_dev = np.zeros((N_BOOT, len(models)))
    boot_val = np.zeros((N_BOOT, len(models)))
    for b in range(N_BOOT):
        di, vi = resample_groups(dev_by_class, rng), resample_groups(val_by_class, rng)
        for j, m in enumerate(models):
            boot_dev[b, j] = np.mean([macro_f1(y_dev[di], p[di], k)[0] for p in dev_pred[m]])
            boot_val[b, j] = np.mean([macro_f1(y_val[vi], p[vi], k)[0] for p in val_pred[m]])
    for j, m in enumerate(models):
        row = next(r for r in rows if r["key"] == m)
        row["dev_f1_ci_lo"], row["dev_f1_ci_hi"] = percentile_ci(boot_dev[:, j])
        row["drop_ci_lo"], row["drop_ci_hi"] = percentile_ci(boot_val[:, j] - boot_dev[:, j])

    # ---- selection rule
    rows.sort(key=lambda r: -r["dev_f1"])
    best = rows[0]
    jb = models.index(best["key"])
    pairs = []
    for r in rows[1:]:
        diff = boot_dev[:, jb] - boot_dev[:, models.index(r["key"])]
        lo, hi = percentile_ci(diff)
        pairs.append({"best": best["model"], "other": r["model"], "dev_f1_diff": best["dev_f1"] - r["dev_f1"],
                      "diff_ci_lo": lo, "diff_ci_hi": hi, "p_best_not_better": float((diff <= 0).mean()),
                      "ci_overlap": not (r["dev_f1_ci_hi"] < best["dev_f1_ci_lo"])})
    tied = [best] + [r for r, p in zip(rows[1:], pairs) if p["ci_overlap"]]
    winner = sorted(tied, key=lambda r: (round(r["drop"], 3), round(r["ece_dev"], 3), r["params_M"]))[0]
    note = ("best mean dev macro-F1, CI does not overlap the others" if len(tied) == 1 else
            f"{len(tied)} models with overlapping dev CI ({', '.join(r['model'] for r in tied)}); "
            "tie broken by smaller domain drop, then ECE, then params")

    # ---- tables
    cols = ["model", "lr", "n_seeds", "val_f1", "val_f1_std", "val_f1_youtube", "val_f1_trailer", "val_f1_otherweb",
            "dev_f1", "dev_f1_std", "dev_f1_ci_lo", "dev_f1_ci_hi", "dev_acc", "drop", "drop_ci_lo", "drop_ci_hi",
            "ece_dev", "ood_auroc", "params_M", "gmacs_fwd", "epochs", "gmacs_x_epochs", "train_PFLOP_approx",
            "sec_per_epoch", "peak_mem_GB"]

    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else v

    with open(OUT_MODELS / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    with open(OUT_MODELS / "pairwise_vs_best.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]) if pairs else ["best"])
        w.writeheader()
        w.writerows([{key: fmt(v) for key, v in p.items()} for p in pairs])
    np.savetxt(OUT_MODELS / "bootstrap_dev_f1.csv", boot_dev, delimiter=",", header=",".join(models), fmt="%.4f")

    # ---- figures
    names = [r["model"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x, [r["dev_f1"] for r in rows], color=["#c0504d" if r is winner else "#4f81bd" for r in rows])
    ax.errorbar(x, [r["dev_f1"] for r in rows], yerr=[[r["dev_f1"] - r["dev_f1_ci_lo"] for r in rows],
                                                      [r["dev_f1_ci_hi"] - r["dev_f1"] for r in rows]],
                fmt="none", ecolor="k", capsize=4)
    ax.scatter(x, [r["val_f1"] for r in rows], marker="_", s=400, color="k", label="web val F1")
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_ylabel("phone-dev macro-F1 (mean of seeds), 95% bootstrap CI")
    ax.set_title(f"Phone-dev macro-F1 by model (red = selected: {winner['model']})")
    fig.tight_layout()
    fig.savefig(OUT_MODELS / "f1_dev_bar.png", dpi=130)
    plt.close(fig)

    # effective robustness: how far a model is above the line that predicts dev F1 from val F1
    val_f1 = np.array([r["val_f1"] for r in rows])
    dev_f1 = np.array([r["dev_f1"] for r in rows])
    fit = np.array([r["key"] != "clip_zeroshot" for r in rows])
    slope, intercept = np.polyfit(val_f1[fit], dev_f1[fit], 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in rows:
        ax.errorbar(r["val_f1"], r["dev_f1"], yerr=[[r["dev_f1"] - r["dev_f1_ci_lo"]], [r["dev_f1_ci_hi"] - r["dev_f1"]]],
                    fmt="o", capsize=3)
        ax.annotate(r["model"], (r["val_f1"], r["dev_f1"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        r["eff_robustness"] = r["dev_f1"] - (slope * r["val_f1"] + intercept)
    xs = np.linspace(val_f1.min() - .02, val_f1.max() + .02, 10)
    ax.plot(xs, slope * xs + intercept, "k--", lw=1, label=f"fit: dev = {slope:.2f} * val + {intercept:.2f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=.5, label="y = x")
    ax.set_xlim(val_f1.min() - .05, 1)
    ax.set_ylim(max(0, dev_f1.min() - .1), 1)
    ax.set_xlabel("web val macro-F1")
    ax.set_ylabel("phone dev macro-F1")
    ax.set_title("Effective robustness: distance above the fitted line")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_MODELS / "val_vs_dev_scatter.png", dpi=130)
    plt.close(fig)

    recall = np.array([np.mean(per_seed[r["key"]]["dev_recall"], 0) for r in rows])
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(rows) + 2))
    ax.imshow(recall, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(k), [SHORT[c] for c in classes], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), names)
    for i in range(len(rows)):
        for j in range(k):
            ax.text(j, i, f"{recall[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Phone-dev recall per class (mean over seeds)")
    fig.tight_layout()
    fig.savefig(OUT_MODELS / "dev_recall_heatmap.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, r in zip(axes, rows[:3]):
        seed_runs = preds[r["key"]]
        conf_dev = np.concatenate([s["dev"][known].max(1) for s in seed_runs])
        ok_dev = np.concatenate([s["dev"][known].argmax(1) == y_dev[known] for s in seed_runs])
        conf_val = np.concatenate([s["val"].max(1) for s in seed_runs])
        ok_val = np.concatenate([s["val"].argmax(1) == y_val for s in seed_runs])
        for conf, ok, label, bins in [(conf_val, ok_val, "web val", ECE_BINS_VAL), (conf_dev, ok_dev, "phone dev", ECE_BINS_DEV)]:
            pts = reliability_points(conf, ok, bins)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"{label} (ECE {ece(conf, ok, bins):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(r["model"])
        ax.set_xlabel("confidence")
        ax.set_ylabel("accuracy")
        ax.legend(fontsize=8)
    fig.suptitle("Reliability diagrams, top-3 by phone-dev F1 (seeds pooled)")
    fig.tight_layout()
    fig.savefig(OUT_MODELS / "reliability_top3.png", dpi=130)
    plt.close(fig)

    summary = {"selected": winner["model"], "rule_note": note,
               "table": [{key: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                          for key, v in r.items() if key in cols + ["eff_robustness"]} for r in rows],
               "pairwise_vs_best": pairs, "fit": {"slope": slope, "intercept": intercept}}
    json.dump(summary, open(OUT_MODELS / "summary.json", "w"), indent=1, default=float)
    print(json.dumps({"selected": winner["model"], "note": note}, indent=1))
    for r in rows:
        print(f"{r['model']:22s} val {r['val_f1']:.3f}  dev {r['dev_f1']:.3f} [{r['dev_f1_ci_lo']:.3f},{r['dev_f1_ci_hi']:.3f}]"
              f"  drop {r['drop']:.3f}  ECE {r['ece_dev']:.3f}  OOD-AUROC {r['ood_auroc']:.2f}  {r['params_M']:.1f}M"
              f"  seeds={r['n_seeds']}")


if __name__ == "__main__":
    main()
