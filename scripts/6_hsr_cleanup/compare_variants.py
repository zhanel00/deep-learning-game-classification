"""Compare the HSR variants with v3 on web val + phone dev only, apply the pre-set rule, and summarise the per-epoch
training losses ("persistently hard" images). No test photo is used here.

Outputs (results/hsr_cleanup/): compare_val_dev.csv, recall_per_class_dev.csv, recall_per_class_val.csv,
persistently_hard.csv, decision.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import data  # noqa: E402
import demo_utils as D  # noqa: E402
import metrics  # noqa: E402
from paths import REPO, RUNS, TD  # noqa: E402

V3 = [RUNS / f"nb_20261219_1929_v3_convnext_tiny_lr0.0001_s{s}" for s in range(3)]
VARIANTS = {"a: v3": V3}
VARIANTS |= {f"{v}: {d}": [RUNS / f"hsr_{v}_convnext_tiny_lr0.0001_s{s}" for s in range(3)]
             for v, d in (("b", "HSR cleaned"), ("bl", "cleaned + loss>1 removed"), ("c", "cleaned + hard mining"))}
SPLITS = {"b": "v3_hsrclean", "bl": "v3_hsrclean_loss1", "c": "v3_hsrclean"}
OUT = REPO / "results" / "hsr_cleanup"
MIN_DEV_GAIN, MAX_VAL_DROP = 0.01, 0.005


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    classes = data.class_names(TD / "pilot_split_v3_cache.csv")
    k = len(classes)
    rows, rec_dev, rec_val, base = [], {}, {}, None
    for name, runs in VARIANTS.items():
        runs = [r for r in runs if (r / "preds.npz").exists()]
        if len(runs) < 3:
            print("not finished:", name)
            continue
        preds = D.load_preds(runs)
        for z in preds:
            assert list(z["classes"]) == classes and list(z["val_path"]) == list(preds[0]["val_path"])
        b = D.bootstrap_dev_and_drop(preds)            # same bootstrap seed -> same resamples -> paired deltas
        y_dev = D.dev_labels(preds[0])
        known = y_dev >= 0
        dev_f1 = [metrics.macro_f1(y_dev[known], z["dev_prob"][known].argmax(1), k)[0] for z in preds]
        val_f1 = [metrics.macro_f1(z["val_y"], z["val_prob"].argmax(1), k)[0] for z in preds]
        rec_dev[name] = np.mean([metrics.macro_f1(y_dev[known], z["dev_prob"][known].argmax(1), k)[1] for z in preds], 0)
        rec_val[name] = np.mean([metrics.macro_f1(z["val_y"], z["val_prob"].argmax(1), k)[1] for z in preds], 0)
        row = {"variant": name, "val_f1": np.mean(val_f1), "val_std": np.std(val_f1), "dev_f1": np.mean(dev_f1),
               "dev_std": np.std(dev_f1), "dev_ci_lo": b["dev_ci"][0], "dev_ci_hi": b["dev_ci"][1]}
        if base is None:
            base = (row, b["boot_dev"])
        else:
            d = b["boot_dev"] - base[1]
            row |= {"d_val": row["val_f1"] - base[0]["val_f1"], "d_dev": row["dev_f1"] - base[0]["dev_f1"],
                    "d_dev_ci_lo": np.percentile(d, 2.5), "d_dev_ci_hi": np.percentile(d, 97.5),
                    "p_d_dev_le_0": float((d <= 0).mean())}
            row["passes_rule"] = bool(row["d_dev"] >= MIN_DEV_GAIN and -row["d_val"] <= MAX_VAL_DROP)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("variant")
    table.round(4).to_csv(OUT / "compare_val_dev.csv")
    short = [data.SHORT[c] for c in classes]
    pd.DataFrame(rec_dev, index=short).T.round(3).to_csv(OUT / "recall_per_class_dev.csv")
    pd.DataFrame(rec_val, index=short).T.round(3).to_csv(OUT / "recall_per_class_val.csv")
    winners = [v for v in table.index if table.loc[v].get("passes_rule") is True]
    json.dump({"rule": f"dev macro-F1 >= +{MIN_DEV_GAIN} and val drop <= {MAX_VAL_DROP} vs v3 (mean of 3 seeds)",
               "passes": winners, "official_model": "v3 (unchanged, docs/POSTHOC_HSR_PROTOCOL.md)"},
              open(OUT / "decision.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
    print("\nrecall dev:\n", pd.DataFrame(rec_dev, index=short).T.round(2).to_string())
    print("\nrecall val (HSR, Genshin):\n", pd.DataFrame(rec_val, index=short).T[["HSR", "Genshin"]].round(3).to_string())
    print("\npasses the rule:", winners or "none")

    # persistently hard: loss > 1 in >= 7 of 10 epochs (training pass), per class, vs the one-shot v3 loss > 1
    v3loss = pd.read_csv(REPO / "outputs" / "hsr_cleanup" / "train_losses.csv").set_index("path")["loss_mean"]
    hard_rows = []
    for v, split in SPLITS.items():
        train = data.web_rows("train", TD / f"pilot_split_{split}_cache.csv")
        for s in range(3):
            f = RUNS / f"hsr_{v}_convnext_tiny_lr0.0001_s{s}" / "per_sample_loss.npy"
            if not f.exists():
                continue
            L = np.load(f)
            n_high = (np.nan_to_num(L, nan=0) > 1).sum(0)
            n_seen = (~np.isnan(L)).sum(0)
            for i in np.where((n_high >= 7) | ((n_seen > 0) & (n_high >= 0.7 * n_seen) & (n_seen >= 5)))[0]:
                hard_rows.append({"variant": v, "seed": s, "path": train[i]["path"], "class": data.SHORT[train[i]["class"]],
                                  "epochs_loss_gt1": int(n_high[i]), "epochs_seen": int(n_seen[i]),
                                  "v3_loss_mean": float(v3loss.get(train[i]["path"], np.nan))})
    hard = pd.DataFrame(hard_rows)
    hard.to_csv(OUT / "persistently_hard.csv", index=False)
    if len(hard):
        per = hard.groupby(["variant", "seed"]).path.nunique().unstack(0)
        print("\npersistently hard images per seed (loss > 1 in >= 7 epochs):\n", per.to_string())
        h0 = hard[hard.variant == "b"]
        print("variant b, by class (union of seeds):", h0.drop_duplicates("path")["class"].value_counts().to_dict())
        print("of these, v3 one-shot loss > 1:", int((h0.drop_duplicates("path").v3_loss_mean > 1).sum()),
              "of", h0.path.nunique())


if __name__ == "__main__":
    main()
