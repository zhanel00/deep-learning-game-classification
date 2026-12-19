"""(b) Low-level image statistics: web train (sample) / web val / phone dev, on the 224 crop the model sees.
Wasserstein-1 distance per statistic, divided by the std of web train (so the numbers are comparable).
Baseline: train vs val (same domain) shows what "no shift" looks like.
Outputs: b1_lowlevel_hist.png, b2_wasserstein.csv, b_summary.json
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

import gap_common as G

Z = np.load(G.OUT / "extract_v3c_s0.npz")
names = list(Z["stat_names"])
tr, va, dv = Z["train_stats"], Z["val_stats"], Z["dev_stats"]
LOGS = {"sharpness"}

def circ_w1(a, b):
    """W1 on the circle for hue (degrees): minimise over rotations of the unrolled distribution."""
    return min(wasserstein_distance((a + s) % 360, (b + s) % 360) for s in range(0, 360, 10))

rows, summ = [], {}
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5)); axes = axes.flat
for k, n in enumerate(names):
    a, b, c = tr[:, k], va[:, k], dv[:, k]
    if n in LOGS:
        a, b, c = np.log10(a + 1), np.log10(b + 1), np.log10(c + 1)
    w = circ_w1 if n == "hue" else wasserstein_distance
    sd = a.std() if n != "hue" else 60.0
    d_tv, d_td, d_vd = w(a, b) / sd, w(a, c) / sd, w(b, c) / sd
    rows.append({"stat": n + (" (log10)" if n in LOGS else ""), "train_mean": a.mean(), "val_mean": b.mean(),
                 "dev_mean": c.mean(), "W1_train_val_std": d_tv, "W1_train_dev_std": d_td, "W1_val_dev_std": d_vd})
    ax = axes[k]
    bins = np.linspace(min(a.min(), b.min(), c.min()), max(a.max(), b.max(), c.max()), 40)
    for x, lab in [(a, "web train"), (b, "web val"), (c, "phone dev")]:
        ax.hist(x, bins, density=True, histtype="step", lw=2, label=lab)
    ax.set_title(f"{n}{' (log10)' if n in LOGS else ''}\nW1/std: train-val {d_tv:.2f}, train-dev {d_td:.2f}", fontsize=9)
axes[0].legend(fontsize=8)
w_sorted = sorted(rows, key=lambda r: -r["W1_train_dev_std"])
ax = axes[7]
ax.barh([r["stat"] for r in w_sorted][::-1], [r["W1_train_dev_std"] for r in w_sorted][::-1], label="train vs dev")
ax.barh([r["stat"] for r in w_sorted][::-1], [r["W1_train_val_std"] for r in w_sorted][::-1], label="train vs val", alpha=.8)
ax.set_title("W1 / std(train)", fontsize=9); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(G.OUT / "b1_lowlevel_hist.png", dpi=120); plt.close(fig)

with open(G.OUT / "b2_wasserstein.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in w_sorted:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
summ = {r["stat"]: {"train": round(float(r["train_mean"]), 3), "val": round(float(r["val_mean"]), 3),
                    "dev": round(float(r["dev_mean"]), 3), "W1_tv": round(r["W1_train_val_std"], 2),
                    "W1_td": round(r["W1_train_dev_std"], 2)} for r in w_sorted}
json.dump(summ, open(G.OUT / "b_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
