"""(a) Error analysis on phone-DEV v2 (112 photos) vs web val, model v3c seeds 0-2.

Inputs: runs/pilot_v3c_s{0,1,2}/metrics.json (val confusion) and phone_dev_preds.csv (dev, from eval_phone_dev.py),
extract_v3c_s0.npz (s0 probabilities on val and dev for confidence / calibration).
Outputs (outputs/gap/): a1_confusion_val_vs_dev.png, a2_pairs.csv, a3_gap_contribution.png/.csv,
a4_recall_by_scene_photographer.png/.csv, a5_confidence_hist.png, a6_reliability.png, a_summary.json
"""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gap_common as G

SEEDS = [0, 1, 2]
classes = G.classes(); K = len(classes); ci = {c: i for i, c in enumerate(classes)}
names = [G.SHORT[c] for c in classes]
OUT = G.OUT


def f1_per_class(cm):
    tp = np.diag(cm); rec = tp / np.maximum(cm.sum(1), 1); prec = tp / np.maximum(cm.sum(0), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0), rec


# ---------- confusions per seed ----------
val_cms, dev_cms, dev_preds = [], [], []
for s in SEEDS:
    run = G.RUNS / f"pilot_v3c_s{s}"
    val_cms.append(np.array(json.load(open(run / "metrics.json"))["confusion"]))
    rows = list(csv.DictReader(open(run / "phone_dev_preds.csv", encoding="utf-8")))
    cm = np.zeros((K, K), int)
    for r in rows:
        if r["true"] in ci:
            cm[ci[r["true"]], ci[r["pred"]]] += 1
    dev_cms.append(cm); dev_preds.append(rows)
val_cm, dev_cm = sum(val_cms), sum(dev_cms)
vn = val_cm / val_cm.sum(1, keepdims=True); dn = dev_cm / dev_cm.sum(1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
for ax, m, title in [(axes[0], vn, f"web val (n={val_cm.sum() // 3} x 3 seeds)"),
                     (axes[1], dn, f"phone dev v2 (n={dev_cm.sum() // 3} x 3 seeds)")]:
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), names, rotation=60, ha="right"); ax.set_yticks(range(K), names)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title + ", row-normalised")
    for i in range(K):
        for j in range(K):
            if m[i, j] >= 0.02:
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > 0.5 else "black")
fig.tight_layout(); fig.savefig(OUT / "a1_confusion_val_vs_dev.png", dpi=130); plt.close(fig)

# ---------- confusion pairs: new / amplified ----------
pairs = []
for i in range(K):
    for j in range(K):
        if i != j and (dev_cm[i, j] or val_cm[i, j]):
            v, d = vn[i, j], dn[i, j]
            kind = "new" if v < 0.01 and d >= 0.05 else ("amplified" if d >= 0.05 and d >= 3 * v else
                                                          ("present in both" if d >= 0.05 else "minor"))
            pairs.append({"true": names[i], "pred": names[j], "val_rate": round(v, 3), "dev_rate": round(d, 3),
                          "dev_count_3seeds": int(dev_cm[i, j]), "kind": kind})
pairs.sort(key=lambda p: -p["dev_rate"])
with open(OUT / "a2_pairs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)

# ---------- per-class contribution to the macro-F1 gap ----------
fv = np.mean([f1_per_class(c)[0] for c in val_cms], 0)
fd = np.mean([f1_per_class(c)[0] for c in dev_cms], 0)
contrib = (fv - fd) / K
order = np.argsort(-contrib)
with open(OUT / "a3_gap_contribution.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["class", "f1_val", "f1_dev", "contribution_to_gap"])
    for i in order:
        w.writerow([names[i], round(fv[i], 3), round(fd[i], 3), round(contrib[i], 4)])
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar([names[i] for i in order], contrib[order], color=["#c0504d" if c > 0 else "#4f81bd" for c in contrib[order]])
ax.set_ylabel("share of macro-F1 gap"); ax.tick_params(axis="x", rotation=45)
ax.set_title(f"Macro-F1 gap {fv.mean() - fd.mean():.3f} (val {fv.mean():.3f} -> dev {fd.mean():.3f}), "
             "per-class contribution, mean of 3 seeds", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "a3_gap_contribution.png", dpi=130); plt.close(fig)

# ---------- recall by content type and photographer ----------
acc = defaultdict(lambda: [0, 0])
for rows in dev_preds:
    for r in rows:
        if r["true"] not in ci:
            continue
        ok = r["true"] == r["pred"]
        for key in (("scene", G.content_type(r["file"])), ("photographer", G.photographer(r["file"])),
                    ("class x photographer", f"{G.SHORT[r['true']]}/{G.photographer(r['file'])}")):
            acc[key][0] += ok; acc[key][1] += 1
with open(OUT / "a4_recall_by_scene_photographer.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["group", "value", "correct_3seeds", "total_3seeds", "accuracy"])
    for (g, v), (ok, n) in sorted(acc.items()):
        w.writerow([g, v, ok, n, round(ok / n, 3)])
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [5, 2]})
for ax, g in zip(axes, ["scene", "photographer"]):
    items = sorted((v, ok / n, n // 3) for (gg, v), (ok, n) in acc.items() if gg == g)
    ax.bar([f"{v}\n(n={n})" for v, _, n in items], [a for _, a, _ in items], color="#4f81bd")
    ax.set_ylim(0, 1); ax.set_title(f"dev accuracy by {g} (3 seeds pooled)")
    for k, (_, a, _) in enumerate(items):
        ax.text(k, a + 0.02, f"{a:.2f}", ha="center")
fig.tight_layout(); fig.savefig(OUT / "a4_recall_by_scene_photographer.png", dpi=130); plt.close(fig)

# ---------- confidence and calibration (s0) ----------
Z = np.load(OUT / "extract_v3c_s0.npz")
def soft(l):
    e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
pv, pd = soft(Z["val_logits"]), soft(Z["dev_logits"])
yv, yd = Z["val_y"], Z["dev_y"]
ind = yd >= 0
cv, okv = pv.max(1), pv.argmax(1) == yv
cd, okd = pd[ind].max(1), pd[ind].argmax(1) == yd[ind]
cood = pd[~ind].max(1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
bins = np.linspace(0, 1, 21)
for ax, c, ok, title in [(axes[0], cv, okv, "web val"), (axes[1], cd, okd, "phone dev")]:
    ax.hist(c[ok], bins, alpha=.7, label=f"correct ({ok.sum()})", density=True)
    ax.hist(c[~ok], bins, alpha=.7, label=f"wrong ({(~ok).sum()})", density=True)
    if title == "phone dev":
        ax.hist(cood, bins, histtype="step", lw=2, color="k", label=f"OOD games ({len(cood)})", density=True)
    ax.set_title(f"{title}: max softmax, v3c_s0"); ax.set_xlabel("confidence"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "a5_confidence_hist.png", dpi=130); plt.close(fig)


def reliability(conf, ok, nb):
    edges = np.linspace(0, 1, nb + 1); ece = 0; pts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean()); pts.append((conf[m].mean(), ok[m].mean(), m.sum()))
    return ece, pts


ece_v, pts_v = reliability(cv, okv, 15)
ece_d, pts_d = reliability(cd, okd, 8)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "k--", lw=1)
for pts, lab in [(pts_v, f"web val ECE={ece_v:.3f}"), (pts_d, f"phone dev ECE={ece_d:.3f}")]:
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=lab)
ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy"); ax.set_title("Reliability, v3c_s0"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "a6_reliability.png", dpi=130); plt.close(fig)

summ = {
    "val_macro_f1_mean3": float(fv.mean()), "dev_macro_f1_mean3": float(fd.mean()), "gap": float(fv.mean() - fd.mean()),
    "top_gap_classes": [(names[i], round(float(contrib[i]), 3), round(float(fv[i]), 2), round(float(fd[i]), 2)) for i in order[:5]],
    "top_dev_pairs": [(p["true"], p["pred"], p["val_rate"], p["dev_rate"], p["kind"]) for p in pairs[:8]],
    "acc_by_scene": {v: round(ok / n, 3) for (g, v), (ok, n) in acc.items() if g == "scene"},
    "acc_by_photographer": {v: round(ok / n, 3) for (g, v), (ok, n) in acc.items() if g == "photographer"},
    "s0_conf_mean": {"val_correct": float(cv[okv].mean()), "val_wrong": float(cv[~okv].mean()),
                     "dev_correct": float(cd[okd].mean()), "dev_wrong": float(cd[~okd].mean()), "dev_ood": float(cood.mean())},
    "ece": {"val": float(ece_v), "dev": float(ece_d)},
    "s0_val_acc_check": float(okv.mean()),
}
json.dump(summ, open(OUT / "a_summary.json", "w"), indent=2)
print(json.dumps(summ, indent=1))
