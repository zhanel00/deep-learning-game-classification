"""(d) Embedding space of v3c_s0 (768-d, before the last Linear).
- UMAP of web train sample + web val + phone dev, coloured by class and by domain.
- Domain classifier: logistic regression web-val vs phone-dev, 5-fold stratified GROUP CV AUROC (groups: web source group / phone capture burst)
  (balanced by subsampling web val to the dev size, repeated 20 times).
- kNN-to-train: label phone-dev photos by their k=5 nearest web-train neighbours (cosine);
  if kNN accuracy ~ model accuracy, the errors come from the representation, not the head.
Outputs: d1_umap.png, d_summary.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import csv
from pathlib import PurePosixPath
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

import gap_common as G

Z = np.load(G.OUT / "extract_v3c_s0.npz")
classes = list(Z["classes"]); K = len(classes)
Etr, Eva, Edv = (normalize(Z[f"{s}_emb"]) for s in ("train", "val", "dev"))
ytr, yva, ydv = Z["train_y"], Z["val_y"], Z["dev_y"]
ind = ydv >= 0
# groups: web rows -> their "group" column (video / source), dev photos -> capture burst (scene_id), so near-identical
# shots never sit in both the fitting and the scoring fold
web_group = {r["path"]: r["group"] for r in csv.DictReader(open(G.WEB_SPLIT, encoding="utf-8"))}
gva = np.array(["w:" + web_group[f] for f in Z["val_files"]]); gtr = np.array(["w:" + web_group[f] for f in Z["train_files"]])
lab_rows = list(csv.DictReader(open(G.LABELS, encoding="utf-8-sig")))
scene_by_stem = {}
for r in lab_rows:
    scene_by_stem.setdefault(PurePosixPath(r["file"]).stem.lower(), []).append(r["scene_id"])
def dev_scene(f):
    s = scene_by_stem[PurePosixPath(f).stem.lower()]
    assert len(s) == 1; return "p:" + s[0]
gdv = np.array([dev_scene(f) for f in Z["dev_files"]])

# ---- domain classifier AUROC ----
rng = np.random.default_rng(0)
aucs = []
for rep in range(20):
    idx = rng.choice(len(Eva), size=len(Edv), replace=False)
    X = np.vstack([Eva[idx], Edv]); d = np.r_[np.zeros(len(idx)), np.ones(len(Edv))]; g = np.r_[gva[idx], gdv]
    p = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, d, g):
        p[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    aucs.append(roc_auc_score(d, p))
# same procedure web train vs web val as the "no shift" baseline
base = []
for rep in range(20):
    a = rng.choice(len(Etr), size=len(Edv), replace=False); b = rng.choice(len(Eva), size=len(Edv), replace=False)
    X = np.vstack([Etr[a], Eva[b]]); d = np.r_[np.zeros(len(a)), np.ones(len(b))]; g = np.r_[gtr[a], gva[b]]
    p = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, d, g):
        p[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    base.append(roc_auc_score(d, p))

# ---- kNN to train ----
knn = KNeighborsClassifier(5, metric="cosine").fit(Etr, ytr)
knn_dev = knn.predict(Edv[ind]); knn_val = knn.predict(Eva)
model_dev = Z["dev_logits"][ind].argmax(1); model_val = Z["val_logits"].argmax(1)
agree = (knn_dev == model_dev).mean()
# distance to nearest train neighbour: val vs dev
from sklearn.neighbors import NearestNeighbors
nn_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(Etr)
dist_val = nn_.kneighbors(Eva)[0][:, 0]; dist_dev = nn_.kneighbors(Edv[ind])[0][:, 0]
ok_dev = model_dev == ydv[ind]

# ---- UMAP ----
X = np.vstack([Etr, Eva, Edv])
dom = np.r_[np.zeros(len(Etr)), np.ones(len(Eva)), 2 * np.ones(len(Edv))]
lab = np.r_[ytr, yva, ydv]
U = umap.UMAP(n_neighbors=30, min_dist=0.2, metric="cosine", random_state=0).fit_transform(X)
cmap = plt.get_cmap("tab20")
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
ax = axes[0]
for k in range(K):
    m = (lab == k) & (dom < 2)
    ax.scatter(U[m, 0], U[m, 1], s=3, color=cmap(k), alpha=.35)
for k in range(K):
    m = (lab == k) & (dom == 2)
    ax.scatter(U[m, 0], U[m, 1], s=60, color=cmap(k), edgecolor="k", marker="*", label=G.SHORT[classes[k]])
m = (lab == -1) & (dom == 2)
ax.scatter(U[m, 0], U[m, 1], s=60, color="white", edgecolor="k", marker="X", label="OOD (dev)")
ax.set_title("UMAP by class: dots = web train+val, stars = phone dev"); ax.legend(fontsize=8, markerscale=1, ncol=2)
ax = axes[1]
for v, col, lb, s in [(0, "#9bbbd9", "web train", 3), (1, "#f0a35e", "web val", 3), (2, "#c0392b", "phone dev", 30)]:
    m = dom == v; ax.scatter(U[m, 0], U[m, 1], s=s, color=col, alpha=.5 if v < 2 else .9, label=lb)
ax.set_title(f"UMAP by domain; domain classifier AUROC val-vs-dev {np.mean(aucs):.2f} "
             f"(train-vs-val {np.mean(base):.2f})"); ax.legend()
for a in axes:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(G.OUT / "d1_umap.png", dpi=120); plt.close(fig)

summ = {
    "domain_auroc_val_vs_dev": [round(float(np.mean(aucs)), 3), round(float(np.std(aucs)), 3)],
    "domain_auroc_train_vs_val_baseline": [round(float(np.mean(base)), 3), round(float(np.std(base)), 3)],
    "knn5_acc_dev": round(float((knn_dev == ydv[ind]).mean()), 3),
    "model_acc_dev": round(float(ok_dev.mean()), 3),
    "knn5_acc_val": round(float((knn_val == yva).mean()), 3),
    "model_acc_val": round(float((model_val == yva).mean()), 3),
    "knn_model_agreement_dev": round(float(agree), 3),
    "nn_cosine_dist_median": {"val": round(float(np.median(dist_val)), 3), "dev": round(float(np.median(dist_dev)), 3),
                              "dev_correct": round(float(np.median(dist_dev[ok_dev])), 3),
                              "dev_wrong": round(float(np.median(dist_dev[~ok_dev])), 3)},
}
json.dump(summ, open(G.OUT / "d_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
