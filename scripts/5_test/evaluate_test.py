"""The ONE evaluation of the frozen phone test set (see docs/TEST_PROTOCOL.md).

Runs only if the git tag test-set-v1 exists, and only once: it stops if results/test/test_results.json exists.
Model, T, tau, metrics and subsets are fixed in docs/TEST_PROTOCOL.md, committed before the tag.

    python repo\\scripts\\5_test\\evaluate_test.py

Writes numbers and plots without photos to repo/results/test/, and the per-photo predictions to private/test/.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import data  # noqa: E402
import demo_utils as D  # noqa: E402
import metrics  # noqa: E402
import networks  # noqa: E402
from paths import DEMO_CACHE, PRIVATE, REPO, RUNS  # noqa: E402

RUN_NAMES = [f"nb_20261219_1929_v3_convnext_tiny_lr0.0001_s{s}" for s in (0, 1, 2)]
OVERLAP_CSV = REPO / "phone_set" / "test_overlap_scenes.csv"
LABELS_CSV = REPO / "phone_set" / "labels.csv"
OUT = REPO / "results" / "test"
OUT_PRIVATE = PRIVATE / "test"
TARGET_ACCURACY = 0.90
KNN_K = 5


def main():
    D.assert_test_unlocked(REPO, "test-set-v1")                  # raises without the tag
    if (OUT / "test_results.json").exists() and "--force" not in sys.argv:
        raise SystemExit("The test set was already evaluated (results/test/test_results.json). It is evaluated once.")
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_PRIVATE.mkdir(parents=True, exist_ok=True)

    runs = [RUNS / n for n in RUN_NAMES]
    preds = D.load_preds(runs)                                    # web val + phone dev, saved at training time
    classes = list(preds[0]["classes"])
    k = len(classes)

    # T and tau: the same code as notebook sections 5 and 6, on seed 0 (web val -> T, phone dev -> tau)
    z0 = preds[0]
    y_val, y_dev = z0["val_y"], D.dev_labels(z0)
    log_val, log_dev = metrics.log_probs(z0["val_prob"]), metrics.log_probs(z0["dev_prob"])
    T = metrics.fit_temperature(log_val, y_val)
    p_dev = metrics.apply_temperature(log_dev, T)
    tau = metrics.threshold_for_accuracy(p_dev.max(1), (p_dev.argmax(1) == y_dev) & (y_dev >= 0), TARGET_ACCURACY)

    # test rows and labels
    rows = data.test_rows(unlocked=True)
    y = np.array([classes.index(r["class"]) if r["class"] in classes else -1 for r in rows])
    known = y >= 0
    stem = lambda f: Path(f).stem.lower()                         # noqa: E731
    labels = {stem(r["file"]): r for r in data.read_csv(LABELS_CSV)}
    burst = np.array([labels[stem(r["file"])]["scene_id"] for r in rows])
    overlap = {stem(r["file"]) for r in data.read_csv(OVERLAP_CSV)}
    clean = np.array([stem(r["file"]) not in overlap for r in rows])
    print(f"test photos {len(rows)}: 11 games {known.sum()}, OOD {(~known).sum()}, clean subset {(clean & known).sum()} "
          f"of the 11 games; T = {T:.3f}, tau = {tau:.3f}")

    # predictions of the 3 seeds (+ embeddings of seed 0 for kNN OOD)
    ds = data.PhoneTestDataset(rows, data.eval_transform())
    probs, emb0 = [], None
    for i, run in enumerate(runs):
        model, run_classes, _ = networks.load_trained(run)
        assert list(run_classes) == classes
        if i == 0:
            p, emb0 = networks.predict(model, ds, batch_size=32, workers=0, embeddings=True)
        else:
            p = networks.predict(model, ds, batch_size=32, workers=0)
        probs.append(p)
        del model
    np.savez_compressed(OUT_PRIVATE / "test_preds.npz", classes=np.array(classes), prob=np.stack(probs),
                        files=np.array([r["file"] for r in rows]), cls=np.array([r["class"] for r in rows]))

    # 1. macro-F1 / accuracy: mean +- std over seeds, group bootstrap CI (capture bursts within each class)
    def f1_acc(mask):
        f1 = [metrics.macro_f1(y[mask], p[mask].argmax(1), k)[0] for p in probs]
        acc = [np.mean(p[mask].argmax(1) == y[mask]) for p in probs]
        by_class = metrics.groups_by_class(y, burst, mask)
        rng = np.random.default_rng(metrics.BOOT_SEED)
        boot = np.zeros(metrics.N_BOOT)
        for b in range(metrics.N_BOOT):
            idx = metrics.resample_groups(by_class, rng)
            boot[b] = np.mean([metrics.macro_f1(y[idx], p[idx].argmax(1), k)[0] for p in probs])
        lo, hi = metrics.percentile_ci(boot)
        return {"n": int(mask.sum()), "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1)),
                "macro_f1_per_seed": [round(float(v), 4) for v in f1], "macro_f1_ci95": [float(lo), float(hi)],
                "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc))}

    res = {"date": datetime.now().isoformat(timespec="seconds"), "runs": RUN_NAMES, "T": T, "tau": tau,
           "all_387": f1_acc(known), "clean_351": f1_acc(known & clean)}

    # web val and phone dev of the same runs, for the domain-drop table
    res["web_val_macro_f1_mean"] = float(np.mean([metrics.macro_f1(z["val_y"], z["val_prob"].argmax(1), k)[0] for z in preds]))
    dk = y_dev >= 0
    res["phone_dev_macro_f1_mean"] = float(np.mean([metrics.macro_f1(y_dev[dk], z["dev_prob"][dk].argmax(1), k)[0] for z in preds]))

    # 2. per-class recall (mean over seeds) and the pooled confusion matrix
    recall = np.mean([metrics.macro_f1(y[known], p[known].argmax(1), k)[1] for p in probs], axis=0)
    recall_clean = np.mean([metrics.macro_f1(y[known & clean], p[known & clean].argmax(1), k)[1] for p in probs], axis=0)
    n_cls = np.bincount(y[known], minlength=k)
    with open(OUT / "test_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "n_test", "recall_all", "recall_clean"])
        for i, c in enumerate(classes):
            w.writerow([c, int(n_cls[i]), round(float(recall[i]), 3), round(float(recall_clean[i]), 3)])
    cm = sum(metrics.confusion_matrix(y[known], p[known].argmax(1), k) for p in probs)
    np.savetxt(OUT / "test_confusion_pooled_3seeds.csv", cm, fmt="%d", delimiter=",", header=",".join(classes))

    # 3. calibration (seed 0): ECE before / after the fixed T, 11 games only
    lp = metrics.log_probs(probs[0])
    ok0 = lp.argmax(1) == y
    before, after = np.exp(lp[known]).max(1), metrics.apply_temperature(lp[known], T).max(1)
    res["calibration_seed0"] = {"ece_before": metrics.ece(before, ok0[known], metrics.ECE_BINS_DEV),
                                "ece_after": metrics.ece(after, ok0[known], metrics.ECE_BINS_DEV),
                                "mean_conf_after": float(after.mean()), "accuracy": float(ok0[known].mean())}

    # 4. selective prediction at tau (seed 0, T applied); an accepted OOD photo is an error
    pt = metrics.apply_temperature(lp, T)
    conf, ok = pt.max(1), (pt.argmax(1) == y) & known
    sel = {}
    for name, m in (("11_games", known), ("11_games_clean", known & clean), ("incl_ood", np.ones(len(y), bool))):
        a = conf[m] >= tau
        sel[name] = {"n": int(m.sum()), "coverage": float(a.mean()),
                     "selective_accuracy": float(ok[m][a].mean()) if a.any() else None, "aurc": metrics.aurc(conf[m], ok[m])}
    sel["ood_only"] = {"n": int((~known).sum()), "accepted_share": float((conf[~known] >= tau).mean())}
    res["selective_seed0"] = sel

    # 5. OOD detection (seed 0): max softmax and kNN-5 cosine distance to the cached train embeddings
    from sklearn.neighbors import NearestNeighbors
    cache = np.load(DEMO_CACHE / f"emb_{RUN_NAMES[0]}_150_v2.npz", allow_pickle=True)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    dist = NearestNeighbors(n_neighbors=KNN_K, metric="cosine").fit(unit(cache["train_emb"])) \
        .kneighbors(unit(emb0))[0].mean(1)
    res["ood_seed0"] = {"n_ood": int((~known).sum()), "n_known": int(known.sum()),
                        "auroc_max_softmax": float(metrics.auroc(-conf[~known], -conf[known])),
                        "auroc_knn5": float(metrics.auroc(dist[~known], dist[known]))}

    with open(OUT / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

    # plot: confusion matrix (numbers only, no photos)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    D.plot_confusion(ax, cm, [data.SHORT[c] for c in classes], "phone TEST, 3 seeds pooled (row-normalised)")
    plt.tight_layout()
    fig.savefig(OUT / "test_confusion.png", dpi=150)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
