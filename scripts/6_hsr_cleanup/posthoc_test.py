"""POST-HOC, reference only (docs/POSTHOC_HSR_PROTOCOL.md): each HSR variant is evaluated on the test set once,
after the comparison on val + dev is written. These numbers never choose a variant or change anything; v3 stays the
official model. v3 itself is not re-scored: its saved predictions of the official run are used.

Outputs: results/hsr_cleanup/posthoc_test.csv, posthoc_test_recall.csv (no photos);
private/test/hsr_posthoc_preds.npz (per-photo predictions, private)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import data  # noqa: E402
import demo_utils as D  # noqa: E402
import metrics  # noqa: E402
import networks  # noqa: E402
from paths import PRIVATE, REPO, RUNS  # noqa: E402

OUT = REPO / "results" / "hsr_cleanup"
VARIANTS = {"b": "HSR cleaned", "bl": "cleaned + loss>1 removed", "c": "cleaned + hard mining"}


def main():
    assert (OUT / "decision.json").exists(), "write the val + dev comparison first (compare_variants.py)"
    if (OUT / "posthoc_test.csv").exists() and "--force" not in sys.argv:
        raise SystemExit("already evaluated once: results/hsr_cleanup/posthoc_test.csv")
    D.assert_test_unlocked(REPO, "test-set-v1")
    saved = np.load(PRIVATE / "test" / "test_preds.npz")
    classes = list(saved["classes"])
    k = len(classes)
    rows = data.test_rows(unlocked=True)
    assert [r["file"] for r in rows] == list(saved["files"])
    y = np.array([classes.index(r["class"]) if r["class"] in classes else -1 for r in rows])
    known = y >= 0
    stem = lambda f: Path(f).stem.lower()                         # noqa: E731
    overlap = {stem(r["file"]) for r in data.read_csv(REPO / "phone_set" / "test_overlap_scenes.csv")}
    clean = np.array([stem(r["file"]) not in overlap for r in rows]) & known

    probs = {"a: v3 (official)": list(saved["prob"])}
    ds = data.PhoneTestDataset(rows, data.eval_transform())
    for v, desc in VARIANTS.items():
        probs[f"{v}: {desc}"] = []
        for s in range(3):
            model, run_classes, _ = networks.load_trained(RUNS / f"hsr_{v}_convnext_tiny_lr0.0001_s{s}")
            assert list(run_classes) == classes
            probs[f"{v}: {desc}"].append(networks.predict(model, ds, batch_size=32, workers=0))
            del model
    np.savez_compressed(PRIVATE / "test" / "hsr_posthoc_preds.npz", files=np.array(list(saved["files"])),
                        **{n.split(":")[0]: np.stack(p) for n, p in probs.items()})

    table, recall = [], {}
    for name, ps in probs.items():
        f_all = [metrics.macro_f1(y[known], p[known].argmax(1), k)[0] for p in ps]
        f_cl = [metrics.macro_f1(y[clean], p[clean].argmax(1), k)[0] for p in ps]
        table.append({"variant": name, "test_all_f1": np.mean(f_all), "std": np.std(f_all),
                      "test_clean_f1": np.mean(f_cl), "std_clean": np.std(f_cl)})
        recall[name] = np.mean([metrics.macro_f1(y[known], p[known].argmax(1), k)[1] for p in ps], 0)
    t = pd.DataFrame(table).set_index("variant")
    t["d_all_vs_v3"] = t.test_all_f1 - t.test_all_f1.iloc[0]
    t["d_clean_vs_v3"] = t.test_clean_f1 - t.test_clean_f1.iloc[0]
    t.round(4).to_csv(OUT / "posthoc_test.csv")
    r = pd.DataFrame(recall, index=[data.SHORT[c] for c in classes]).T.round(3)
    r.to_csv(OUT / "posthoc_test_recall.csv")
    print("POST-HOC, reference only\n", t.round(3).to_string(), "\n\nrecall (all 326):\n", r.round(2).to_string())


if __name__ == "__main__":
    main()
