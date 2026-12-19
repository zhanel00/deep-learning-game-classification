"""Step 3 (planned final split). Deduplicate by perceptual hash and split train/val so that near-duplicates never
land in different sets.

Run (after the test set is frozen with the tag test-set-v1; default manifests = all six, see MANIFESTS):
    python scripts/dedup_and_split.py --test-dir test_set/images --out data/split.csv

Logic:
  1. pHash (64 bits) of every train image and every test image.
  2. Exact duplicates (same SHA-256) -> keep the first.
  3. A train image within THRESH_TEST of any test image -> dropped (protection against a leak).
  4. Near-duplicates inside train (Hamming distance <= THRESH) are joined into clusters (union-find).
     Rows with the same non-empty `group` column (all frames of one video) are joined too.
     A cluster cannot be split: it goes to train or to val as a whole.
  5. Split, rules in configs/split.json (per_class[class]):
       val_sources    -- sources that go to val as a whole (presskit, steam_store, fandom ...);
       val_source_ids -- given source_ids go to val (e.g. a whole trailer steam_trailer:...);
       val_groups     -- given groups go to val (15-minute YouTube chunks youtube:VID:CHUNK);
       gap_groups     -- chunks next to val chunks: neither train nor val (split=gap),
                         so neighbouring minutes of one playthrough never end up on different sides.
     A cluster with at least one val row goes to val as a whole; otherwise, if it has a gap row, to gap;
     otherwise to train. The old format (per_class[class] = list of sources, default_val_sources) is understood too.
     A class without any rule falls back to a random split by clusters with share --val-frac.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from build_data import phash  # same pHash as imagehash.phash, without the extra package
import numpy as np
from PIL import Image

THRESH = 8        # GUESS: near-duplicate threshold for the 64-bit pHash. Check with data/near_pairs.csv
THRESH_TEST = 10  # GUESS: looser for test -- better to drop too much from train than to leak
PAIRS_MAX = 14    # pairs up to this distance are saved to check the threshold by hand
MANIFESTS = ["data/steam_manifest.csv", "data/fandom_manifest.csv", "data/frames_manifest.csv",
             "data/presskit_manifest.csv", "data/presskit_frames_manifest.csv",
             "data/youtube_frames_manifest.csv"]


def phash_u64(path: str) -> np.uint64:
    """pHash (build_data.phash): grey 32x32, DCT, the 8x8 lowest frequencies, bit = 1 above their median.
    Robust to resizing, JPEG and small colour changes."""
    return phash(Image.open(path).convert("RGB"))


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix of Hamming distances between two uint64 arrays: XOR, then count the 1 bits."""
    return np.bitwise_count(a[:, None] ^ b[None, :])      # numpy >= 2.0


class UnionFind:
    """Joins items into connected components: if A~B and B~C, then A, B and C are in one cluster."""
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]   # path compression
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", default=MANIFESTS,
                    help="one or more manifests (Steam, Fandom, video frames, press kits)")
    ap.add_argument("--test-dir", default=None, help="folder with the test photos (recursive)")
    ap.add_argument("--out", default="data/split.csv")
    ap.add_argument("--report", default="data/dedup_report.csv")
    ap.add_argument("--pairs", default="data/near_pairs.csv")
    ap.add_argument("--split-config", default="configs/split.json")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [r for m in args.manifest for r in csv.DictReader(open(m))]
    removed = []  # (row, reason, matched_with, distance)

    # --- 2. exact duplicates by SHA-256 ---
    by_sha, kept = {}, []
    for r in rows:
        if r["sha256"] in by_sha:
            first = by_sha[r["sha256"]]
            reason = "exact_dup" if first["class"] == r["class"] else "exact_dup_CLASS_CONFLICT"
            removed.append((r, reason, first["path"], 0))
        else:
            by_sha[r["sha256"]] = r
            kept.append(r)
    rows = kept

    hashes = np.array([phash_u64(r["path"]) for r in rows], dtype=np.uint64)
    for r, h in zip(rows, hashes):
        r["phash"] = f"{int(h):016x}"

    # --- 3. against the test set ---
    if args.test_dir:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        test_paths = [p for p in Path(args.test_dir).rglob("*") if p.suffix.lower() in exts]
        test_h = np.array([phash_u64(str(p)) for p in test_paths], dtype=np.uint64)
        d = hamming(hashes, test_h)                      # (n_train, n_test)
        nearest = d.argmin(axis=1)
        leak = d.min(axis=1) <= THRESH_TEST
        for i in np.where(leak)[0]:
            removed.append((rows[i], "near_test", str(test_paths[nearest[i]]), int(d[i, nearest[i]])))
        keep_idx = np.where(~leak)[0]
        rows = [rows[i] for i in keep_idx]
        hashes = hashes[keep_idx]
        print(f"test: {len(test_paths)} images, removed {leak.sum()} train images as near-test")
    else:
        print("WARNING: no --test-dir, the check against the test set is skipped")

    # --- 4. clusters of near-duplicates ---
    d = hamming(hashes, hashes)
    uf = UnionFind(len(rows))
    pairs = []
    ii, jj = np.where(np.triu(d <= PAIRS_MAX, k=1))      # upper triangle only: every pair once
    for i, j in zip(ii, jj):
        pairs.append({"a": rows[i]["path"], "b": rows[j]["path"], "dist": int(d[i, j]),
                      "same_class": rows[i]["class"] == rows[j]["class"]})
        if d[i, j] <= THRESH:
            uf.union(i, j)
    first_in_group = {}
    for i, r in enumerate(rows):                         # all frames of one video -> one cluster
        g = r.get("group", "")
        if g:
            if g in first_in_group:
                uf.union(i, first_in_group[g])
            else:
                first_in_group[g] = i
    for i, r in enumerate(rows):
        r["cluster"] = uf.find(i)

    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[r["cluster"]].append(i)
    conflicts = [c for c, idx in clusters.items() if len({rows[i]["class"] for i in idx}) > 1]
    if conflicts:
        print(f"WARNING: {len(conflicts)} clusters contain different classes -- check by hand (near_pairs.csv, same_class=False)")

    # --- 5. split ---
    split_cfg = json.loads(Path(args.split_config).read_text()) if Path(args.split_config).exists() else {}
    def rules_for(cls):
        """Rules of a class -> dict of four sets. A list instead of a dict = the old format (sources only)."""
        rule = split_cfg.get("per_class", {}).get(cls, split_cfg.get("default_val_sources", []))
        if isinstance(rule, list):
            rule = {"val_sources": rule}
        return {k: set(rule.get(k, [])) for k in ("val_sources", "val_source_ids", "val_groups", "gap_groups")}

    def is_val(r, ru):
        return (r["source"] in ru["val_sources"] or r["source_id"] in ru["val_source_ids"]
                or r.get("group", "") in ru["val_groups"])

    rng = random.Random(args.seed)
    split_of = {}
    by_class = defaultdict(list)                         # clusters of classes without rules
    for c, idx in sorted(clusters.items()):
        major = Counter(rows[i]["class"] for i in idx).most_common(1)[0][0]
        ru = rules_for(major)
        if not any(ru.values()):
            by_class[major].append(c)
        elif any(is_val(rows[i], ru) for i in idx):     # val wins over gap: a cluster that touches val goes to val
            split_of[c] = "val"
        elif any(rows[i].get("group", "") in ru["gap_groups"] for i in idx):
            split_of[c] = "gap"
        else:
            split_of[c] = "train"
    for cls, cl_ids in by_class.items():                 # fallback: by clusters within the class
        rng.shuffle(cl_ids)
        total = sum(len(clusters[c]) for c in cl_ids)
        n_val = 0
        for c in cl_ids:
            if n_val < args.val_frac * total:
                split_of[c] = "val"
                n_val += len(clusters[c])
            else:
                split_of[c] = "train"
    for r in rows:
        r["split"] = split_of[r["cluster"]]

    # --- write ---
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "class", "split", "cluster", "group", "phash", "source", "source_id", "url", "sha256"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(args.report, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "reason", "matched_with", "distance"])
        for r, reason, m, dist in removed:
            w.writerow([r["path"], r["class"], reason, m, dist])
    with open(args.pairs, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "dist", "same_class"])
        w.writeheader()
        w.writerows(sorted(pairs, key=lambda p: p["dist"]))

    cnt = Counter((r["class"], r["split"]) for r in rows)
    print(f"\n{'class':22s} train  val  gap")
    for cls in sorted({r['class'] for r in rows}):
        print(f"{cls:22s} {cnt[(cls, 'train')]:5d} {cnt[(cls, 'val')]:4d} {cnt[(cls, 'gap')]:4d}")
    print(f"removed: {Counter(x[1] for x in removed)}")
    empty = [c for c in {r["class"] for r in rows} if cnt[(c, "val")] == 0]
    if empty:
        print(f"WARNING: val has no image of the classes {sorted(empty)} -- another source is needed")


if __name__ == "__main__":
    main()
