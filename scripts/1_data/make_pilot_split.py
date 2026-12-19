"""Web train / val / gap split by groups -> pilot_split_v2.csv (the split of every reported number; now frozen).

Only web images take part; phone photos never do. New images are added to this split by build_data.build_split,
which keeps every existing row where it is. The planned final split (pHash clusters) is dedup_and_split.py.

Run (from the train_data folder):
    python ../../repo/scripts/1_data/make_pilot_split.py --root . --out pilot_split.csv
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from build_data import group_of

MANIFESTS = [
    "steam_manifest.csv",
    "fandom_manifest.csv",
    "frames_manifest.csv",
    "presskit_manifest.csv",
    "presskit_frames_manifest.csv",
    "youtube_frames_manifest.csv",   # frames of long YouTube playthroughs (pilot v2)
]
MAX_GROUP_SHARE = 0.35   # a group bigger than this share of its class never goes to val (one huge video)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="the train_data folder (with data/ inside)")
    ap.add_argument("--out", default="pilot_split.csv")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = Path(args.root)

    # 1. All manifest rows: path, class, group.
    #    group = the video for trailer frames; a single image is its own group; a frame of a long video also gets
    #    the number of its 15-minute chunk, so a 30-hour video is not one group (build_data.group_of).
    rows = []
    for name in MANIFESTS:
        if not (root / "data" / name).exists():
            print("no manifest, skipping:", name)
            continue
        with open(root / "data" / name, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"path": r["path"], "class": r["class"], "source": r["source"], "group": group_of(r)})

    # 2. Per class, GROUPS (not images) go to train or val, so neighbouring frames of one video never land on both
    #    sides. Groups differ in size (a video = hundreds of frames, a screenshot = 1), so groups are added to val
    #    until it holds ~val_frac of the IMAGES of the class.
    size = defaultdict(int)                     # (class, group) -> number of images
    for r in rows:
        size[(r["class"], r["group"])] += 1
    groups_by_class = defaultdict(list)
    for cls, g in sorted(size):
        groups_by_class[cls].append(g)

    rng = random.Random(args.seed)
    val_groups = set()
    for cls, groups in sorted(groups_by_class.items()):
        rng.shuffle(groups)
        total = sum(size[(cls, g)] for g in groups)
        in_val = 0
        for g in groups:
            if in_val >= args.val_frac * total:
                break
            if in_val + size[(cls, g)] > MAX_GROUP_SHARE * total:
                continue
            val_groups.add(g)
            in_val += size[(cls, g)]

    # 2b. Gap: the video chunks next to a val chunk (k-1 and k+1) go neither to train nor to val. Frames at the
    #     border of two chunks are almost identical; without the gap they would leak from train into val.
    gap_groups = set()
    for g in val_groups:
        base, _, k = g.rpartition(":")
        if base and k.isdigit():
            for neighbour in (f"{base}:{int(k) - 1}", f"{base}:{int(k) + 1}"):
                if neighbour not in val_groups:
                    gap_groups.add(neighbour)

    # 3. Write the CSV and print the counts per class.
    counts = defaultdict(lambda: {"train": 0, "val": 0, "gap": 0})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "group", "split"])
        w.writeheader()
        for r in rows:
            if r["group"] in val_groups:
                r["split"] = "val"
            elif r["group"] in gap_groups:
                r["split"] = "gap"
            else:
                r["split"] = "train"
            counts[r["class"]][r["split"]] += 1
            w.writerow(r)

    for cls in sorted(counts):
        c = counts[cls]
        print(f"{cls:22s} train={c['train']:5d} val={c['val']:4d} gap={c['gap']:4d}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
