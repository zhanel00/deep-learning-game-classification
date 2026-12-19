"""Pick a small phone-dev subset (for tuning decisions) and keep the rest as phone test.

Walks <root>/<photographer>/<class>/<scene>/<file> (jpg/jpeg/png/heic).
Within each scene, photos are grouped by capture time (from provenance.csv):
sorted by time, a gap > 120 s starts a new group (one "shooting burst" of the same
screen stays together, so near-identical shots never land in both dev and test).
If a file has no time, it falls into groups of 4 consecutive files sorted by name.

Per class (photographers pooled; OOD folders like ood_other_games are their own class),
groups are shuffled with random.Random(2026) and the first --n-dev groups (default 2)
with size <= 12 go to "dev"; all other groups go to "test".
(v1 rule = --n-dev 1, kept in phone_split_v1_64dev.csv; same shuffle, so v2 dev is a superset of v1 dev.)
(v0 rule, kept in phone_split_v0_107dev.csv: fill dev while dev < 6 and dev+len <= 12.)

Provenance rows are matched by relative path without extension (redacted files are .jpg,
originals may be .HEIC), case-insensitive.

Usage:
  python select_phone_dev.py --root C:\\dssc\\data\\phone_redacted --provenance C:\\dssc\\data\\phone_work\\provenance.csv --out C:\\dssc\\data\\phone_work\\phone_split.csv
"""
import argparse
import csv
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

EXT = {".jpg", ".jpeg", ".png", ".heic"}
GAP_SEC = 120
DEV_MAX = 12
SEED = 2026


def stem_key(rel):
    return str(PurePosixPath(rel).with_suffix("")).lower()


def load_times(path):
    times = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r.get("exif_time", "").strip()
            if t:
                times[stem_key(r["file"])] = datetime.strptime(t[:19], "%Y:%m:%d %H:%M:%S")
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--out", default="phone_split.csv")
    ap.add_argument("--n-dev", type=int, default=2, help="groups per class that go to dev")
    args = ap.parse_args()
    root = Path(args.root)
    times = load_times(args.provenance)

    # 1. collect files per (class, photographer, scene)
    scenes = defaultdict(list)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        parts = p.relative_to(root).parts
        if len(parts) != 4 or parts[0].startswith("_"):   # skip _review/ and stray files
            continue
        photographer, cls, scene, _ = parts
        scenes[(cls, photographer, scene)].append(p.relative_to(root).as_posix())

    # 2. group within each scene by capture time
    groups_by_class = defaultdict(list)
    n_untimed = 0
    for (cls, _, _), files in sorted(scenes.items()):
        timed = sorted((times[stem_key(f)], f) for f in files if stem_key(f) in times)
        untimed = sorted(f for f in files if stem_key(f) not in times)
        n_untimed += len(untimed)
        cur, last = [], None
        for t, f in timed:
            if last is not None and (t - last).total_seconds() > GAP_SEC:
                groups_by_class[cls].append(cur)
                cur = []
            cur.append(f)
            last = t
        if cur:
            groups_by_class[cls].append(cur)
        for i in range(0, len(untimed), 4):
            groups_by_class[cls].append(untimed[i:i + 4])

    # 3. per class: shuffle groups, fill dev
    rng = random.Random(SEED)
    rows, table = [], {}
    for cls in sorted(groups_by_class):
        groups = groups_by_class[cls]
        rng.shuffle(groups)
        dev = 0
        n_test = 0
        taken = 0
        for g in groups:
            if taken < args.n_dev and len(g) <= DEV_MAX:   # first n_dev small groups -> dev
                split = "dev"; dev += len(g); taken += 1
            else:
                split = "test"; n_test += len(g)
            rows += [{"file": f, "class": cls, "split": split} for f in g]
        table[cls] = (dev, n_test, len(groups))

    rows.sort(key=lambda r: r["file"])
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "class", "split"])
        w.writeheader()
        w.writerows(rows)

    print(f"{'class':22s} {'dev':>4s} {'test':>5s} {'groups':>6s}")
    for cls, (d, t, g) in table.items():
        print(f"{cls:22s} {d:4d} {t:5d} {g:6d}")
    td = sum(v[0] for v in table.values()); tt = sum(v[1] for v in table.values())
    print(f"{'TOTAL':22s} {td:4d} {tt:5d}   (all {td + tt}; files without time: {n_untimed})")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
