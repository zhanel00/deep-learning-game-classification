"""Cache of downscaled images for fast training.

Why: the originals are often 4K PNG/WEBP, and the DataLoader spends more time decoding them than the GPU spends on
training. The model sees 224 px anyway, so every image is resized once to a short side of 448 px (room for the crop,
the perspective and fine moire). The originals are not touched; the cache can be deleted and rebuilt.
(New images added later are cached by build_data.build_split with the same settings.)

Run (from the train_data folder):
    python ../../repo/scripts/1_data/make_cache.py --split pilot_split_v2.csv --out-dir cache_448 \
        --out-split pilot_split_v2_cache.csv --workers 12
"""
import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

from build_data import CACHE_JPEG_QUALITY, CACHE_SHORT_SIDE


def cache_path(out_dir, rel):
    """data/raw/x/abc.webp -> cache_448/data/raw/x/abc.jpg (same structure, always .jpg)."""
    from pathlib import PurePosixPath
    return str(PurePosixPath(out_dir) / PurePosixPath(rel).with_suffix(".jpg"))


def work(job):
    """One image: open, RGB, downscale (small images are not enlarged), save as JPEG 95."""
    src, dst = job
    if Path(dst).exists():
        return dst, "exists"              # a second run does not redo finished files
    img = Image.open(src).convert("RGB")  # webp/png with alpha -> RGB
    w, h = img.size
    scale = CACHE_SHORT_SIDE / min(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=CACHE_JPEG_QUALITY)
    return dst, "new"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot_split_v2.csv")
    ap.add_argument("--out-dir", default="cache_448")
    ap.add_argument("--out-split", default="pilot_split_v2_cache.csv")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    with open(args.split, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # two different files must not end up as the same .jpg
    dsts = [cache_path(args.out_dir, r["path"]) for r in rows]
    assert len(set(dsts)) == len(set(r["path"] for r in rows)), "name collision in the cache"

    t0 = time.time()
    jobs = sorted(set(zip((r["path"] for r in rows), dsts)))
    with Pool(args.workers) as pool:
        res = pool.map(work, jobs, chunksize=16)
    n_new = sum(s == "new" for _, s in res)

    # the cache split: the same rows, only the path points into the cache
    with open(args.out_split, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r, d in zip(rows, dsts):
            w.writerow({**r, "path": d})

    size = sum(Path(d).stat().st_size for d in set(dsts))
    print(f"{len(jobs)} images ({n_new} new) in {time.time() - t0:.0f} s, cache {size / 2**30:.2f} GB -> {args.out_split}")


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
