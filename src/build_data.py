"""Add new web/game images to the training data without touching the existing split.

How new images get in (shown step by step in section 1 of the notebook):
  1. register_folder(folder, cls, source, group): copies every image of `folder` to data/raw/<class>/<sha>.<ext>
     and appends one row per image to data/extra_manifest.csv (the originals stay where they are).
  2. build_split(): reads every data/*_manifest.csv, keeps the frozen split pilot_split_v2.csv as it is and adds
     only the new rows, then resizes them into the 448 px cache and writes pilot_split_v3(_cache).csv.

Rules for the new rows:
  - a row of an existing train group goes to train; a row of an existing val group, or of a video chunk next to a
    val chunk, goes to "gap" (unused), so frames of one video never land in train AND val and val stays fixed;
  - a new group goes to train;
  - exact duplicates (same sha256) of any image already in the split are dropped;
  - near-duplicates (pHash Hamming distance <= PHASH_MAX_DIST) of a web val/gap image or of a phone DEV photo are
    dropped, so the val and dev numbers stay honest. Phone TEST photos are never read.
The val set does not change, so old and new runs stay comparable on the same val and dev images.
New images must come from the web or the games themselves, never from the phone photos.
"""
import csv
import hashlib
import shutil
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from scipy.fftpack import dct

from data import dev_rows, load_dev
from paths import TD

MANIFEST_DIR = TD / "data"
EXTRA_MANIFEST = MANIFEST_DIR / "extra_manifest.csv"
EXTRA_COLUMNS = ["class", "url", "source", "source_id", "group", "path", "sha256", "width", "height"]
FROZEN_SPLIT = TD / "pilot_split_v2.csv"          # the split every reported number uses; never rewritten
NEW_SPLIT = TD / "pilot_split_v3.csv"             # frozen rows + the new rows
CACHE_DIR = "cache_448"
CACHE_SHORT_SIDE = 448                            # images are stored with this short side (the model sees 224)
CACHE_JPEG_QUALITY = 95
CHUNK_SEC = 900                                   # a long video is split into 15-minute groups
PHASH_MAX_DIST = 8                                # of 64 bits: <= 8 differing bits = the same picture
PHASH_INDEX = TD / "phash_index.npz"              # cached hashes of the val/gap images and the dev photos
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ------------------------------------------------------------------------------------------- hashing
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def phash(img):
    """Perceptual hash (64 bits): grey 32x32 -> 2-D DCT -> the 8x8 lowest frequencies -> 1 where above their median.
    Resizing, JPEG and small colour changes keep almost all bits; a different picture changes about half of them.
    Same definition as imagehash.phash."""
    pixels = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    low = dct(dct(pixels, axis=0), axis=1)[:8, :8]
    bits = (low > np.median(low)).flatten()
    return np.packbits(bits).view(">u8")[0]        # one uint64


def hamming(a, b):
    """Number of differing bits between hash a and every hash in b."""
    x = np.bitwise_xor(np.asarray(b, dtype=np.uint64), np.uint64(a))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def _phash_file(path):
    return phash(Image.open(path))


# ----------------------------------------------------------------------------------------- manifests
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def group_of(row):
    """Same rule as scripts/1_data/make_pilot_split.py: the manifest group (a video) or the image itself;
    a frame of a long video (url ends with #t=<seconds>) also gets its 15-minute chunk number."""
    group = row.get("group") or row["path"]
    url = row.get("url", "")
    if "#t=" in url and not row.get("t_sec"):
        group = f"{group}:{int(float(url.rsplit('#t=', 1)[1]) // CHUNK_SEC)}"
    return group


def manifest_rows():
    """Every row of every data/*_manifest.csv as {path, class, source, group}."""
    rows = []
    for manifest in sorted(MANIFEST_DIR.glob("*_manifest.csv")):
        for r in read_csv(manifest):
            rows.append({"path": r["path"], "class": r["class"], "source": r["source"], "group": group_of(r),
                         "sha256": r.get("sha256", "")})
    return rows


def register_folder(folder, cls, source, group=None, url_prefix=""):
    """Copy the images of `folder` into data/raw/<cls>/ and add them to data/extra_manifest.csv.

    cls    - one of the 11 class folder names, e.g. "baldurs_gate_3"
    source - where they come from, e.g. "bg3_wiki_maps" (shown in the val-by-source tables)
    group  - images that are near each other (one video, one gallery of very similar maps) share a group, so that
             they are never split between train and val. Default: every image is its own group.
    Returns the number of images added (already registered files are skipped)."""
    folder = Path(folder)
    known = {r["sha256"] for r in read_csv(EXTRA_MANIFEST)} if EXTRA_MANIFEST.exists() else set()
    new_rows = []
    for src in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        digest = sha256(src)
        if digest in known:
            continue
        rel = PurePosixPath("data/raw") / cls / f"{digest[:16]}{src.suffix.lower()}"
        dst = TD / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        w, h = Image.open(dst).size
        new_rows.append({"class": cls, "url": url_prefix + src.name, "source": source, "source_id": folder.name,
                         "group": group or "", "path": str(rel), "sha256": digest, "width": w, "height": h})
        known.add(digest)
    if new_rows:
        write_header = not EXTRA_MANIFEST.exists()
        with open(EXTRA_MANIFEST, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EXTRA_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerows(new_rows)
    return len(new_rows)


# ---------------------------------------------------------------------------------------------- cache
def cache_path(rel):
    """data/raw/x/abc.webp -> cache_448/data/raw/x/abc.jpg"""
    return str(PurePosixPath(CACHE_DIR) / PurePosixPath(rel).with_suffix(".jpg"))


def _cache_one(rel):
    """Resize one image to the cache (small images are not enlarged). Skips files that are already there."""
    dst = TD / cache_path(rel)
    if dst.exists():
        return
    img = Image.open(TD / rel).convert("RGB")
    w, h = img.size
    scale = CACHE_SHORT_SIDE / min(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=CACHE_JPEG_QUALITY)


# ---------------------------------------------------------------------------------------------- split
def protected_hashes(frozen, workers=8):
    """pHashes of the images new data must not duplicate: web val + gap images (from the cache) and phone DEV photos.
    Computed once and kept in phash_index.npz."""
    keys = [r["path"] for r in frozen if r["split"] in ("val", "gap")]
    dev = dev_rows()
    if PHASH_INDEX.exists():
        z = np.load(PHASH_INDEX)
        if list(z["keys"]) == keys + ["dev:" + r["file"] for r in dev]:
            return z["hashes"]
    with Pool(workers) as pool:
        web = pool.map(_phash_file, [TD / cache_path(k) for k in keys], chunksize=32)
    phone = [phash(load_dev(r)) for r in dev]                    # DEV rows only
    hashes = np.array(web + phone, dtype=np.uint64)
    np.savez(PHASH_INDEX, keys=np.array(keys + ["dev:" + r["file"] for r in dev]), hashes=hashes)
    return hashes


def build_split(workers=8, verbose=True):
    """Frozen split + new manifest rows -> pilot_split_v3.csv and pilot_split_v3_cache.csv.
    Returns the cache split to train on: v3 when there are new rows, otherwise the unchanged v2."""
    frozen = read_csv(FROZEN_SPLIT)
    in_split = {r["path"] for r in frozen}
    split_of_group = {r["group"]: r["split"] for r in frozen}
    val_chunks = {r["group"] for r in frozen if r["split"] == "val"}
    all_rows = manifest_rows()
    known_sha = {r["sha256"] for r in all_rows if r["path"] in in_split and r["sha256"]}
    new = [r for r in all_rows if r["path"] not in in_split]
    if not new:
        if verbose:
            print(f"no new images: training uses the frozen split ({len(frozen)} images)")
        return TD / "pilot_split_v2_cache.csv"

    dropped = defaultdict(int)
    candidates = []
    for r in new:
        digest = r["sha256"] or sha256(TD / r["path"])
        if digest in known_sha:
            dropped["exact duplicate"] += 1
            continue
        known_sha.add(digest)
        candidates.append(r)
    protected = protected_hashes(frozen, workers)
    with Pool(workers) as pool:
        new_hashes = pool.map(_phash_file, [TD / r["path"] for r in candidates], chunksize=8)

    added = []
    for r, h in zip(candidates, new_hashes):
        if hamming(h, protected).min() <= PHASH_MAX_DIST:
            dropped["near-duplicate of val/gap/dev"] += 1
            continue
        base, _, k = r["group"].rpartition(":")
        neighbours = {f"{base}:{int(k) - 1}", f"{base}:{int(k) + 1}"} if base and k.isdigit() else set()
        if r["group"] in split_of_group:
            # an existing train group stays train; a new image of a val group is set aside (gap), so the val set,
            # and with it every val number, stays exactly the same
            split = "train" if split_of_group[r["group"]] == "train" else "gap"
        elif neighbours & val_chunks:
            split = "gap"                                 # next to a val chunk of the same video
        else:
            split = "train"                               # a new group: train only, val stays as it was
        added.append({"path": r["path"], "class": r["class"], "source": r["source"], "group": r["group"],
                      "split": split})

    with Pool(workers) as pool:
        pool.map(_cache_one, [r["path"] for r in added], chunksize=8)
    rows = frozen + added
    columns = ["path", "class", "source", "group", "split"]
    for path, rewrite in [(NEW_SPLIT, False), (NEW_SPLIT.with_name(NEW_SPLIT.stem + "_cache.csv"), True)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for r in rows:
                writer.writerow({**r, "path": cache_path(r["path"]) if rewrite else r["path"]})
    if verbose:
        per_class = defaultdict(lambda: defaultdict(int))
        for r in added:
            per_class[r["class"]][r["split"]] += 1
        skipped = ", ".join(f"{n} {why}" for why, n in dropped.items()) or "none dropped"
        print(f"frozen split: {len(frozen)} images; new images: {len(added)} added ({skipped})")
        for cls, counts in sorted(per_class.items()):
            print(f"  {cls:22s} " + "  ".join(f"{s}={n}" for s, n in sorted(counts.items())))
    return NEW_SPLIT.with_name(NEW_SPLIT.stem + "_cache.csv")
