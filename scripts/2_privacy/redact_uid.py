"""
redact_uid.py - blur UID / nickname on phone photos of game screens.

What it does, for every photo in --in (recursively):
  1. opens JPG/PNG/HEIC, applies the EXIF rotation, drops ALL EXIF
     (iPhone EXIF contains GPS location of where the photo was taken);
  2. runs EasyOCR and finds text boxes that look like personal data:
       - anything containing "UID" (+ the digits to the right of it),
       - long digit strings (>= 8 digits, e.g. 700874966),
       - any string from --names file (your nickname, friends' names);
  3. adds boxes from --manual CSV (for things OCR missed);
  4. pixelates + blurs those boxes and saves a JPG to --out
     (same sub-folders, originals are never touched);
  5. writes previews with red frames and a log CSV to --review (default --out/_review),
     so you can scroll through and check every photo by eye.

Usage:
  python redact_uid.py --in raw_photos --out redacted --names private_names.txt
  python redact_uid.py --in raw_photos --out redacted --manual manual_boxes.csv

manual_boxes.csv columns: file,x0,y0,x1,y1
  file = path relative to --in (e.g. me/genshin_impact/5_menu_map/IMG_8439.JPG)
  coords in 0..1 (fraction of width/height) or in pixels of the upright photo.

Requirements: pip install easyocr pillow pillow-heif opencv-python
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from orient import auto_orient  # EXIF + automatic screen orientation (repo/src/orient.py)

try:  # HEIC support (iPhone)
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

# OCR often reads "UID" as U1D, UlD, UID:, UIO ...
UID_RE = re.compile(r"u[i1l|][dо0o]", re.IGNORECASE)
# A number counts as a possible UID if the OCR token, AS READ (spaces kept), has
# 8+ digits in a row and no '/' anywhere:
#   - HP like "12345/23456" or counters "77/200" are skipped ('/');
#   - "33 550 336 циклов" is skipped (digits are split by spaces);
#   - 8, not 9: on small photos OCR often drops a digit of the 9-digit UID
#     (a strict 9-10 rule leaked HSR IMG_8567), so 8 is kept on purpose.
# Letters next to the digits are allowed: OCR misreads "UID:" as "U1D1", "UlD" ...
UID_DIGITS_RE = re.compile(r"\d{8,}")


def load_upright(path, key=None, gpu=False):
    """Open image and make the game screen upright with pilot/orient.py (EXIF + OCR vote + override).

    Done BEFORE OCR and manual boxes, so all box coordinates refer to the upright photo.
    Returns (RGB numpy array, rotation info dict). EXIF is dropped later (the JPG is saved without it).
    """
    img, info = auto_orient(Image.open(path), key=key, gpu=gpu)
    return np.array(img.convert("RGB")), info


def find_boxes(reader, rgb, names, ocr_side):
    """Run OCR on a downscaled copy, return [(x0,y0,x1,y1,reason)] in full-res pixels."""
    h, w = rgb.shape[:2]
    scale = min(1.0, ocr_side / max(h, w))
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    results = reader.readtext(small)  # [(4 points, text, confidence)]

    texts = []
    for pts, text, conf in results:
        pts = np.array(pts) / scale
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        texts.append((x0, y0, x1, y1, text))

    boxes = []
    for x0, y0, x1, y1, text in texts:
        t = text.replace(" ", "")
        reason = None
        if UID_RE.search(t):
            reason = "uid"
            # the number may be a separate OCR box: take boxes on the same line, to the right
            bh = y1 - y0
            for a0, b0, a1, b1, _ in texts:
                same_line = abs((b0 + b1) / 2 - (y0 + y1) / 2) < bh
                if same_line and a0 >= x0 and a0 - x1 < 3 * bh:
                    x1 = max(x1, a1)
                    y0, y1 = min(y0, b0), max(y1, b1)
            # if the number was cut off or not read, cover ~8 chars to the right anyway
            x1 = max(x1, x0 + 7 * bh)
        elif "/" not in text and UID_DIGITS_RE.search(text):
            reason = "digits"
        elif any(n.lower() in text.lower() for n in names):
            reason = "name"
        if reason:
            boxes.append((x0, y0, x1, y1, reason))
    return boxes


def read_manual(csv_path):
    manual = {}
    if csv_path:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row["file"].replace("\\", "/")
                box = tuple(float(row[k]) for k in ("x0", "y0", "x1", "y1"))
                manual.setdefault(key, []).append(box)
    return manual


def to_px(box, w, h):
    """(x0,y0,x1,y1) in fractions 0..1 or pixels -> pixels."""
    x0, y0, x1, y1 = box
    if max(box) <= 1.0:
        return x0 * w, y0 * h, x1 * w, y1 * h
    return x0, y0, x1, y1


def redact(rgb, boxes, pad=0.35, block=12):
    """Pixelate then blur each box (padded), so digits cannot be read back."""
    out = rgb.copy()
    h, w = out.shape[:2]
    for x0, y0, x1, y1, _ in boxes:
        p = pad * (y1 - y0)
        x0, y0 = int(max(0, x0 - p)), int(max(0, y0 - p))
        x1, y1 = int(min(w, x1 + p)), int(min(h, y1 + p))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1]
        small = cv2.resize(roi, (max(1, (x1 - x0) // block), max(1, (y1 - y0) // block)),
                           interpolation=cv2.INTER_AREA)
        roi = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        k = max(3, ((y1 - y0) // 2) | 1)  # odd kernel size
        out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="folder with original photos")
    ap.add_argument("--out", required=True, help="new folder for redacted photos")
    ap.add_argument("--names", help="txt file, one nickname per line (keep it out of git!)")
    ap.add_argument("--manual", help="CSV with extra boxes: file,x0,y0,x1,y1")
    ap.add_argument("--skip", help="CSV file,x0,y0,x1,y1: auto boxes whose centre is inside are dropped")
    ap.add_argument("--langs", nargs="+", default=["en", "ru"])
    ap.add_argument("--ocr-side", type=int, default=2600, help="long side for OCR (px)")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--max-side", type=int, default=0,
                    help="downscale the saved JPG so its long side <= this (0 = keep full size)")
    ap.add_argument("--review", help="folder for red-frame previews + redaction_log.csv "
                                     "(default: <out>/_review; keep it OUTSIDE --out so it is never shipped)")
    ap.add_argument("--only", help="txt file with paths relative to --in: process only these photos")
    args = ap.parse_args()

    import easyocr  # imported here so --help works without it
    reader = easyocr.Reader(args.langs, gpu=args.gpu)

    names = []
    if args.names:
        names = [l.strip() for l in open(args.names, encoding="utf-8") if l.strip()]
    manual = read_manual(args.manual)
    skip = read_manual(args.skip)  # same CSV format: file,x0,y0,x1,y1

    inp, out = Path(args.inp), Path(args.out)
    review = Path(args.review) if args.review else out / "_review"
    review.mkdir(parents=True, exist_ok=True)
    log_rows, rot_rows = [], []

    files = sorted(p for p in inp.rglob("*") if p.suffix.lower() in IMG_EXT)
    if args.only:
        only = {l.strip().replace("\\", "/") for l in open(args.only, encoding="utf-8-sig") if l.strip()}
        files = [p for p in files if p.relative_to(inp).as_posix() in only]
    for i, path in enumerate(files, 1):
        rel = path.relative_to(inp).as_posix()
        rgb, rot = load_upright(path, key=rel, gpu=args.gpu)
        rot_rows.append({"file": rel, **rot})
        h, w = rgb.shape[:2]

        boxes = find_boxes(reader, rgb, names, args.ocr_side)
        # drop auto boxes whose centre lies inside a --skip rectangle (false positives)
        skips = [to_px(b, w, h) for b in skip.get(rel, [])]
        n_auto = len(boxes)
        boxes = [b for b in boxes
                 if not any(s0 <= (b[0] + b[2]) / 2 <= s1 and t0 <= (b[1] + b[3]) / 2 <= t1
                            for s0, t0, s1, t1 in skips)]
        n_skipped = n_auto - len(boxes)
        for x0, y0, x1, y1 in manual.get(rel, []):
            if max(x0, y0, x1, y1) <= 1.0:  # fractions -> pixels
                x0, x1, y0, y1 = x0 * w, x1 * w, y0 * h, y1 * h
            boxes.append((x0, y0, x1, y1, "manual"))

        clean = redact(rgb, boxes)
        dst = (out / rel).with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        saved = clean
        if args.max_side and max(h, w) > args.max_side:  # redact at full res, then shrink
            s = args.max_side / max(h, w)
            saved = cv2.resize(clean, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        Image.fromarray(saved).save(dst, quality=95)  # no exif= -> metadata dropped

        # preview for the eye check: red frame around each redacted area
        prev = clean.copy()
        for x0, y0, x1, y1, _ in boxes:
            cv2.rectangle(prev, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 0), max(3, w // 600))
        s = 1600 / max(h, w)
        prev = cv2.resize(prev, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        pdst = review / (rel.replace("/", "__").rsplit(".", 1)[0] + ".jpg")
        Image.fromarray(prev).save(pdst, quality=85)

        reasons = ",".join(sorted({b[4] for b in boxes}))
        log_rows.append({"file": rel, "out": dst.relative_to(out).as_posix(),
                         "n_boxes": len(boxes), "reasons": reasons, "n_skipped": n_skipped,
                         "boxes": ";".join(f"{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])},{b[4]}"
                                           for b in boxes)})
        print(f"[{i}/{len(files)}] {rel}: {len(boxes)} box(es) {reasons}")

    with open(review / "redaction_log.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "out", "n_boxes", "reasons", "n_skipped", "boxes"])
        wr.writeheader()
        wr.writerows(log_rows)
    with open(review / "rotation_log.csv", "w", newline="", encoding="utf-8") as f:  # every orientation decision
        wr = csv.DictWriter(f, fieldnames=list(rot_rows[0]))
        wr.writeheader()
        wr.writerows(rot_rows)
    none = [r["file"] for r in log_rows if r["n_boxes"] == 0]
    print(f"\nDone: {len(files)} photos. {len(none)} with no boxes - check them first:")
    for f in none:
        print("  ", f)


if __name__ == "__main__":
    main()
