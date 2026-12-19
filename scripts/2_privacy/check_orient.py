"""Run auto_orient on every photo in phone_originals; write phone_work/rotation_log.csv.
Compares with the by-eye check stored in rotation_log.csv (column checked_by_eye). Nothing is saved but the log."""
import csv
import sys
import time
from pathlib import Path

from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
from orient import auto_orient  # noqa: E402

from paths import ORIGINALS as ROOT, PHONE_WORK as W, ROTATION_LOG  # noqa: E402
files = sorted(p for p in ROOT.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".heif"})
manual = {}
if ROTATION_LOG.exists():  # the by-eye check of all photos is kept in the column checked_by_eye
    manual = {r["file"]: int(r["checked_by_eye"]) for r in csv.DictReader(open(ROTATION_LOG, encoding="utf-8-sig"))}
rows, t0 = [], time.time()
for i, p in enumerate(files, 1):
    rel = p.relative_to(ROOT).as_posix()
    _, info = auto_orient(Image.open(p), key=rel, gpu=True)
    rows.append({"file": rel, **info, "checked_by_eye": manual.get(rel, 0)})
    if i % 20 == 0:
        print(f"{i}/{len(files)} {time.time() - t0:.0f}s", flush=True)
with open(ROTATION_LOG, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bad = [r for r in rows if int(r["auto_rot"]) != int(r["checked_by_eye"])]
print("by decision:", {d: sum(r["decided_by"] == d for r in rows) for d in ("exif", "ocr", "override", "none")})
print("disagree with hand check:", len(bad))
for r in bad:
    print(" ", r["file"], "auto", r["auto_rot"], "by eye", r["checked_by_eye"], "words 0/90/180/270:", r["words"])
