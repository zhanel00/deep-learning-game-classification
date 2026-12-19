"""Build provenance.csv from the phone ORIGINALS (read-only). No GPS values are written.

Usage: python -I make_provenance.py --in C:\\dssc\\phone_originals --out C:\\dssc\\data\\phone_work\\provenance.csv
Columns: file (path relative to --in), sha256, exif_time (DateTimeOriginal "YYYY:MM:DD HH:MM:SS"),
camera_model, width, height (upright size, i.e. after EXIF orientation).
"""
import argparse, csv, hashlib
from pathlib import Path
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()
EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.inp)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    rows = []
    for p in files:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            ex = im.getexif()
            w, h = im.size
            if ex.get(0x0112) in (5, 6, 7, 8):  # rotated 90/270
                w, h = h, w
            t = ex.get_ifd(0x8769).get(36867) or ex.get(0x0132) or ""   # DateTimeOriginal, else DateTime
            model = ex.get(0x0110) or ""
        rows.append({"file": p.relative_to(root).as_posix(), "sha256": sha,
                     "exif_time": str(t).strip("\x00 "), "camera_model": str(model).strip("\x00 "),
                     "width": w, "height": h})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    miss = sum(not r["exif_time"] for r in rows)
    print(f"wrote {a.out}: {len(rows)} rows, {miss} without exif_time")
    from collections import Counter
    print("camera models:", Counter(r["camera_model"] for r in rows))

if __name__ == "__main__":
    main()
