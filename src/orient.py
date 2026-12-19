"""orient.py - put a phone photo of a game screen upright, automatically.

Step 1: EXIF. The phone stores how it was held in the EXIF "Orientation" tag; exif_transpose applies it.
Step 2: OCR vote. A phone held flat over a handheld (Steam Deck) often stores the wrong orientation, so
        the game screen is still sideways. Game screens usually contain text (HUD, subtitles, menus), and
        OCR reads real words only when the text is upright. So we try 0/90/180/270 degrees, count the
        confidently read words in each, and rotate only if one rotation clearly wins over "as is".
Step 3: manual override. phone_work/rotation_override.csv (file,rotate_deg) wins over the vote,
        for photos with no readable text where the vote cannot decide.

The rule uses no label information (only pixels and EXIF) and was fixed before any test evaluation.
The same function is used for dev, test and any new photo.
Check on all 460 photos vs. a by-eye list: v1 (sum of OCR box widths, 640 px) 13/26 found, 10 false;
v2 (word count, 1024 px) 21/26 found, 0 false; the 5 missed photos have no text on screen -> override.
"""
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from paths import ROTATION_OVERRIDE as OVERRIDE_CSV  # noqa: E402
SIDE = 1024        # OCR runs on a copy with long side 1024 px (small HUD text must stay readable)
MIN_CONF = 0.5     # a word counts only if OCR is at least 50% sure of it
MIN_WORDS = 2      # rotate only if the best rotation has at least 2 words ...
RATIO = 2.0        # ... and MORE than 2x the words of "no rotation" (2 vs 1 is not enough)
WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{3,}")  # a "word" = 3+ letters in a row (Latin or Cyrillic)
_reader = None     # EasyOCR model, loaded once on first use
_override = None   # {file: degrees}, read once


def get_reader(gpu=False):
    """Load EasyOCR once (the same languages as redact_uid.py)."""
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en", "ru"], gpu=gpu, verbose=False)
    return _reader


def overrides():
    """Read rotation_override.csv once: {file path relative to phone_originals: degrees counter-clockwise}."""
    global _override
    if _override is None:
        _override = {}
        if OVERRIDE_CSV.exists():
            for r in csv.DictReader(open(OVERRIDE_CSV, encoding="utf-8-sig")):
                _override[r["file"].replace("\\", "/")] = int(r["rotate_deg"])
    return _override


def word_count(img, reader):
    """Number of confidently read words (3+ letters) in the image."""
    return sum(len(WORD.findall(text)) for _box, text, conf in reader.readtext(np.array(img)) if conf >= MIN_CONF)


def auto_orient(img, key=None, gpu=False):
    """Return (upright PIL image, info dict). key = file path relative to phone_originals, for the override."""
    exif_rot = {3: 180, 6: 270, 8: 90}.get(img.getexif().get(0x0112, 1), 0)  # what EXIF asks for (ccw degrees)
    img = ImageOps.exif_transpose(img).convert("RGB")                       # step 1: apply EXIF
    info = {"exif_rot": exif_rot, "auto_rot": 0, "words": "", "decided_by": "exif" if exif_rot else "none"}
    if key is not None and key in overrides():                              # step 3 first: manual decision wins
        info.update(auto_rot=overrides()[key], decided_by="override")
        return img.rotate(info["auto_rot"], expand=True), info
    small = img.copy()
    small.thumbnail((SIDE, SIDE))                                           # smaller copy for OCR
    reader = get_reader(gpu)
    words = {a: word_count(small.rotate(a, expand=True), reader) for a in (0, 90, 180, 270)}  # step 2: vote
    best = max(words, key=lambda a: (words[a], a == 0))                     # most words; a tie keeps 0
    info["words"] = "/".join(str(words[a]) for a in (0, 90, 180, 270))     # e.g. "0/11/0/1"
    if best != 0 and words[best] >= MIN_WORDS and words[best] > RATIO * words[0]:
        info.update(auto_rot=best, decided_by="ocr")                        # clearly more words -> rotate
        img = img.rotate(best, expand=True)                                 # PIL rotate = counter-clockwise
    return img, info
