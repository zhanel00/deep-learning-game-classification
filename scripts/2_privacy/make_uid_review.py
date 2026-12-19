"""Write phone_work/uid_review.csv: my manual review (2026-12-17) of all Genshin / HSR / Silver Palace photos.
Coordinates are in original upright pixels. 'checked' = how I looked: zoom = zoomed crop of the
original and of the redacted output; preview = full _review preview only."""
import csv
from pathlib import Path

from paths import ORIGINALS as ORIG, REVIEW, PHONE_WORK  # noqa: E402
LOG = REVIEW / "redaction" / "redaction_log.csv"

# img number -> (found, location, action, checked)
R = {
    # Genshin exploration
    "8391": ("uid", "bottom-right", "auto ok", "zoom"),
    "8392": ("uid", "bottom-right", "auto ok", "zoom"),
    "8393": ("none", "UID outside frame", "-", "zoom"),
    "8394": ("uid", "bottom-right", "auto ok", "zoom"),
    "8395": ("uid", "bottom-right", "auto ok", "zoom"),
    "8418": ("uid", "bottom-right", "auto ok", "zoom"),
    "8419": ("none", "UID outside frame", "-", "zoom"),
    "8420": ("none", "close-up, no UID", "-", "zoom"),
    "8421": ("uid", "bottom-right", "auto ok", "zoom"),
    "8424": ("uid", "bottom-right", "auto ok", "zoom"),
    # Genshin combat
    "8399": ("uid", "bottom-right", "auto ok", "zoom"),
    "8400": ("uid", "bottom-right", "auto ok", "zoom"),
    "8401": ("none", "UID outside frame", "-", "zoom"),
    "8402": ("uid", "bottom-right", "auto ok", "zoom"),
    "8403": ("uid", "bottom-right", "auto ok", "zoom"),
    "8404": ("uid", "bottom-right", "auto ok", "zoom"),
    "8425": ("uid", "bottom-right", "auto ok", "zoom"),
    "8426": ("uid", "bottom-right", "auto ok", "zoom"),
    "8427": ("uid", "'UID' label at right edge x5570-5712 y4030-4135, digits cut off", "manual box added", "zoom"),
    "8428": ("uid", "bottom-right", "auto ok", "zoom"),
    "8429": ("uid", "bottom-right", "auto ok", "zoom"),
    # Genshin dialogue
    "8431": ("uid", "bottom-right", "auto ok", "zoom"),
    "8432": ("uid", "bottom-right", "auto ok", "zoom"),
    "8433": ("uid", "bottom-right", "auto ok", "zoom"),
    "8434": ("uid", "bottom-right", "auto ok", "zoom"),
    "8435": ("uid", "bottom-right x4700-5010 y2990-3160", "manual box (round 4)", "zoom"),
    # Genshin cutscene
    "8446": ("uid", "bottom-right", "auto ok", "zoom"),
    "8448": ("uid", "partial at bottom edge x3720-4032 y2985-3024", "manual box added", "zoom"),
    "8449": ("uid", "bottom-right", "auto ok", "zoom"),
    "8452": ("uid", "bottom-right", "auto ok", "zoom"),
    "8454": ("uid", "bottom-right", "auto ok", "zoom"),
    # Genshin menu / map
    "8405": ("uid", "map, bottom-right", "auto ok", "zoom"),
    "8406": ("uid", "map, right, rotated x4870-5460 y2360-2610", "manual box + digits auto; oversized auto box skipped (first tightening left UID tail visible, fixed)", "zoom"),
    "8407": ("none", "UID below visible screen", "-", "zoom"),
    "8408": ("uid", "map x4420-4830 y3315-3395", "manual box (round 4)", "zoom"),
    "8409": ("uid", "map, bottom-right", "auto ok", "zoom"),
    "8437": ("uid", "character screen, bottom-right", "auto ok", "zoom"),
    "8438": ("uid", "character screen, rotated x4940-5430 y2800-3010", "box tightened", "zoom"),
    "8439": ("uid", "character screen, bottom-right", "auto ok", "zoom"),
    "8440": ("uid", "character screen, bottom-right", "auto ok", "zoom"),
    "8441": ("uid", "character screen, oblique x4390-4610 y2810-2950 (OCR missed)", "manual box added", "zoom"),
    # HSR exploration
    "8554": ("uid", "bottom-left", "auto ok", "zoom"),
    "8555": ("uid", "digits at bottom edge x1370-1560 y2920-3024 (OCR missed)", "manual box added", "zoom"),
    "8556": ("none", "UID outside frame", "-", "preview"),
    "8557": ("uid", "bottom-left", "auto ok", "zoom"),
    "8558": ("uid", "bottom-left", "auto ok", "zoom"),
    # HSR combat
    "8559": ("uid", "bottom-left", "auto ok", "zoom"),
    "8560": ("uid; name?", "UID rotated at bottom edge; background monitor shows a blurred account label x440-620 y920-1010", "auto ok; manual box added (precaution)", "zoom"),
    "8561": ("uid", "bottom-left", "auto ok", "zoom"),
    "8562": ("uid", "bottom-left", "auto ok", "zoom"),
    "8563": ("uid", "bottom-left", "auto ok", "zoom"),
    # HSR dialogue
    "8540": ("uid", "bottom-left", "auto ok", "preview"),
    "8541": ("uid; name?", "UID rotated bottom; background laptop shows a blurred account label x770-920 y170-260", "auto ok; manual box added (precaution)", "zoom"),
    "8542": ("uid", "bottom-left", "auto ok", "preview"),
    "8544": ("uid", "faint UID x340-660 y2655-2715 (OCR missed)", "manual box added", "zoom"),
    "8546": ("uid", "bottom-left", "auto ok", "preview"),
    # HSR cutscene
    "8564": ("uid", "bottom-left", "auto ok", "preview"),
    "8565": ("uid; name", "UID x1300-1510 y2855-2985; laptop in background shows the owner's name x40-210 y190-300", "box tightened; manual box added", "zoom"),
    "8566": ("uid", "partial at bottom edge x0-320 y2980-3024", "manual box (round 4)", "zoom"),
    "8567": ("uid", "bottom-left", "auto ok", "zoom"),
    "8568": ("uid", "bottom-left", "auto ok", "preview"),
    "8569": ("uid", "bottom-left", "auto ok", "preview"),
    "8570": ("uid; name?", "UID rotated at bottom edge; background monitor shows a blurred account label x0-200 y900-1020", "manual box added (edge of UID + precaution)", "zoom"),
    "8571": ("uid", "bottom-left", "auto ok", "preview"),
    "8572": ("uid", "bottom-left", "auto ok", "preview"),
    "8573": ("uid", "bottom-left", "auto ok", "preview"),
    # HSR menu / map
    "8548": ("uid", "bottom-left", "auto ok", "zoom"),
    "8549": ("uid", "rotated x1600-2050 y4010-4240", "box tightened (widened right to cover last digit)", "zoom"),
    "8550": ("none", "UID outside frame", "-", "preview"),
    "8552": ("uid", "faint UID x290-530 y2630-2680 (OCR missed)", "manual box added", "zoom"),
    "8553": ("uid", "bottom-left", "auto ok", "zoom"),
    # Silver Palace
    "8277": ("uid; name", "UID digits at bottom edge x1450-1760 y4180-4284; player tag 'KillingMeSoftly / L&DS' rotated x430-1070 y2650-2840", "manual boxes added", "zoom"),
    "8278": ("uid; name", "UID bottom-left; player tag x40-520 y1775-1845", "auto ok; manual box added", "zoom"),
    "8279": ("name", "player tag x30-560 y1805-1875; UID below visible screen", "manual box added", "zoom"),
    "8280": ("uid", "bottom-left", "auto ok", "zoom"),
    "8283": ("uid", "digits x0-260 y4120-4225 (OCR missed)", "manual box added", "zoom"),
    "8284": ("uid", "bottom-left", "auto ok", "zoom"),
    "8285": ("uid", "bottom-left", "auto ok", "zoom"),
    "8286": ("uid", "digits at bottom edge x900-1300 y4180-4284 (OCR missed)", "manual box added", "zoom"),
    "8288": ("uid", "bottom-left", "auto ok", "zoom"),
    "8289": ("uid", "bottom-left", "auto ok", "zoom"),
}

log = {r["file"]: r for r in csv.DictReader(open(LOG, encoding="utf-8"))}
files = sorted(p.relative_to(ORIG).as_posix() for p in ORIG.rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".heic", ".png"}
               and any(k in p.as_posix() for k in ("genshin_impact", "honkai_star_rail", "silver_palace")))
rows, missing = [], []
for rel in files:
    num = rel.rsplit("IMG_", 1)[1].split(".")[0]
    if num not in R:
        missing.append(rel)
        continue
    found, loc, action, checked = R[num]
    reasons = log.get(rel, {}).get("reasons", "")
    if "name" in reasons and "name" not in found:  # Genshin Traveler name 'Serenity' found by OCR
        found += "; name"
        loc += "; player names in the party list (OCR --names)"
        action += "; name auto (--names)"
    rows.append({"file": rel, "found": found, "location": loc, "action": action,
                 "checked": checked, "boxes_now": reasons})
out = PHONE_WORK / "uid_review.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["file", "found", "location", "action", "checked", "boxes_now"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows; missing:", missing)
