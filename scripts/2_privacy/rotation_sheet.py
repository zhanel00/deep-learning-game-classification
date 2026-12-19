"""Contact sheet for the eye check of orientation: every photo the pipeline rotated (new upright redacted copy)
and every Steam Deck photo it left as is. Output: private/review/rotation_check.jpg (private: phone photos)."""
import csv
from pathlib import Path, PurePosixPath
from PIL import Image, ImageDraw

from paths import PHONE_WORK as W, PHONE as NEW, REVIEW  # noqa: E402
OLD = NEW   # after the swap the rotated copies are in phone_redacted
log = list(csv.DictReader(open(W / "rotation_log.csv", encoding="utf-8-sig")))
dev = {PurePosixPath(r["file"]).stem.lower(): r["device"] for r in csv.DictReader(open(W / "tracker_labels.csv", encoding="utf-8-sig"))}
STEAMDECK = ("friend/metaphor_refantazio/", "friend/persona3_reload/")  # all shot on a Steam Deck (checked by eye)
jpg = lambda f: PurePosixPath(f).with_suffix(".jpg").as_posix()
rot = [(NEW / jpg(r["file"]), f"{PurePosixPath(r['file']).stem} {r['auto_rot']}deg {r['decided_by']}") for r in log if int(r["auto_rot"])]
keep = [(OLD / jpg(r["file"]), f"{PurePosixPath(r['file']).stem} not rotated") for r in log
        if not int(r["auto_rot"]) and r["file"].startswith(STEAMDECK)]
TW, TH, COLS = 300, 230, 8
items = [("ROTATED", None)] + rot + [("STEAM DECK, NOT ROTATED", None)] + keep
rows = 0; x = 0; layout = []
for it in items:
    if it[1] is None:                       # section header starts a new row
        if x: rows += 1; x = 0
        layout.append((it, 0, rows)); rows += 0.25; continue
    layout.append((it, x, rows)); x += 1
    if x == COLS: x = 0; rows += 1
H = int((rows + 1) * TH)
sheet = Image.new("RGB", (COLS * TW, H), "white"); d = ImageDraw.Draw(sheet)
for (path, label), cx, ry in layout:
    y = int(ry * TH)
    if label is None:
        d.text((6, y + 10), path, fill="blue"); continue
    im = Image.open(path); im.thumbnail((TW - 8, TH - 26))
    sheet.paste(im, (cx * TW + 4, y + 20)); d.text((cx * TW + 4, y + 4), label, fill="red")
out = REVIEW / "rotation_check.jpg"; REVIEW.mkdir(parents=True, exist_ok=True); sheet.save(out, quality=85)
print(out, len(rot), "rotated,", len(keep), "steam deck not rotated")
