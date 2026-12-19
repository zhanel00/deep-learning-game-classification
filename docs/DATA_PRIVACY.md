### Privacy redaction of test photos (before `test-set-v1`)

Phone photos can show the player's UID (Genshin Impact, Honkai: Star Rail,
Silver Palace) and the iPhone EXIF contains GPS location. Before tagging the
test set, every photo was passed through `scripts/2_privacy/redact_uid.py`:

1. EXIF orientation applied, then **all EXIF removed** (incl. GPS).
2. EasyOCR (en+ru) finds text; boxes with `UID`, digit strings of 8+ digits,
   or a private list of nicknames are pixelated and blurred.
3. Missed areas were added by hand in `manual_boxes.csv`; oversized automatic
   boxes were dropped with `manual_skip.csv`.
4. Every photo was checked by eye using previews with red frames around each
   blurred area. The previews and the log are written to a separate folder
   (`--review`, kept outside the published photos); the published JPEGs have
   no frames.

Command used:

    python redact_uid.py --in phone_originals --out phone_redacted --review phone_work/_review \
        --gpu --max-side 1024 --manual manual_boxes.csv --skip manual_skip.csv --names private_names.txt

**Orientation (part of preprocessing).** Before redaction every photo is made upright by
`src/orient.py::auto_orient`: (1) the EXIF orientation flag is applied; (2) EasyOCR reads the
photo (long side 1024 px) at 0/90/180/270 degrees and counts confidently read words (conf >= 0.5,
3+ letters); a rotation wins only with >= 2 words and more than 2x the words of the unrotated photo,
otherwise the photo is left as it is; (3) photos with no readable text on screen are set by hand in
`phone_work/rotation_override.csv` (5 Steam Deck combat photos). The thresholds were checked against
an eye check of all 460 photos (orientation only, no labels): 21 of 26 sideways/upside-down photos
found automatically, 0 upright photos rotated by mistake. Every decision is logged in
`phone_work/rotation_log.csv`. The rule uses only pixels and EXIF, no label information. It was
decided before any test evaluation, and the same function is used for dev, test and any new photo
(also at inference: `demo_utils.open_photo`). This mainly fixes Steam Deck
photos taken with the phone held flat, where EXIF does not record that the screen is sideways.

Only screen text is changed; the game image itself is untouched, so the
redaction should not affect classification.

**Publication.** Redacted copies (no EXIF/GPS, UIDs and player names pixelated, eye-checked by the author) are published in `phone_set/` at the tag `test-set-v1`; the originals are not published.
