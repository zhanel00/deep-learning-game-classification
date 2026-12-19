# Phone photo set (frozen at git tag `test-set-v1`)

499 photos of game screens taken with phones by two people (photographer A and B): monitors, a TV and a Steam Deck,
11 games of the project plus 3 other games as out-of-distribution (OOD) examples.

| split | photos | used for |
|---|---|---|
| dev | 112 (104 of the 11 games + 8 OOD) | model choice, tuning, calibration, thresholds |
| test | 387 | the final evaluation only, run once after the tag `test-set-v1` |

* **Split rule.** Photos are grouped into series (one scene, a few seconds apart; `scene_id`). For every class the
  series are shuffled (`random.Random(2026)`) and the first 2 series of at most 12 photos go to dev; everything else is
  test. A series is never split between dev and test. Photos added later (HSR and Warhammer Rogue Trader, 19.12.2026)
  went to test only; an exact duplicate upload (IMG_3818(1)) was removed.
* **Redaction.** Before any model saw them, player UIDs and nicknames were blurred (EasyOCR boxes + manual boxes,
  every photo eye-checked), photos were rotated upright and downscaled to 1024 px. All metadata (EXIF, GPS) was removed.
  These redacted copies are published here (eye-checked by the author); the originals are not published.
* **Labels.** `labels.csv`: `file` (path under `images/`), `class` (one of the 11 games, or `ood`), `ood_game`,
  `split`, `photographer`, `device`, `scene_id` (capture burst: the unit of the dev/test split and of the bootstrap), `scene_tracker` (the scene as labelled by hand in the tracker; one scene can hold several bursts), `light`, `angle`, `shot`, `content_type`, `notes`.
* **Frozen.** Nothing is added to or changed in `test` after the tag `test-set-v1`.

The games shown remain © their publishers; the photos are shared for non-commercial teaching and research only.
