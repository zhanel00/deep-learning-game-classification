"""Build tracker_labels.csv for the Google Sheet "Labels" tab: one row per phone photo (460).

Columns: file, class, photographer, device, scene_id, light, angle, shot, content_type, notes
- file: original file name as in Drive (e.g. IMG_8391.JPG, IMG_3814.HEIC)
- class: training class id; OOD photos get their game id (silver_palace, ac_odyssey, rogue_trader)
- photographer: A = me/, B = friend/
- scene_id: <class_short>_<A|B>_s<NN>; one scene = one capture burst (same rule as phone_split:
  within one scene folder, sorted by EXIF time, a gap > 120 s starts a new burst);
  bursts are numbered s01, s02, ... in time order within class + photographer.
- content_type: from the scene folder (exploration / combat / dialogue / cutscene / menu_map)
- device, light, angle, shot: left empty to fill in by hand
Written as UTF-8 with BOM (Excel / Google Sheets open it correctly).
No GPS or other EXIF values are written.
"""
import csv
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

from paths import ORIGINALS as ORIG, PHONE as RED, PHONE_WORK, LABELS as OUT  # noqa: E402
PROV = PHONE_WORK / "provenance.csv"
GAP = 120
SHORT = {"baldurs_gate_3": "bg3", "genshin_impact": "gen", "honkai_star_rail": "hsr",
         "metaphor_refantazio": "meta", "oblivion": "obl", "onimusha_wots": "oni",
         "pathfinder_wotr": "pf", "persona3_reload": "p3r", "persona5_royal": "p5r",
         "phantom_blade_zero": "pbz", "skyrim": "sky", "silver_palace": "silver", "ac_odyssey": "aco",
         "rogue_trader": "wrt"}
PHOT = {"me": "A", "friend": "B"}
OOD_ID = {"silver_palace": "silver_palace", "assassin_s creed odyssey": "ac_odyssey",
          "warhammer rogue trader": "rogue_trader"}  # OOD folder -> game id
key = lambda rel: str(PurePosixPath(rel).with_suffix("")).lower()

times = {}
for r in csv.DictReader(open(PROV, encoding="utf-8")):
    if r["exif_time"].strip():
        times[key(r["file"])] = datetime.strptime(r["exif_time"][:19], "%Y:%m:%d %H:%M:%S")
orig_by_key = {key(p.relative_to(ORIG).as_posix()): p.name for p in ORIG.rglob("*") if p.is_file()}

items = []  # (photographer, cls, scene_folder, rel, time)
for p in sorted(RED.rglob("*.jpg")):
    rel = p.relative_to(RED).as_posix()
    phot, top, scene, _ = rel.split("/")
    cls = OOD_ID.get(scene.lower(), scene) if top == "ood_other_games" else top
    items.append((phot, cls, scene, rel, times[key(rel)]))

# bursts within each scene folder
bursts = defaultdict(list)  # (phot, cls) -> list of (start_time, [items])
by_folder = defaultdict(list)
for it in items:
    by_folder[(it[0], it[1], it[2])].append(it)
for (phot, cls, _), its in by_folder.items():
    its.sort(key=lambda x: x[4])
    cur, last = [], None
    for it in its:
        if last is not None and (it[4] - last).total_seconds() > GAP:
            bursts[(phot, cls)].append(cur); cur = []
        cur.append(it); last = it[4]
    bursts[(phot, cls)].append(cur)

rows = []
for (phot, cls), bl in bursts.items():
    bl.sort(key=lambda b: b[0][4])
    for n, b in enumerate(bl, 1):
        for phot_, cls_, scene, rel, _ in b:
            name = orig_by_key[key(rel)]
            ctype = "" if cls in OOD_ID.values() else re.sub(r"^\d+_", "", scene.split(" ")[0])
            note = "duplicate of IMG_3818" if re.fullmatch(r"IMG_3818\(1\)\.\w+", name) else ""
            rows.append({"file": name, "class": cls, "photographer": PHOT[phot], "device": "",
                         "scene_id": f"{SHORT[cls]}_{PHOT[phot]}_s{n:02d}", "light": "", "angle": "",
                         "shot": "", "content_type": ctype, "notes": note, "_rel": rel})
rows.sort(key=lambda r: (r["class"], r["photographer"], r["scene_id"], r["file"]))
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["file", "class", "photographer", "device", "scene_id", "light",
                                      "angle", "shot", "content_type", "notes"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
print("rows", len(rows), "| unique file names", len({r["file"] for r in rows}),
      "| scenes", len({r["scene_id"] for r in rows}))
print("ood scene folders:", sorted({r["_rel"].split("/")[2] for r in rows if "ood_other_games" in r["_rel"]}))
print("content types:", sorted({r["content_type"] for r in rows}))
print("notes:", [(r["file"], r["notes"]) for r in rows if r["notes"]])
