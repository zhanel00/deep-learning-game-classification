"""paths.py - every folder and file location of the project in one place.

All scripts import from here instead of writing C:\\dssc\\... by hand. To run the project somewhere else, set the
environment variable DSSC_ROOT (default C:\\dssc) - nothing else has to change.

Layout:
  <root>/repo/           the git repository (code, configs, docs, small results)
  <root>/data/           data, not in git: web screenshots + cache, redacted phone photos, phone_work tables
  <root>/runs/           trained models and logs, not in git
  <root>/outputs/        analysis outputs (some contain phone photos), not in git
  <root>/phone_originals iPhone originals WITH GPS: private, never copied anywhere
  <root>/private/        other private files (nicknames, review previews, notebooks with photo outputs)
  <root>/archive/        old versions, kept for history
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("DSSC_ROOT", r"C:\dssc"))
PY = ROOT / ".venv" / "Scripts" / "python.exe"          # the project's Python

# code (git)
REPO = ROOT / "repo"
SRC = REPO / "src"
SCRIPTS = REPO / "scripts"
CONFIGS = REPO / "configs"
NOTEBOOKS = REPO / "notebooks"
RESULTS = REPO / "results"                              # small results without phone photos

# web data (not in git)
DATA = ROOT / "data"
TD = DATA / "train_data"                                # web screenshots/frames; split csv paths are relative to it
WEB_SPLIT = TD / "pilot_split_v2_cache.csv"             # the split used by all final runs (cached 448 px images)

# phone photos (not in git). Only REDACTED photos are read by the models; test rows never.
PHONE = DATA / "phone_redacted"
PHONE_WORK = DATA / "phone_work"
PHONE_SPLIT = PHONE_WORK / "phone_split.csv"            # split = dev / test
LABELS = PHONE_WORK / "tracker_labels.csv"              # scene_id, light, angle, ... per photo
FAIL_CSV = PHONE_WORK / "failure_causes_dev.csv"
ROTATION_OVERRIDE = PHONE_WORK / "rotation_override.csv"
ROTATION_LOG = PHONE_WORK / "rotation_log.csv"
ORIGINALS = ROOT / "phone_originals"                    # GPS inside: read only by the redaction step
PRIVATE = ROOT / "private"
REVIEW = PRIVATE / "review"                             # previews with red frames, contact sheets

# results
RUNS = ROOT / "runs"                                    # one folder per training run
OUTPUTS = ROOT / "outputs"
OUT_MODELS = OUTPUTS / "models"                         # model comparison
OUT_TUNING = OUTPUTS / "tuning"                         # ConvNeXt-T tuning
OUT_GAP = OUTPUTS / "gap"                               # domain-gap analysis
DEMO_CACHE = OUTPUTS / "demo_cache"                     # notebook cache (embeddings, sweeps)
