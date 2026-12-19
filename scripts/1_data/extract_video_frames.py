"""Step 2b. Extract frames from videos (Steam trailers, press-kit videos, local files).

Run (needs ffmpeg):
    python scripts/extract_video_frames.py --videos data/videos.csv \
        --out-dir data/raw --manifest data/frames_manifest.csv --step 2 --max-frames 60

Three filters against near-duplicates:
  1. ffmpeg takes 1 frame every --step seconds, not all 30 frames per second;
  2. a frame is dropped if its pHash is within FRAME_THRESH of a frame already kept from the same video
     (a static scene, a cut back to the same shot);
  3. --max-frames: if there are still too many frames, they are taken evenly over time.
The frames that remain are still correlated within a video, so the manifest gets group = source_id and the split
puts the whole video on one side.

Dark and flat frames (fades, logos on black, credits) are dropped by brightness and contrast.
"""
import argparse
import csv
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

from build_data import hamming, phash  # same pHash as imagehash.phash, without the extra package
import numpy as np
from PIL import Image

FRAME_THRESH = 12   # GUESS: within one video we cut more aggressively than between sources (8)
MIN_MEAN = 25       # GUESS: mean brightness 0..255; below = a fade
MIN_STD = 20        # GUESS: std of brightness; below = a flat frame / a title on a plain background
# Mod filter: for every video that is not from an official source (YouTube, fan videos).
MOD_WORDS = ("mod", "modded", "enb", "reshade", "overhaul", "4k texture", "remaster mod", "skyblivion")


def looks_modded(title: str) -> bool:
    """Rough filter by title. It misses videos that do not name their mods, so Skyrim/Oblivion frames from
    unofficial videos still have to be checked by eye."""
    t = title.lower()
    # whole words (+ plural): the substring "mod" also matched "modern", "mode", "model" (e.g. BG3 "modern rpg")
    return any(re.search(rf"\b{re.escape(w)}s?\b", t) for w in MOD_WORDS)


def ffmpeg_frames(video: str, step: float, out_dir: Path) -> list[Path]:
    """1 frame every `step` seconds, width at most 1920. ffmpeg reads files and HLS URLs."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video,
           "-vf", f"fps=1/{step},scale='min(1920,iw)':-2", "-q:v", "2",
           str(out_dir / "%05d.jpg")]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("*.jpg"))


def is_flat_or_dark(img: Image.Image) -> bool:
    g = np.asarray(img.convert("L"))       # uint8, no float copy of the whole frame
    return g.mean() < MIN_MEAN or g.std() < MIN_STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos.csv")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--manifest", default="data/frames_manifest.csv")
    ap.add_argument("--step", type=float, default=2.0, help="seconds between frames")
    ap.add_argument("--max-frames", type=int, default=60, help="at most this many frames per video")
    args = ap.parse_args()

    out_rows = []
    for v in csv.DictReader(open(args.videos, newline="", encoding="utf-8-sig")):
        if v["source"] != "steam_trailer" and looks_modded(v.get("title", "")):
            print(f"[skip modded] {v['title']}")
            continue
        vid = v["source_id"].split(":")[-1]
        with tempfile.TemporaryDirectory() as tmp:
            frames = ffmpeg_frames(v["video_url"], args.step, Path(tmp))
            kept, kept_hashes, n_flat, n_dup = [], [], 0, 0
            for k, fp in enumerate(frames):
                img = Image.open(fp)
                if is_flat_or_dark(img):
                    n_flat += 1
                    continue
                h = phash(img)
                if len(kept_hashes) and hamming(h, kept_hashes).min() <= FRAME_THRESH:
                    n_dup += 1
                    continue
                kept_hashes.append(h)
                kept.append((k * args.step, fp, h))
            if len(kept) > args.max_frames:      # evenly over time, not the first N
                idx = np.linspace(0, len(kept) - 1, args.max_frames).round().astype(int)
                kept = [kept[i] for i in idx]

            for t, fp, h in kept:
                data = fp.read_bytes()
                path = Path(args.out_dir) / v["class"] / f"vid{vid}_{int(t):05d}s.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                w, hgt = Image.open(fp).size
                out_rows.append({
                    "class": v["class"], "url": f"{v['video_url']}#t={int(t)}",
                    "source": v["source"], "source_id": v["source_id"], "group": v["source_id"],
                    "path": path.as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
                    "width": w, "height": hgt,
                })
        print(f"{v['class']:22s} {v.get('title', '')[:40]:40s} frames={len(frames)} "
              f"flat={n_flat} near_dup={n_dup} kept={len(kept)}")

    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"saved {len(out_rows)} frames -> {args.manifest}")


if __name__ == "__main__":
    main()
