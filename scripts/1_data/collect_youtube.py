"""Step 1e. Frames of YouTube videos without downloading the whole video.

!! The YouTube ToS forbid downloading without YouTube's own "download" button.
!! This is a separate source (source=youtube): it can be switched off as a whole, and the report has to name this
!! risk plainly. The risk-free alternative is Steam trailers (collect_steam_trailers.py).

Run (pip install yt-dlp; needs ffmpeg):
    python scripts/collect_youtube.py --list configs/youtube_videos.csv \
        --videos data/youtube_videos.csv --manifest data/youtube_frames_manifest.csv \
        --per-class 600 --cap 800

configs/youtube_videos.csv is filled in by hand: class,youtube_url
Choose gameplay without a face cam or streamer overlays; for Skyrim/Oblivion the vanilla game.

Why not download: some videos are playthroughs of tens of hours (6+ GB each), and only hundreds of frames are needed:
  1. yt-dlp takes only the metadata (duration, title, description, tags) and the direct link to the video stream
     (no audio, up to 720p);
  2. mod filter by title / description / tags (looks_modded from extract_video_frames.py);
  3. target per class --per-class frames (at most --cap), shared between the videos of the class in proportion to
     their duration;
  4. time points evenly between 3 % and 97 % of the duration (no intro, no credits); new points fall between the ones
     already taken; for each one only the ~5 s stream segment holding it is fetched;
  5. the same filters as extract_video_frames.py: dark/flat frames and pHash near-duplicates (FRAME_THRESH),
     also against the frames already saved;
  6. manifest: source=youtube, source_id = youtube:<id>, t_sec = time of the frame,
     group = youtube:<id>:<t_sec // 900> (15-minute chunks: a class with one long video can be split into
     train/val by chunks, and neighbouring frames stay together).
The script can be resumed: the state is rebuilt from the files data/raw/<class>/yt<id>_<t>s.jpg and the manifest is
rewritten after every video, so a second run only adds frames. A stream link lives a few hours, so the frames are
taken right after the link is obtained.
"""
import argparse
import bisect
import csv
import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_data import hamming, phash  # same pHash as imagehash.phash, without the extra package
import numpy as np
import requests
import yt_dlp
from PIL import Image

from extract_video_frames import FRAME_THRESH, is_flat_or_dark, looks_modded

MAX_HEIGHT = 720      # frames are resized to 224-384 px in training anyway
CHUNK_S = 900         # 15 minutes per group
WORKERS = 4           # parallel ffmpeg calls; more would hit the YouTube limits
OVERSAMPLE = 1.4      # GUESS: the filters drop some frames (55-90 % were kept in the first pass)
FIELDS = ["class", "url", "source", "source_id", "group", "path", "sha256", "width", "height", "t_sec"]


def read_playlist(url: str, headers: dict) -> list[tuple[float, float, str]]:
    """HLS playlist -> [(start, duration, segment url)]. Every .ts segment can be decoded on its own."""
    lines = requests.get(url, headers=headers, timeout=60).text.splitlines()
    segs, start = [], 0.0
    for k, line in enumerate(lines):
        if line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
            segs.append((start, dur, lines[k + 1]))
            start += dur
    return segs


def grab_frame_direct(url: str, headers: dict, t: float, out: Path) -> bool:
    """Fallback for videos without HLS (some very long ones): ffmpeg seeks in the https stream itself."""
    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    try:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-headers", hdr, "-ss", f"{t:.1f}",
                        "-i", url, "-frames:v", "1", "-pix_fmt", "yuvj420p", "-q:v", "2", str(out)],
                       check=True, timeout=300)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    return out.exists() and out.stat().st_size > 0


def grab_frame(segs: list, headers: dict, t: float, out: Path) -> bool:
    """Fetch only the segment (~5 s, ~1 MB) that holds time t and take a frame from it.
    `ffmpeg -ss t -i <playlist>` took 3-7 minutes per frame on videos of tens of hours."""
    i = max(0, bisect.bisect_right([s[0] for s in segs], t) - 1)
    start, _, seg_url = segs[i]
    seg = out.with_suffix(".ts")
    try:
        r = requests.get(seg_url, headers=headers, timeout=60)
        r.raise_for_status()
        seg.write_bytes(r.content)
        # the first (key) frame of the segment: at most ~5 s before t. -ss inside a .ts gave empty output
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(seg), "-frames:v", "1", "-pix_fmt", "yuvj420p", "-q:v", "2", str(out)], check=True, timeout=60)
    except (requests.RequestException, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    finally:
        seg.unlink(missing_ok=True)
    return out.exists() and out.stat().st_size > 0


def existing_frames(out_dir: str, cls: str, vid: str) -> dict[int, Path]:
    """Frames of the video already saved: {t_sec: path}. A YouTube id can contain '_' -> rsplit."""
    out = {}
    for p in (Path(out_dir) / cls).glob(f"yt{vid}_*s.jpg"):
        stem_vid, t = p.stem[2:].rsplit("_", 1)
        if stem_vid == vid:
            out[int(t[:-1])] = p
    return out


def new_times(duration: float, have: list[int], n: int) -> list[float]:
    """n new time points on the 3 %..97 % grid, at least 2 s from the ones already taken."""
    if n <= 0:
        return []
    grid = np.linspace(0.03, 0.97, len(have) + n + 2)[1:-1] * duration
    have_a = np.array(sorted(have)) if have else np.array([-1e9])
    free = [t for t in grid if np.min(np.abs(have_a - t)) > 2]
    if len(free) > n:
        free = [free[i] for i in np.linspace(0, len(free) - 1, n).round().astype(int)]
    return free


def row_for(cls: str, vid: str, t: int, path: Path) -> dict:
    data = path.read_bytes()
    w, h = Image.open(path).size
    sid = f"youtube:{vid}"
    return {"class": cls, "url": f"https://youtu.be/{vid}#t={t}", "source": "youtube",
            "source_id": sid, "group": f"{sid}:{t // CHUNK_S}", "path": path.as_posix(),
            "sha256": hashlib.sha256(data).hexdigest(), "width": w, "height": h, "t_sec": t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="configs/youtube_videos.csv")
    ap.add_argument("--videos", default="data/youtube_videos.csv", help="list of the processed videos")
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--manifest", default="data/youtube_frames_manifest.csv")
    ap.add_argument("--per-class", type=int, default=600, help="target number of YouTube frames per class")
    ap.add_argument("--cap", type=int, default=800, help="at most this many YouTube frames per class")
    args = ap.parse_args()

    # HLS (m3u8): ~5 s segments can be fetched one by one; direct https streams give 403 without a JS runtime
    opts = {"format": f"bestvideo[height<={MAX_HEIGHT}][protocol=m3u8_native][vcodec^=avc1]"
                      f"/bestvideo[height<={MAX_HEIGHT}][protocol=m3u8_native]"
                      f"/bestvideo[height<={MAX_HEIGHT}][ext=webm]/bestvideo[height<={MAX_HEIGHT}]",  # webm: Cues index, a seek takes ~15 s; an mp4 of 117 h takes minutes
            "quiet": True, "noplaylist": True}
    todo = list(csv.DictReader(open(args.list, newline="", encoding="utf-8-sig")))
    videos, rows = {}, {}          # by video id

    def save():
        with open(args.videos, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["class", "video_url", "source", "source_id", "title", "duration_s", "status"])
            w.writeheader()
            w.writerows(videos.values())
        with open(args.manifest, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows.values():
                w.writerows(r)

    with yt_dlp.YoutubeDL(opts) as ydl:
        # 1) metadata and the mod filter for all videos: the durations are needed to share the class target
        metas = []
        for row in todo:
            meta = ydl.extract_info(row["youtube_url"], download=False)
            text = " ".join([meta.get("title", ""), meta.get("description", "") or "",
                             " ".join(meta.get("tags") or [])])
            status = "modded" if looks_modded(text) else "ok"
            videos[meta["id"]] = {"class": row["class"], "video_url": row["youtube_url"], "source": "youtube",
                                  "source_id": f"youtube:{meta['id']}", "duration_s": meta["duration"],
                                  "title": f"{meta['title']} | {meta.get('channel', '')}", "status": status}
            if status == "modded":
                print(f"[skip modded] {row['class']:20s} {meta['title']}")
                continue
            metas.append((row, meta))
            have = existing_frames(args.out_dir, row["class"], meta["id"])
            rows[meta["id"]] = [row_for(row["class"], meta["id"], t, p) for t, p in sorted(have.items())]

        # 2) quota per video: the class target in proportion to the duration
        total_dur = {}
        for row, meta in metas:
            total_dur[row["class"]] = total_dur.get(row["class"], 0) + meta["duration"]
        target = min(args.per_class, args.cap)

        for row, meta in metas:
            cls, vid = row["class"], meta["id"]
            quota = round(target * meta["duration"] / total_dur[cls])
            have = existing_frames(args.out_dir, cls, vid)
            need = quota - len(have)
            if need <= 0:
                print(f"{cls:20s} {vid} have={len(have)} quota={quota}: ok")
                continue
            # near-duplicates are checked against all YouTube frames of the class, not only of this video
            kept_hashes = [phash(Image.open(p)) for p in Path(args.out_dir, cls).glob("yt*.jpg")]
            n_flat = n_dup = n_fail = n_new = 0
            for attempt in range(3):           # a fresh link every round; top up if the filters dropped many
                times = new_times(meta["duration"], list(existing_frames(args.out_dir, cls, vid)),
                                  int(np.ceil((need - n_new) * OVERSAMPLE)))
                if not times or n_new >= need:
                    break
                info = ydl.extract_info(row["youtube_url"], download=False)
                hdrs = info.get("http_headers", {})
                hls = info.get("protocol") == "m3u8_native"
                segs = read_playlist(info["url"], hdrs) if hls else None
                with tempfile.TemporaryDirectory() as tmp:
                    jobs = [(t, Path(tmp) / f"{k:05d}.jpg") for k, t in enumerate(times)]
                    with ThreadPoolExecutor(WORKERS) as ex:
                        ok = list(ex.map(lambda j: grab_frame(segs, hdrs, *j) if hls
                                         else grab_frame_direct(info["url"], hdrs, *j), jobs))
                    for (t, fp), good in zip(jobs, ok):
                        if n_new >= need:
                            break
                        if not good:
                            n_fail += 1
                            continue
                        img = Image.open(fp)
                        if is_flat_or_dark(img):
                            n_flat += 1
                            continue
                        h = phash(img)
                        if len(kept_hashes) and hamming(h, kept_hashes).min() <= FRAME_THRESH:
                            n_dup += 1
                            continue
                        kept_hashes.append(h)
                        path = Path(args.out_dir) / cls / f"yt{vid}_{int(t):06d}s.jpg"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(fp.read_bytes())
                        rows[vid].append(row_for(cls, vid, int(t), path))
                        n_new += 1
                if n_fail > len(times) // 2:   # the stream does not respond: give up on this video
                    break
            rows[vid].sort(key=lambda r: r["t_sec"])
            save()
            print(f"{cls:20s} {vid} {meta['duration'] / 3600:6.1f}h quota={quota} had={len(have)} new={n_new} "
                  f"flat={n_flat} near_dup={n_dup} failed={n_fail}  {videos[vid]['title'][:60]}", flush=True)

    save()
    print(f"saved {sum(len(r) for r in rows.values())} frames -> {args.manifest}")


if __name__ == "__main__":
    main()
