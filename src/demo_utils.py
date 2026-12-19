"""Figures and cached analyses for notebooks/experiment_demo.ipynb.

The notebook shows the experiment; the long plotting code lives here so the notebook cells stay short.
Data, metrics and inference come from data.py, metrics.py and networks.py (the same code as the scripts).

Rules kept here:
  * phone data: only rows with split == "dev" are read (data.dev_rows asserts it); the TEST section of the notebook is
    locked behind RUN_TEST=False + git tag test-set-v1;
  * phone photos are read from data/phone_redacted only (UIDs and nicknames blurred), never from phone_originals;
  * nothing about phone photos goes to Trackio (numbers of web train/val only).
Slow results (embeddings, corruption sweep, image statistics) are cached in outputs/demo_cache.
"""
import json
import math
import random
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter, ImageOps

import corruptions
import metrics
import networks
from data import (MEAN, OOD, SHORT, STD, ImageListDataset, PhoneDevDataset, ScreenshotDataset, class_names, dev_rows,
                  eval_transform, load_dev, load_web, mask_corner, read_csv, web_rows)
from experiments import FAMILY, FINAL_LR, FINAL_MODEL, MODEL_NAMES, SEEDS, comparison_run
from paths import DEMO_CACHE as CACHE, FAIL_CSV, LABELS, OUT_MODELS, PHONE_SPLIT, RUNS

CACHE.mkdir(parents=True, exist_ok=True)
# colour = family (blues: CNN, oranges: transformer, green: CLIP); shade = model inside the family
COLOR = {"convnext_tiny": "#08519c", "resnet50": "#3182bd", "regnet_y_3_2gf": "#6baed6",
         "efficientnet_v2_s": "#9ecae1", "scratch_resnet18": "#525252",
         "swin_t": "#a63603", "dinov2_vits14": "#e6550d", "vit_b_16": "#fd8d3c",
         "clip_linprobe": "#31a354", "clip_zeroshot": "#a1d99b"}
SOURCES = ["youtube", "steam_trailer", "fandom", "steam_store", "presskit"]
VAL_BATCH, DEV_BATCH = 128, 64      # the batch sizes used when preds.npz was written (bf16 results depend on them)


# ----------------------------------------------------------------------------------------------- data
def phone_split_counts():
    """Photos per class in dev and test. Reads only the class and split columns: no test image is opened."""
    counts = defaultdict(lambda: defaultdict(int))
    for r in read_csv(PHONE_SPLIT):
        counts[r["class"]][r["split"]] += 1
    return counts


def open_photo(path, orient=True):
    """Open a NEW photo for inference the same way as the dataset: EXIF + automatic upright rotation."""
    from orient import auto_orient
    img = Image.open(path)
    return auto_orient(img)[0] if orient else img.convert("RGB")


def scene_of(dev_file):
    """Photo series (scene_id) of a dev photo."""
    if not hasattr(scene_of, "table"):
        scene_of.table = {PurePosixPath(r["file"]).stem.lower(): r["scene_id"] for r in read_csv(LABELS)}
    return scene_of.table[PurePosixPath(dev_file).stem.lower()]


def yt_time(path):
    """cache_448/data/raw/<class>/yt<id>_000655s.jpg -> (video id, seconds)."""
    video, t = PurePosixPath(path).stem[2:].rsplit("_", 1)
    return video, int(t.rstrip("s"))


def versions():
    import platform

    import sklearn
    import torch
    import torchvision
    out = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
           "cuda": torch.version.cuda, "scikit-learn": sklearn.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    for name in ("timm", "open_clip", "trackio", "umap"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = "-"
    return out


# ------------------------------------------------------------------------------------------- galleries
def show_grid(images, titles, ncol, size=2.6, suptitle=None, title_colors=None):
    nrow = math.ceil(len(images) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(size * ncol, size * 0.8 * nrow + 0.4))
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes):
        ax.axis("off")
        if k < len(images) and images[k] is not None:
            ax.imshow(images[k])
            ax.set_title(titles[k], fontsize=8, color=title_colors[k] if title_colors else "black")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def thumb(img, width=360):
    return img.resize((width, max(1, int(width * img.height / img.width))))


def web_gallery(seed=0, split_file=None):
    """One random train image per class and source; rows = classes."""
    rng = random.Random(seed)
    kw = {"split_file": split_file} if split_file else {}
    classes = class_names(**kw)
    by = defaultdict(list)
    for r in web_rows("train", **kw):
        by[(r["class"], r["source"])].append(r)
    sources = [s for s in SOURCES if any((c, s) in by for c in classes)]
    images, titles = [], []
    for c in classes:
        for s in sources:
            if by[(c, s)]:
                images.append(thumb(load_web(rng.choice(by[(c, s)]))))
                titles.append(f"{SHORT[c]} / {s}")
            else:
                images.append(None)
                titles.append("")
    return show_grid(images, titles, len(sources), size=2.4, suptitle="Web train: one random image per class and source")


def youtube_timeline(video_id=None):
    """Frames of one long video: time on x, split as colour; shows the 15-minute chunks and the gap frames."""
    videos = defaultdict(list)
    for r in web_rows():
        if r["source"] == "youtube":
            videos[yt_time(r["path"])[0]].append(r)
    if video_id is None:  # the longest video that has train, val and gap frames
        video_id = max((v for v, rs in videos.items() if len({r["split"] for r in rs}) == 3), key=lambda v: len(videos[v]))
    rows = videos[video_id]
    fig, ax = plt.subplots(figsize=(11, 2.3))
    colors = {"train": "#3182bd", "val": "#e6550d", "gap": "#bdbdbd"}
    for split in ("train", "val", "gap"):
        minutes = [yt_time(r["path"])[1] / 60 for r in rows if r["split"] == split]
        ax.scatter(minutes, [0] * len(minutes), marker="|", s=300, color=colors[split], label=f"{split} ({len(minutes)})")
    for k in range(int(max(yt_time(r["path"])[1] for r in rows) / 900) + 2):
        ax.axvline(k * 15, color="k", lw=.4, ls=":")
    ax.set_yticks([])
    ax.set_xlabel("minute of the video (dotted lines = 15-min chunks = groups)")
    ax.set_title(f"YouTube video {video_id} ({SHORT[rows[0]['class']]}): frames by split")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


def dev_gallery(seed=0):
    """One redacted dev photo per class (and OOD); dev rows only."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in dev_rows():
        by[r["class"]].append(r)
    classes = class_names() + [OOD]
    images = [thumb(load_dev(rng.choice(by[c]))) for c in classes]
    return show_grid(images, [SHORT[c] for c in classes], 6, size=2.8,
                     suptitle="Phone DEV: one photo per class (redacted copies, dev rows only)")


# ------------------------------------------------------------------------------------- augmentations
def aug_steps():
    """Every screen_aug transform on its own with p = 1 (training uses the probabilities in screen_aug.py)."""
    from torchvision import transforms
    from torchvision.transforms import v2

    from screen_aug import Glare, Moire, RandomGamma, ScreenBorder
    return [("ScreenBorder (bezel + room)", ScreenBorder(p=1.0)),
            ("RandomPerspective 0.3", transforms.RandomPerspective(0.3, p=1.0)),
            ("RandomResizedCrop 0.35-1", transforms.RandomResizedCrop(448, scale=(0.35, 1.0), ratio=(0.6, 1.8))),
            ("Glare", Glare(p=1.0)),
            ("Moire", Moire(p=1.0)),
            ("ColorJitter 0.4", transforms.ColorJitter(0.4, 0.4, 0.4, hue=0.03)),
            ("RandomGamma 0.7-1.4", RandomGamma(0.7, 1.4)),
            ("GaussianBlur sigma<=1.5", transforms.GaussianBlur(5, sigma=(0.1, 1.5))),
            ("JPEG q 40-90", v2.JPEG(quality=(40, 90)))]


def denorm(x):
    """Normalised tensor -> image array in 0..1 for plotting."""
    return (x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)).clip(0, 1)


# ------------------------------------------------------------------------------------ image statistics
def img_stats(img):
    small = img.copy()
    small.thumbnail((448, 448))
    gray = np.asarray(ImageOps.grayscale(small), np.float32) / 255
    hsv = np.asarray(small.convert("HSV"), np.float32) / 255
    edges = np.asarray(ImageOps.grayscale(small).filter(ImageFilter.FIND_EDGES), np.float32) / 255
    return {"brightness": gray.mean(), "contrast": gray.std(), "saturation": hsv[..., 1].mean(), "sharpness": edges.var()}


def stats_web_vs_dev(n_web=400, seed=0):
    cache = CACHE / "img_stats.json"
    if cache.exists():
        return json.load(open(cache))
    web = random.Random(seed).sample(web_rows("val"), n_web)
    out = {"web val": [img_stats(load_web(r)) for r in web], "phone dev": [img_stats(load_dev(r)) for r in dev_rows()]}
    out = {k: {m: [float(s[m]) for s in v] for m in v[0]} for k, v in out.items()}
    json.dump(out, open(cache, "w"))
    return out


# --------------------------------------------------------------------------------------------- runs
def chosen_lr():
    return json.load(open(OUT_MODELS / "chosen_lr.json"))


def final_runs():
    """The three seed runs of the final model (the comparison runs of ConvNeXt-T at lr 1e-4)."""
    return [comparison_run(FINAL_MODEL, FINAL_LR, s) for s in SEEDS]


def histories():
    """{model: {lr: {seed: history}}} for all cmp_* runs."""
    out = defaultdict(lambda: defaultdict(dict))
    for d in RUNS.glob("cmp_*"):
        if "clip" in d.name or not (d / "metrics.json").exists():
            continue
        info = json.load(open(d / "metrics.json"))
        a = info["args"]
        out[a["model"]][a["lr"]][a["seed"]] = info["history"]
    return out


def _band(ax, hists, key, x_of, color, label, ls="-"):
    """Mean over seeds as a line, +-1 std as a band."""
    n = min(len(h) for h in hists)
    y = np.array([[e[key] for e in h[:n]] for h in hists])
    x = np.array([x_of(e) for e in hists[0][:n]])
    ax.plot(x, y.mean(0), color=color, ls=ls, lw=1.8, label=label)
    if len(hists) > 1:
        ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=.18, lw=0)


def _models_in_order(hist):
    return sorted(hist, key=lambda m: (FAMILY[m], m))


def plot_training_curves(key="val_macro_f1", ylabel="web val macro-F1"):
    """Two panels (pretrained 10 epochs, scratch 30); mean over 3 seeds +- std; chosen lr only."""
    hist, chosen = histories(), chosen_lr()
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for m in _models_in_order(hist):
        runs = list(hist[m][chosen[m]].values())
        ax = right if m.startswith("scratch") else left
        _band(ax, runs, key, lambda e: e["epoch"], COLOR[m], f"{MODEL_NAMES[m]} ({FAMILY[m]}, n={len(runs)})",
              ls="-" if FAMILY[m] == "CNN" else "--")
    left.set_title("Pretrained (ImageNet / LVD-142M), 10 epochs")
    right.set_title("From scratch (ResNet-18), 30 epochs")
    for ax in (left, right):
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    left.set_xticks(range(1, 11))
    fig.suptitle(f"Training curves at the chosen lr: mean over 3 seeds, band = +-1 std  ({key})")
    fig.tight_layout()
    return fig


def plot_progress_curves(key="val_macro_f1"):
    """All models on one axis: x = share of the training budget (0-100 %)."""
    hist, chosen = histories(), chosen_lr()
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in _models_in_order(hist):
        runs = list(hist[m][chosen[m]].values())
        n = len(runs[0])
        _band(ax, runs, key, lambda e, n=n: 100 * e["epoch"] / n, COLOR[m], MODEL_NAMES[m],
              ls="-" if FAMILY[m] == "CNN" else "--")
    ax.set_xlabel("training progress, % of the epochs (10 for pretrained, 30 for scratch)")
    ax.set_ylabel(key)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax.set_title("Same curves on a common 0-100 % axis")
    fig.tight_layout()
    return fig


def plot_lr_search():
    """Seed-0 runs of both learning rates for every model."""
    hist, chosen = histories(), chosen_lr()
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, m in zip(axes.ravel(), _models_in_order(hist)):
        for lr in sorted(hist[m]):
            h = hist[m][lr].get(0)
            if h:
                ax.plot([e["epoch"] for e in h], [e["val_macro_f1"] for e in h], "o-", ms=3,
                        lw=2.2 if lr == chosen[m] else 1, label=f"lr {lr:g}" + (" (chosen)" if lr == chosen[m] else ""))
        ax.set_title(MODEL_NAMES[m], fontsize=10)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        ax.set_xlabel("epoch")
    fig.suptitle("lr search (seed 0), web val macro-F1; lr chosen by the last-epoch val F1")
    fig.tight_layout()
    return fig


def plot_live_history(history, epochs):
    """The figure redrawn after every epoch while the notebook trains."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4))
    ep = [h["epoch"] for h in history]
    a.plot(ep, [h["train_loss"] for h in history], "o-")
    a.set_title("train loss")
    b.plot(ep, [h["val_macro_f1"] for h in history], "o-", color="#e6550d")
    b.set_title("web val macro-F1")
    for ax in (a, b):
        ax.set_xlim(0.5, epochs + .5)
        ax.set_xlabel("epoch")
        ax.grid(alpha=.3)
    return fig


# ------------------------------------------------------------------------------------------- results
def load_preds(runs):
    return [np.load(Path(r) / "preds.npz") for r in runs]


def dev_labels(z):
    """Class index of every dev photo; -1 for the OOD photos (games the model does not know)."""
    classes = list(z["classes"])
    return np.array([classes.index(c) if c in classes else -1 for c in z["dev_class"]])


def plot_confusion(ax, cm, labels, title, norm=True):
    m = cm / np.maximum(cm.sum(1, keepdims=True), 1) if norm else cm
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if norm else None)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j] >= 0.01:
                ax.text(j, i, f"{m[i, j]:.2f}"[1:] if m[i, j] < 1 else "1", ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > .5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)


def bootstrap_dev_and_drop(preds, n_boot=metrics.N_BOOT, seed=metrics.BOOT_SEED):
    """Dev macro-F1 and drop (val - dev) for the seed runs of one model, with group-bootstrap 95 % CIs
    (dev photo series and val video groups resampled within each class)."""
    z0 = preds[0]
    k = len(z0["classes"])
    y_dev, y_val = dev_labels(z0), z0["val_y"]
    known = y_dev >= 0
    val_group = {r["path"]: r["group"] for r in web_rows("val")}
    dev_by_class = metrics.groups_by_class(y_dev, np.array([scene_of(f) for f in z0["dev_file"]]), known)
    val_by_class = metrics.groups_by_class(y_val, np.array([val_group[p] for p in z0["val_path"]]))
    dev_pred = [z["dev_prob"].argmax(1) for z in preds]
    val_pred = [z["val_prob"].argmax(1) for z in preds]
    rng = np.random.default_rng(seed)
    dev, val = np.zeros(n_boot), np.zeros(n_boot)
    for b in range(n_boot):
        di, vi = metrics.resample_groups(dev_by_class, rng), metrics.resample_groups(val_by_class, rng)
        dev[b] = np.mean([metrics.macro_f1(y_dev[di], p[di], k)[0] for p in dev_pred])
        val[b] = np.mean([metrics.macro_f1(y_val[vi], p[vi], k)[0] for p in val_pred])
    dev_f1 = np.mean([metrics.macro_f1(y_dev[known], p[known], k)[0] for p in dev_pred])
    val_f1 = np.mean([metrics.macro_f1(y_val, p, k)[0] for p in val_pred])
    return {"val_f1": val_f1, "dev_f1": dev_f1, "dev_ci": metrics.percentile_ci(dev),
            "drop": val_f1 - dev_f1, "drop_ci": metrics.percentile_ci(val - dev), "boot_dev": dev}


def confused_pairs(preds, top=10):
    """P(pred = j | true = i) pooled over seeds, on web val and on phone dev; the top pairs by dev rate."""
    z0 = preds[0]
    classes = list(z0["classes"])
    k = len(classes)
    y_dev = dev_labels(z0)
    known = y_dev >= 0
    cv = sum(metrics.confusion_matrix(z["val_y"], z["val_prob"].argmax(1), k) for z in preds)
    cd = sum(metrics.confusion_matrix(y_dev[known], z["dev_prob"][known].argmax(1), k) for z in preds)
    rate_val, rate_dev = cv / cv.sum(1, keepdims=True), cd / cd.sum(1, keepdims=True)
    pairs = [(rate_dev[i, j], rate_val[i, j], classes[i], classes[j])
             for i in range(k) for j in range(k) if i != j and rate_dev[i, j] > 0]
    return sorted(pairs, reverse=True)[:top]


# ------------------------------------------------------------------------------- model + embeddings
def model_input(img):
    """PIL image -> the tensor the model sees (corner mask + evaluation transform)."""
    return eval_transform()(mask_corner(img.copy()))


def predict_images(model, images, batch_size=VAL_BATCH):
    """Probabilities for PIL images in memory (same preprocessing as the datasets)."""
    return networks.predict(model, ImageListDataset(images, eval_transform()), batch_size=batch_size, workers=0)


def embeddings(model, n_train_per_class=150, seed=0, tag="convnext_s0"):
    """Probabilities + 768-d embeddings of a train subset (150 per class), all web val and all phone dev.
    Computed with networks.predict (the same code that wrote preds.npz) and cached."""
    cache = CACHE / f"emb_{tag}_{n_train_per_class}_v2.npz"
    if cache.exists():
        return dict(np.load(cache, allow_pickle=True))
    rng = random.Random(seed)
    classes = class_names()
    c2i = {c: i for i, c in enumerate(classes)}
    train = []
    for c in classes:
        rows = [r for r in web_rows("train") if r["class"] == c]
        train += rng.sample(rows, min(n_train_per_class, len(rows)))
    val, dev = web_rows("val"), dev_rows()
    tf = eval_transform()
    out = {}
    for name, dataset, rows, batch in (("train", ScreenshotDataset(train, c2i, tf), train, VAL_BATCH),
                                       ("val", ScreenshotDataset(val, c2i, tf), val, VAL_BATCH),
                                       ("dev", PhoneDevDataset(dev, tf), dev, DEV_BATCH)):
        prob, emb = networks.predict(model, dataset, batch_size=batch, embeddings=True)
        out[f"{name}_prob"], out[f"{name}_emb"] = prob, emb
        out[f"{name}_class"] = np.array([r["class"] for r in rows])
        out[f"{name}_id"] = np.array([r.get("path") or r["file"] for r in rows])
    np.savez_compressed(cache, **out)
    return out


def gradcam_cases(model, rows, k_correct=1, k_wrong=1):
    """Grad-CAM of the last ConvNeXt stage for the predicted class; per class the most confident right and wrong photo."""
    import torch
    layer = model.features[-1]
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    classes = class_names()
    results = []
    try:
        for r in rows:
            x = model_input(load_dev(r)).unsqueeze(0).cuda().requires_grad_(True)
            model.zero_grad()
            logits = model(x)
            p = logits.softmax(1)[0]
            k = int(p.argmax())
            logits[0, k].backward()
            weights = store["grad"][0].mean((1, 2))[:, None, None]       # mean gradient per channel
            cam = torch.relu((weights * store["act"][0]).sum(0))
            results.append({"row": r, "pred": classes[k], "conf": float(p[k].detach()),
                            "cam": (cam / (cam.max() + 1e-8)).detach().cpu().numpy()})
    finally:
        h1.remove()
        h2.remove()
    picked = []
    for c in classes:
        of_class = [x for x in results if x["row"]["class"] == c]
        picked += sorted([x for x in of_class if x["pred"] == c], key=lambda x: -x["conf"])[:k_correct]
        picked += sorted([x for x in of_class if x["pred"] != c], key=lambda x: -x["conf"])[:k_wrong]
    return picked


def cam_overlay(case):
    from torchvision import transforms
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    base = np.asarray(crop(mask_corner(load_dev(case["row"]))), np.float32) / 255
    heat = np.asarray(Image.fromarray((case["cam"] * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
    return (0.55 * base + 0.45 * plt.get_cmap("jet")(heat)[..., :3]).clip(0, 1)


# -------------------------------------------------------------------------------------- corruptions
def corruption_sample(n_per_class=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for c in class_names():
        rows += rng.sample([r for r in web_rows("val") if r["class"] == c], n_per_class)
    return rows


def corruption_sweep(model, n_per_class=40, seed=0, tag="convnext_s0"):
    """Web val sample under every corruption of corruptions.py at 3 strengths -> macro-F1. Cached."""
    cache = CACHE / f"corruptions_{tag}_{n_per_class}.json"
    if cache.exists():
        return json.load(open(cache))
    classes = class_names()
    rows = corruption_sample(n_per_class, seed)
    y = np.array([classes.index(r["class"]) for r in rows])
    with ThreadPoolExecutor(12) as ex:
        base = list(ex.map(load_web, rows))

    def f1(images):
        return float(metrics.macro_f1(y, predict_images(model, images).argmax(1), len(classes))[0])

    result = {"clean": f1(base), "levels": {}}
    for name, (_, levels, _) in corruptions.CORRUPTIONS.items():
        result["levels"][name] = [f1([corruptions.corrupt(name, im, s, i) for i, im in enumerate(base)]) for s in levels]
    json.dump(result, open(cache, "w"), indent=1)
    return result


# -------------------------------------------------------------------------------------- calibration
def reliability(ax, conf, correct, n_bins, label):
    points = metrics.reliability_points(conf, correct, n_bins)
    ax.plot([p[0] for p in points], [p[1] for p in points], "o-",
            label=f"{label} (ECE {metrics.ece(conf, correct, n_bins):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")


# ------------------------------------------------------------------------------------- TEST (locked)
def find_git():
    git = shutil.which("git")
    for p in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files (x86)\Git\cmd\git.exe"):
        if git is None and Path(p).exists():
            git = p
    return git


def assert_test_unlocked(repo, tag="test-set-v1"):
    """Raises unless git tag `tag` exists in `repo` (the commit that froze the test set)."""
    git = find_git()
    if git is None:
        raise RuntimeError("TEST is locked: git is not installed, so tag test-set-v1 cannot be checked.")
    r = subprocess.run([git, "-C", str(repo), "tag", "--list", tag], capture_output=True, text=True)
    if r.returncode != 0 or tag not in r.stdout.split():
        raise RuntimeError(f"TEST is locked: git tag {tag} not found in {repo}.")
    return True


# ------------------------------------------------------------------------------- failure gallery
CAUSES = ["light", "angle", "background", "look-alike class", "rare content", "label error"]


def failure_rows():
    """Dev errors with the proposed cause (or the confirmed one, once filled in)."""
    rows = read_csv(FAIL_CSV)
    for r in rows:
        r["cause"] = r.get("confirmed_cause") or r["proposed_cause"]
    return rows
