"""Step 0: one pass of v3c_s0 over web val (all), web train (100 per class, seed 0) and phone DEV.
Saves outputs/gap/extract_v3c_s0.npz: logits, 768-d embeddings, labels, domain, low-level image stats.
Image stats are computed on the 224x224 centre crop the model sees (before the corner mask).
"""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

import gap_common as G

STAT_NAMES = ["brightness", "contrast", "saturation", "hue", "colorfulness", "sharpness", "dark_share"]


def img_stats(pil):
    a = np.asarray(pil, dtype=np.float32) / 255.0
    luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    hsv = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    h = hsv[..., 0] * 2 * np.pi / 180.0                     # OpenCV hue 0..180 -> radians
    w = s + 1e-6                                            # saturation-weighted circular mean hue
    hue = (np.degrees(np.arctan2((np.sin(h) * w).sum(), (np.cos(h) * w).sum())) + 360) % 360
    rg = a[..., 0] - a[..., 1]; yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    sharp = cv2.Laplacian((luma * 255).astype(np.uint8), cv2.CV_64F).var()
    return [luma.mean(), luma.std(), s.mean(), hue, colorful, sharp, (luma < 0.1).mean()]


def run(model, items, loader):
    """items: list of rows; loader: row -> PIL. Returns logits, emb, stats."""
    def prep(r):
        img = loader(r)
        return G.model_input(img), img_stats(G.crop(img))
    L, E, S = [], [], []
    with ThreadPoolExecutor(12) as ex:
        prepped = list(ex.map(prep, items))
    for i in range(0, len(prepped), 64):
        x = torch.stack([p[0] for p in prepped[i:i + 64]]).cuda()
        lg, em = G.forward(model, x)
        L.append(lg.cpu().numpy()); E.append(em.cpu().numpy())
    S = [p[1] for p in prepped]
    return np.concatenate(L), np.concatenate(E), np.array(S, dtype=np.float32)


def main():
    t0 = time.time()
    classes = G.classes(); ci = {c: i for i, c in enumerate(classes)}
    model = G.load_model()
    val = G.web_rows("val")
    rng = random.Random(0)
    train = []
    for c in classes:
        rows = [r for r in G.web_rows("train") if r["class"] == c]
        train += rng.sample(rows, min(100, len(rows)))
    dev = G.dev_rows()

    out = {}
    for name, rows, loader, key in [("val", val, G.load_web, "path"), ("train", train, G.load_web, "path"),
                                    ("dev", dev, G.load_dev, "file")]:
        lg, em, st = run(model, rows, loader)
        out[f"{name}_logits"], out[f"{name}_emb"], out[f"{name}_stats"] = lg, em, st
        out[f"{name}_y"] = np.array([ci.get(r["class"], -1) for r in rows])   # -1 = OOD
        out[f"{name}_files"] = np.array([r[key] for r in rows])
        print(name, len(rows), f"{time.time() - t0:.0f}s")
    out["classes"] = np.array(classes); out["stat_names"] = np.array(STAT_NAMES)
    np.savez_compressed(G.OUT / "extract_v3c_s0.npz", **out)
    p = out["dev_logits"].argmax(1); y = out["dev_y"]; m = y >= 0
    print("check dev acc (should match eval_phone_dev s0 0.635):", (p[m] == y[m]).mean())


if __name__ == "__main__":
    main()
