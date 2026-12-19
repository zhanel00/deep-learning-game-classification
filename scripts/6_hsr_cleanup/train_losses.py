"""Per-image loss of the final model on its own training images (step 1 of the HSR clean-up experiment).

For every web train image of split v3: cross-entropy loss and predicted class of each of the 3 final runs
(eval mode, no augmentation, the same preprocessing as at test time), plus the mean over seeds.
For HSR also the Fandom file name and a "chest" guess (name contains Treasure/Chest).
No phone photo is used here: this touches only web train images.

Outputs
  outputs/hsr_cleanup/train_losses.csv          all train images
  C:/dssc/data/hsr_cleanup/hsr_cleanup_candidates.csv   HSR images to review (keep = empty, for the author)
  C:/dssc/private/review/hsr_cleanup_candidates.jpg     contact sheet: 60 highest-loss HSR + 24 random chest images
"""
import csv
import random
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import data  # noqa: E402
import networks  # noqa: E402
from paths import REPO, RUNS, TD  # noqa: E402

SPLIT = TD / "pilot_split_v3_cache.csv"
FINAL = [RUNS / f"nb_20261219_1929_v3_convnext_tiny_lr0.0001_s{s}" for s in range(3)]
OUT = REPO / "outputs" / "hsr_cleanup"
CAND = Path(r"C:\dssc\data\hsr_cleanup\hsr_cleanup_candidates.csv")
SHEET = Path(r"C:\dssc\private\review\hsr_cleanup_candidates.jpg")
HSR = "honkai_star_rail"


def fandom_names():
    rows = csv.DictReader(open(TD / "data" / "fandom_manifest.csv", encoding="utf-8-sig"))
    out = {}
    for r in rows:
        name = urllib.parse.unquote(r["url"].split("/images/")[1].split("/")[2])
        out[str(Path(r["path"]).with_suffix(""))] = (name, r["source_id"].split(":", 2)[-1])
    return out


def main():
    classes = data.class_names(SPLIT)
    rows = data.web_rows("train", SPLIT)
    ds = data.ScreenshotDataset(rows, {c: i for i, c in enumerate(classes)}, data.eval_transform())
    y = torch.tensor([classes.index(r["class"]) for r in rows])
    table = pd.DataFrame({"path": [r["path"] for r in rows], "class": [r["class"] for r in rows],
                          "source": [r["source"] for r in rows]})
    for s, run in enumerate(FINAL):
        model, _, _ = networks.load_trained(run)
        prob = torch.tensor(networks.predict(model, ds, batch_size=64, workers=8), dtype=torch.float64)
        table[f"loss_s{s}"] = F.nll_loss(prob.clamp_min(1e-12).log(), y, reduction="none").numpy()
        table[f"pred_s{s}"] = [classes[i] for i in prob.argmax(1).tolist()]
        del model
        torch.cuda.empty_cache()
    table["loss_mean"] = table[[f"loss_s{s}" for s in range(3)]].mean(axis=1)
    table["wrong_seeds"] = sum((table[f"pred_s{s}"] != table["class"]).astype(int) for s in range(3))

    names = fandom_names()
    # the cache path is cache_448/<original path>
    orig = [str(Path(p).with_suffix("")) for p in table["path"].str.replace(r"^cache_\d+/", "", regex=True)]
    table["fandom_file"] = [names.get(p, ("", ""))[0] for p in orig]
    table["fandom_category"] = [names.get(p, ("", ""))[1] for p in orig]
    table["is_chest_guess"] = table["fandom_file"].str.contains(r"treasure|chest", flags=re.I)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "train_losses.csv", index=False)

    h = table[table["class"] == HSR].sort_values("loss_mean", ascending=False)
    cand = h.assign(keep="")[["path", "source", "fandom_file", "fandom_category", "is_chest_guess", "loss_mean",
                              "wrong_seeds", "pred_s0", "keep"]]
    CAND.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(CAND, index=False, encoding="utf-8-sig")

    # contact sheet
    top = h.head(60)
    rng = random.Random(0)
    chest = h[h["is_chest_guess"] & ~h["path"].isin(top["path"])]
    chest = chest.loc[rng.sample(list(chest.index), min(24, len(chest)))]
    tiles = [(r, "high loss") for _, r in top.iterrows()] + [(r, "chest sample") for _, r in chest.iterrows()]
    W, H, ncol = 320, 200, 6
    sheet = Image.new("RGB", (W * ncol, (H + 34) * ((len(tiles) + ncol - 1) // ncol)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (r, kind) in enumerate(tiles):
        img = data.load_web({"path": r["path"]}).convert("RGB")
        img.thumbnail((W, H))
        x, yy = (k % ncol) * W, (k // ncol) * (H + 34)
        sheet.paste(img, (x, yy))
        color = (200, 0, 0) if kind == "high loss" else (0, 90, 200)
        draw.text((x + 2, yy + H + 1), f"#{k} {kind} loss {r['loss_mean']:.2f} -> {data.SHORT[r['pred_s0']]}",
                  fill=color)
        draw.text((x + 2, yy + H + 15), Path(r["path"]).name[:16] + "  " + str(r["fandom_file"])[:30], fill=(0, 0, 0))
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(SHEET, quality=88)

    # summary
    print("train images:", len(table))
    print(table.groupby("class")["loss_mean"].describe(percentiles=[.5, .9, .99]).round(3).to_string())
    print("\nwrong on >=2 seeds per class:\n", table[table.wrong_seeds >= 2].groupby("class").size().to_string())
    print("\nHSR by source:", h["source"].value_counts().to_dict())
    print("HSR chest guess:", int(h["is_chest_guess"].sum()), "of", len(h))
    print("HSR mean loss chest vs not:", h.groupby("is_chest_guess")["loss_mean"].mean().round(3).to_dict())
    print("HSR top-60 by loss, chest share:", round(top["is_chest_guess"].mean(), 2),
          "| predicted as:", top["pred_s0"].map(data.SHORT).value_counts().to_dict())
    print("files:", OUT / "train_losses.csv", CAND, SHEET)


if __name__ == "__main__":
    main()
