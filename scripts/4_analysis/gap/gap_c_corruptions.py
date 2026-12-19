"""(c) Controlled corruptions of WEB val (100 per class, seed 0) at 3 strengths -> macro-F1 curves, model v3c_s0.
Each corruption is applied to the full image, then the usual corner mask + Resize 256 + CenterCrop 224.
Also: phone DEV in grayscale vs colour (does colour matter on phone photos?).
Outputs: c1_corruption_curves.png, c2_corruptions.csv, c3_examples.jpg (web val examples only), c_summary.json
"""
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

import gap_common as G
from corruptions import CORRUPTIONS, NEEDS_RNG, gray


CORR = CORRUPTIONS


def predict(model, imgs):
    P = []
    for i in range(0, len(imgs), 128):
        x = torch.stack([G.model_input(im) for im in imgs[i:i + 128]]).cuda()
        P.append(G.forward(model, x)[0].argmax(1).cpu().numpy())
    return np.concatenate(P)


def main():
    classes = G.classes(); K = len(classes); ci = {c: i for i, c in enumerate(classes)}
    model = G.load_model()
    rng0 = random.Random(0)
    val = []
    for c in classes:
        rows = [r for r in G.web_rows("val") if r["class"] == c]
        val += rng0.sample(rows, min(100, len(rows)))
    y = np.array([ci[r["class"]] for r in val])
    with ThreadPoolExecutor(12) as ex:
        base = list(ex.map(G.load_web, val))

    res = {"clean": G.macro_f1(y, predict(model, base), K)[0]}
    print("clean", round(res["clean"], 3))
    rows_out = [{"corruption": "clean", "level": 0, "strength": "", "macro_f1": round(res["clean"], 4)}]
    examples = []
    for name, (fn, levels, lab) in CORR.items():
        res[name] = []
        for lv, s in enumerate(levels, 1):
            def apply(ix):
                i, im = ix
                return fn(im, s, random.Random(i)) if name in NEEDS_RNG else fn(im, s)
            with ThreadPoolExecutor(12) as ex:
                imgs = list(ex.map(apply, enumerate(base)))
            f1 = G.macro_f1(y, predict(model, imgs), K)[0]
            res[name].append(f1)
            rows_out.append({"corruption": name, "level": lv, "strength": f"{lab}={s}", "macro_f1": round(f1, 4)})
            if lv == 3:
                examples.append((name, imgs[37]))
            print(name, lv, s, round(f1, 3))

    # phone dev: colour vs grayscale (dev rows only)
    dev = G.dev_rows(); dev = [r for r in dev if r["class"] in ci]
    yd = np.array([ci[r["class"]] for r in dev])
    with ThreadPoolExecutor(12) as ex:
        dimg = list(ex.map(G.load_dev, dev))
    dev_col = G.macro_f1(yd, predict(model, dimg), K)[0]
    dev_gray = G.macro_f1(yd, predict(model, [gray(im, 1.0) for im in dimg]), K)[0]
    val_gray = res["grayscale"][2]
    rows_out += [{"corruption": "DEV colour", "level": 0, "strength": "", "macro_f1": round(dev_col, 4)},
                 {"corruption": "DEV grayscale", "level": 3, "strength": "blend=1.0", "macro_f1": round(dev_gray, 4)}]

    with open(G.OUT / "c2_corruptions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name in CORR:
        ax.plot([0, 1, 2, 3], [res["clean"]] + res[name], "o-", label=name)
    ax.axhline(dev_col, color="k", ls="--", label=f"phone dev, colour ({dev_col:.2f})")
    ax.axhline(dev_gray, color="gray", ls=":", label=f"phone dev, grayscale ({dev_gray:.2f})")
    ax.set_xticks([0, 1, 2, 3], ["clean", "weak", "medium", "strong"]); ax.set_ylabel("macro-F1 (web val, 1100 imgs)")
    ax.set_title("v3c_s0: web val under controlled corruptions"); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(G.OUT / "c1_corruption_curves.png", dpi=130); plt.close(fig)

    tiles = [im.resize((300, int(300 * im.height / im.width))) for _, im in examples]
    hmax = max(t.height for t in tiles)
    sheet = Image.new("RGB", (300 * 5, (hmax + 18) * 2), "white"); d = ImageDraw.Draw(sheet)
    for k, ((name, _), t) in enumerate(zip(examples, tiles)):
        x, yy = (k % 5) * 300, (k // 5) * (hmax + 18)
        sheet.paste(t, (x, yy + 18)); d.text((x + 4, yy + 3), f"{name} (strong)", fill="black")
    sheet.save(G.OUT / "c3_examples.jpg", quality=88)

    summ = {"clean_val": res["clean"], "dev_colour": dev_col, "dev_gray": dev_gray, "val_gray": val_gray,
            "drop_at_strong": {n: round(res["clean"] - res[n][2], 3) for n in CORR}}
    json.dump(summ, open(G.OUT / "c_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
