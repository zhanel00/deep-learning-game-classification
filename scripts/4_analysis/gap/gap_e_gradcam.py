"""(e) Grad-CAM (last ConvNeXt stage) on phone-DEV photos, model v3c_s0.
Per class: up to 2 correct (most confident) and up to 2 wrong (most confident wrong) dev photos.
CAM is computed for the PREDICTED class. Shown on the 224 crop the model sees (with the corner mask).
Outputs: e1_gradcam.jpg (local file, contains redacted dev photos - do not publish), e_cases.csv
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import gap_common as G
from data import mask_corner

classes = G.classes(); K = len(classes); ci = {c: i for i, c in enumerate(classes)}
model = G.load_model()
layer = model.features[-1]
acts, grads = {}, {}
layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))


def gradcam(img):
    x = G.model_input(img).unsqueeze(0).cuda().requires_grad_(True)
    model.zero_grad()
    logits = model(x)                                   # float32 for clean gradients
    p = logits.softmax(1)[0]
    k = int(p.argmax())
    logits[0, k].backward()
    a, g = acts["a"][0], grads["g"][0]                  # (C,7,7)
    cam = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
    cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
    return k, float(p[k]), cam


dev = [r for r in G.dev_rows() if r["class"] in ci]
res = []
for r in dev:
    img = G.load_dev(r)
    k, conf, cam = gradcam(img)
    res.append({"file": r["file"], "true": r["class"], "pred": classes[k], "conf": conf, "cam": cam})

picked = []
for c in classes:
    rs = [x for x in res if x["true"] == c]
    ok = sorted([x for x in rs if x["pred"] == c], key=lambda x: -x["conf"])[:2]
    bad = sorted([x for x in rs if x["pred"] != c], key=lambda x: -x["conf"])[:2]
    picked.append((c, ok, bad))

fig, axes = plt.subplots(K, 4, figsize=(12, 3 * K))
for row, (c, ok, bad) in enumerate(picked):
    cells = ok + [None] * (2 - len(ok)) + bad + [None] * (2 - len(bad))
    for col, x in enumerate(cells):
        ax = axes[row, col]; ax.axis("off")
        if x is None:
            ax.text(.5, .5, "—", ha="center", va="center"); continue
        base = np.asarray(G.crop(mask_corner(G.load_dev({"file": x["file"]}))), np.float32) / 255
        heat = np.asarray(Image.fromarray((x["cam"] * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
        ax.imshow(base); ax.imshow(heat, cmap="jet", alpha=.45)
        tag = "OK" if x["pred"] == c else "WRONG"
        ax.set_title(f"{tag}: {G.SHORT[x['true']]} -> {G.SHORT[x['pred']]} ({x['conf']:.2f})\n"
                     f"{x['file'].split('/')[-1]}", fontsize=8, color="green" if tag == "OK" else "red")
fig.suptitle("Grad-CAM, v3c_s0, phone dev: 2 correct + 2 wrong per class (CAM for the predicted class)", y=1.0)
fig.tight_layout(); fig.savefig(G.OUT / "e1_gradcam.jpg", dpi=80); plt.close(fig)

with open(G.OUT / "e_cases.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["file", "true", "pred", "conf", "shown"])
    shown = {x["file"] for _, ok, bad in picked for x in ok + bad}
    for x in res:
        w.writerow([x["file"], x["true"], x["pred"], round(x["conf"], 3), x["file"] in shown])
print("dev photos:", len(res), "acc fp32:", np.mean([x["true"] == x["pred"] for x in res]), "shown:", len(shown))
