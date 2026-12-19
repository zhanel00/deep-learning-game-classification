"""CLIP ViT-B/16 (open_clip, pretrained "openai") for the model comparison. No fine-tuning.
(a) zero-shot: average text embedding of 4 prompt templates per game title;
(b) linear probe: logistic regression on frozen L2-normalised image features of web train,
    C chosen by web VAL macro-F1 (so the val number is slightly optimistic; dev is untouched by the choice).
CLIP's own preprocessing (Resize 224 bicubic, CenterCrop 224, CLIP mean/std); the corner mask is applied first,
as for all other models. Phone: DEV rows only.
Out: runs/cmp_clip_zeroshot_s0/, runs/cmp_clip_linprobe_s0/ (preds.npz + metrics.json, same format as train_cmp.py)
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from data import dev_rows, mask_corner, web_rows
from metrics import macro_f1
from paths import PHONE, RUNS, TD

TITLES = {"baldurs_gate_3": "Baldur's Gate 3", "genshin_impact": "Genshin Impact",
          "honkai_star_rail": "Honkai: Star Rail", "metaphor_refantazio": "Metaphor: ReFantazio",
          "oblivion": "The Elder Scrolls IV: Oblivion", "onimusha_wots": "Onimusha: Way of the Sword",
          "pathfinder_wotr": "Pathfinder: Wrath of the Righteous", "persona3_reload": "Persona 3 Reload",
          "persona5_royal": "Persona 5 Royal", "phantom_blade_zero": "Phantom Blade Zero",
          "skyrim": "The Elder Scrolls V: Skyrim"}
TEMPLATES = ["a photo of a screen showing the video game {}.", "a screenshot of the video game {}.",
             "gameplay footage of {}.", "a photo of a monitor displaying {}, a video game."]


def main():
    t0 = time.time()
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    model = model.cuda().eval()
    tr, va, dev = web_rows("train"), web_rows("val"), dev_rows()   # dev_rows(): phone DEV only, never test
    classes = sorted({r["class"] for r in tr})
    c2i = {c: i for i, c in enumerate(classes)}

    @torch.no_grad()
    def feats(paths):
        def load(p):
            return pre(mask_corner(Image.open(p).convert("RGB")))
        out = []
        with ThreadPoolExecutor(12) as ex:
            for i in range(0, len(paths), 256):
                x = torch.stack(list(ex.map(load, paths[i:i + 256]))).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = model.encode_image(x).float()
                out.append(torch.nn.functional.normalize(f, dim=-1).cpu())
        return torch.cat(out).numpy()

    Ftr = feats([TD / r["path"] for r in tr]); Fva = feats([TD / r["path"] for r in va])
    Fdv = feats([PHONE / r["file"] for r in dev])
    ytr = np.array([c2i[r["class"]] for r in tr]); yva = np.array([c2i[r["class"]] for r in va])
    print(f"features {time.time() - t0:.0f}s", flush=True)

    with torch.no_grad():
        T = []
        for c in classes:
            e = model.encode_text(tok([t.format(TITLES[c]) for t in TEMPLATES]).cuda()).float()
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            T.append(torch.nn.functional.normalize(e, dim=0))
        T = torch.stack(T).cpu().numpy()
    scale = model.logit_scale.exp().item()
    soft = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)

    best = None
    for C in [0.3, 1, 3, 10, 30, 100]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Ftr, ytr)
        f1 = float(macro_f1(yva, clf.predict(Fva), len(classes))[0])
        print(f"linprobe C={C}: val F1 {f1:.4f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    n_params = sum(p.numel() for p in model.visual.parameters())

    for name, pv, pd, extra in [
        ("zeroshot", soft(scale * Fva @ T.T), soft(scale * Fdv @ T.T), {"templates": TEMPLATES}),
        ("linprobe", best[2].predict_proba(Fva), best[2].predict_proba(Fdv), {"C": best[1]}),
    ]:
        out = RUNS / f"cmp_clip_{name}_s0"; out.mkdir(parents=True, exist_ok=True)
        f1 = float(macro_f1(yva, pv.argmax(1), len(classes))[0])
        np.savez_compressed(out / "preds.npz", classes=np.array(classes), val_prob=pv, val_y=yva,
                            val_path=np.array([r["path"] for r in va]), val_source=np.array([r["source"] for r in va]),
                            dev_prob=pd, dev_file=np.array([r["file"] for r in dev]),
                            dev_class=np.array([r["class"] for r in dev]))
        json.dump({"classes": classes, "history": [{"epoch": 0, "val_macro_f1": f1}], "params": n_params,
                   "sec_per_epoch": None, "peak_mem_GB": None,
                   "args": {"model": f"clip_vitb16_{name}", "lr": None, "seed": 0, **extra}},
                  open(out / "metrics.json", "w"), indent=2)
        print(f"{name}: val F1 {f1:.4f}", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
