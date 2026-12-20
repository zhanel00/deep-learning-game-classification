"""One training run with the common protocol of the project: `train_model(TrainConfig(...))`.

Used by scripts/3_train/train_cmp.py (command line, the comparison and tuning queues) and by the notebook (section 3),
so there is exactly one training loop.

Protocol: web screenshots only; screen-photo augmentations + corner mask; class-weighted cross-entropy;
AdamW; 1 epoch of linear warm-up, then cosine decay to 0; bf16 autocast; web val after every epoch.
At the end: model.pt, metrics.json and preds.npz (probabilities on web val and on the phone DEV rows; test is never read).
"""
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

import networks
from data import PhoneDevDataset, ScreenshotDataset, class_names, dev_rows, eval_transform, web_rows
from metrics import confusion_matrix, macro_f1
from paths import RUNS, WEB_SPLIT
from screen_aug import screen_train_tf
from tracking import Tracker


@dataclass
class TrainConfig:
    model: str = "convnext_tiny"
    lr: float = 1e-4
    seed: int = 0
    epochs: int = 10
    batch: int = 64
    img_size: int = 224
    wd: float = 0.05                 # AdamW weight decay
    label_smoothing: float = 0.0
    extra_aug: bool = False          # stronger blur / grayscale / JPEG (tuning variant)
    balanced: bool = False           # balanced sampler instead of class weights in the loss (tuning variant)
    llrd: float | None = None        # layer-wise lr decay, ConvNeXt only (tuning variant)
    head_lr_mult: float = 1.0        # lr of the new head = lr * this (10 for the transformers)
    hard_mining: bool = False        # loss-weighted sampler (post-hoc HSR experiment, docs/POSTHOC_HSR_PROTOCOL.md)
    save_sample_loss: bool = False   # save runs/<run>/per_sample_loss.npy: (epochs x N) loss of each image in the training pass
    hard_max: float = 3.0            # sample weight = 1 + clip(loss / mean loss, 0, hard_max): at most 4x more often
    split_file: str = str(WEB_SPLIT)
    out: str | None = None           # default: runs/cmp_<model>_lr<lr>_s<seed>
    group: str = "pretrained"        # Trackio group (how runs are grouped on the dashboard)
    trackio: bool = True
    workers: int = 12
    log_every: int = 20              # steps between two loss points in Trackio

    def run_dir(self):
        return Path(self.out) if self.out else RUNS / f"cmp_{self.model}_lr{self.lr:g}_s{self.seed}"


class IndexedDataset(torch.utils.data.Dataset):
    """(x, y, i): the index lets the hard-mining loop store the loss of every training image."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, i


def class_weights(rows, classes):
    """w_c = N / (K * n_c): a rare class gets a larger weight; with equal classes every weight is 1."""
    counts = torch.zeros(len(classes))
    for r in rows:
        counts[classes.index(r["class"])] += 1
    return counts.sum() / (len(classes) * counts), counts


def convnext_llrd_groups(model, lr, decay, head_mult=1.0):
    """Layer-wise lr decay for ConvNeXt: stem+stage1 / stage2 / stage3 / stage4 / head.
    The lr of a block is lr * decay ** (number of blocks above it): early, generic layers move less."""
    f = model.features
    blocks = [list(f[i].parameters()) + list(f[i + 1].parameters()) for i in (0, 2, 4, 6)]
    groups = [{"params": p, "lr": lr * decay ** (4 - i)} for i, p in enumerate(blocks)]
    groups.append({"params": list(model.classifier.parameters()), "lr": lr * head_mult})
    return groups


def warmup_cosine(total_steps, warmup_steps):
    """lr multiplier: linear 0 -> 1 during warm-up, then cosine 1 -> 0."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return factor


def train_model(cfg: TrainConfig, on_epoch=None):
    """Train one model; on_epoch(history) is called after every epoch (the notebook redraws its plot there).
    Returns the run folder."""
    out = cfg.run_dir()
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)                    # order of the training batches

    # ---- data
    classes = class_names(cfg.split_file)
    c2i = {c: i for i, c in enumerate(classes)}
    train_rows, val_rows = web_rows("train", cfg.split_file), web_rows("val", cfg.split_file)
    weights, counts = class_weights(train_rows, classes)
    loader_kw = dict(num_workers=cfg.workers, pin_memory=True, persistent_workers=cfg.workers > 0)
    train_ds = ScreenshotDataset(train_rows, c2i, screen_train_tf(cfg.img_size, extra=cfg.extra_aug))
    track = cfg.hard_mining or cfg.save_sample_loss
    sample_loss = torch.full((len(train_rows),), float("nan"))
    loss_per_epoch = []
    if cfg.hard_mining:
        # epoch 1: uniform (with replacement); later epochs: weight from the loss of the previous time an image was seen
        assert not cfg.balanced
        sampler = WeightedRandomSampler(torch.ones(len(train_rows), dtype=torch.double), num_samples=len(train_rows),
                                        replacement=True, generator=gen)
        train_dl = DataLoader(IndexedDataset(train_ds), batch_size=cfg.batch, sampler=sampler, drop_last=True,
                              **loader_kw)
    elif cfg.balanced:                                                  # every class drawn equally often
        w = [float(1.0 / counts[c2i[r["class"]]]) for r in train_rows]
        sampler = WeightedRandomSampler(w, num_samples=len(train_rows), replacement=True, generator=gen)
        train_dl = DataLoader(train_ds, batch_size=cfg.batch, sampler=sampler, drop_last=True, **loader_kw)
    else:
        train_dl = DataLoader(IndexedDataset(train_ds) if track else train_ds, batch_size=cfg.batch, shuffle=True,
                              generator=gen, drop_last=True, **loader_kw)
    val_tf = eval_transform(cfg.img_size)
    val_dl = DataLoader(ScreenshotDataset(val_rows, c2i, val_tf), batch_size=128, shuffle=False, **loader_kw)
    y_val = np.array([c2i[r["class"]] for r in val_rows])

    # ---- model, optimiser, schedule, loss
    model, head = networks.build(cfg.model, len(classes))
    model = model.cuda()
    if cfg.llrd is not None:
        assert cfg.model == "convnext_tiny", "layer-wise lr decay is implemented for ConvNeXt only"
        param_groups = convnext_llrd_groups(model, cfg.lr, cfg.llrd, cfg.head_lr_mult)
    else:
        head_ids = {id(p) for p in head}
        param_groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg.lr},
                        {"params": head, "lr": cfg.lr * cfg.head_lr_mult}]
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.wd)
    steps_per_epoch = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(cfg.epochs * steps_per_epoch, steps_per_epoch))
    loss_fn = nn.CrossEntropyLoss(weight=None if cfg.balanced else weights.cuda(), label_smoothing=cfg.label_smoothing)

    n_params = networks.n_parameters(model)
    tracker = Tracker(out.name, cfg.group, {**asdict(cfg), "params": n_params}, enabled=cfg.trackio)

    # ---- training loop
    history, step = [], 0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, loss_sum, n_seen = time.time(), 0.0, 0
        epoch_loss = torch.full((len(train_rows),), float("nan"))
        for batch in train_dl:
            x, y = batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = loss_fn(logits, y)
            if track:
                l_i = nn.functional.cross_entropy(logits.detach().float(), y, reduction="none").cpu()
                sample_loss[batch[2]] = l_i
                epoch_loss[batch[2]] = l_i
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)
            step += 1
            if step % cfg.log_every == 0:
                tracker.log({"train/loss_step": loss.item(), "train/lr": sched.get_last_lr()[0]}, step=step)
        train_seconds = time.time() - t0
        if track:
            # loss of each image in this epoch (augmented, train mode); NaN = not drawn in this epoch.
            # (the hard-mining weights use the last loss seen, also from earlier epochs)
            loss_per_epoch.append(epoch_loss.numpy())
        if cfg.hard_mining:
            seen = ~torch.isnan(sample_loss)
            rel = torch.where(seen, sample_loss / sample_loss[seen].mean(), torch.ones_like(sample_loss))
            sampler.weights.copy_((1 + rel.clamp(0, cfg.hard_max)).double())

        val_pred = networks.predict(model, val_dl).argmax(1)
        val_f1, val_recall = macro_f1(y_val, val_pred, len(classes))
        val_acc = float((val_pred == y_val).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / n_seen, "val_acc": val_acc,
                        "val_macro_f1": float(val_f1), "train_seconds": train_seconds})
        tracker.log({"epoch": epoch, "epoch/train_loss": loss_sum / n_seen, "epoch/val_acc": val_acc,
                     "epoch/val_macro_f1": val_f1, "epoch/progress": epoch / cfg.epochs,
                     "system/epoch_seconds": train_seconds,
                     **{f"val_recall/{c}": r for c, r in zip(classes, val_recall)}}, step=step)
        print(f"[{out.name}] epoch {epoch}: loss={loss_sum / n_seen:.3f} val_acc={val_acc:.3f} "
              f"val_F1={val_f1:.3f} ({train_seconds:.0f}s)", flush=True)
        if on_epoch is not None:
            on_epoch(history)
        if not math.isfinite(loss_sum / n_seen):
            print("loss is not finite, stopping")
            break

    # ---- save weights, history and the predictions every analysis reads
    torch.save(model.state_dict(), out / "model.pt")
    if cfg.save_sample_loss:
        np.save(out / "per_sample_loss.npy", np.stack(loss_per_epoch).astype(np.float32))
    dev = dev_rows()
    val_prob = networks.predict(model, val_dl)
    dev_prob = networks.predict(model, PhoneDevDataset(dev, val_tf), batch_size=64, workers=4)
    networks.save_predictions(out / "preds.npz", classes, val_rows, val_prob, dev, dev_prob)
    json.dump({"classes": classes, "history": history, "val_recall": [float(r) for r in val_recall],
               "confusion": confusion_matrix(y_val, val_prob.argmax(1), len(classes)).tolist(),
               "args": asdict(cfg), "params": n_params,
               "sec_per_epoch": float(np.mean([h["train_seconds"] for h in history])),
               "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9},
              open(out / "metrics.json", "w"), indent=2)
    tracker.finish()
    print(f"[{out.name}] done: val_F1={val_f1:.3f} params={n_params / 1e6:.1f}M", flush=True)
    return out
