"""Training of the head on synthetic defects.

Model selection (which epoch to keep, early stopping) uses only the synthetic validation
split, never the MAD test set (docs/DATA_CONTRACT.md §5). The run is resumable: after a
Colab disconnection, calling ``fit`` again with the same output folder continues from
the last finished epoch.
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from common import io
from detector.model import Detector, build_backbone, count_parameters


@dataclass
class TrainConfig:
    mode: str = "two"                 # "single" | "two"
    backbone: str = "effnet_b4"
    width: int = 32
    hidden: int = 64
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    dice_weight: float = 1.0
    patience: int = 8                 # early stopping on the validation score
    num_workers: int = 2
    amp: bool = True
    seed: int = 0
    data: dict = field(default_factory=dict)   # how the training data was built (for meta.json)


# ------------------------------------------------------------------ loss ----

def focal_loss(logits, target, gamma=2.0):
    """Sigmoid focal loss (no alpha), mean over pixels."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def dice_loss(logits, target, eps=1.0):
    """Soft Dice over the whole batch (well defined when some images have no defect)."""
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return 1 - (2 * inter + eps) / (p.sum() + target.sum() + eps)


def segmentation_loss(logits, target, cfg: TrainConfig):
    return focal_loss(logits, target, cfg.focal_gamma) + cfg.dice_weight * dice_loss(logits, target)


# ------------------------------------------------------------- evaluate ----

@torch.no_grad()
def predict_batches(model: Detector, loader, device, amp=True):
    """Yield, batch by batch, sigmoid maps (B, H, W) float32, masks (B, H, W) bool,
    defect types, ids."""
    model.eval()
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True) if model.mode == "two" else None
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(image, ref)
        yield (torch.sigmoid(logits.float())[:, 0].cpu().numpy(), batch["mask"][:, 0].numpy() > 0.5,
               list(batch["defect_type"]), list(batch["id"]))


def predict(model: Detector, loader, device, amp=True):
    """Sigmoid maps (N, H, W) float32, masks (N, H, W) bool, defect types, ids."""
    maps, masks, types, ids = [], [], [], []
    for m, k, t, i in predict_batches(model, loader, device, amp):
        maps.append(m)
        masks.append(k)
        types.extend(t)
        ids.extend(i)
    return np.concatenate(maps), np.concatenate(masks), types, ids


def pixel_metrics(pos, neg):
    """Exact pixel AUROC and average precision, the same values as sklearn's
    roc_auc_score and average_precision_score (ties included).

    pos, neg: scores of the defect and of the normal pixels. sklearn sorts every pixel
    together with an int64 index, several times the size of the maps in RAM (the 3-object
    validation of Q4, 224M pixels, does not fit in Colab). Here only the normal scores are
    sorted, in place, and each defect score is placed among them by binary search.
    """
    neg.sort()
    n_pos, n_neg = len(pos), len(neg)
    below = np.searchsorted(neg, pos, side="left")              # normals strictly lower
    ties = np.searchsorted(neg, pos, side="right") - below
    auroc = float((below.sum() + 0.5 * ties.sum()) / (n_pos * n_neg))
    # AP = sum over thresholds t (high to low) of (recall step) * precision(t); recall
    # only moves at the distinct defect scores u, where tp = #pos >= u, fp = #neg >= u.
    u, counts = np.unique(pos, return_counts=True)
    tp = n_pos - np.cumsum(counts) + counts
    fp = n_neg - np.searchsorted(neg, u, side="left")
    ap = float((counts / n_pos * tp / (tp + fp)).sum())
    return auroc, ap


def validation_metrics(maps, masks, types):
    """Metrics on the synthetic validation split, used only for model selection.

    Same post-processing as common.eval (Gaussian sigma 4, image score = max), plus the
    pixel average precision, which is more informative than the AUROC for tiny defects.
    """
    return _validation_from_batches(
        (maps[i:i + 64], masks[i:i + 64], types[i:i + 64]) for i in range(0, len(maps), 64))


def _validation_from_batches(batches, n_pixels=None):
    """validation_metrics on (maps, masks, types) chunks, without keeping the maps.

    The smoothing and the image score are per map, so chunks give the same result. Only
    the smoothed scores of the normal pixels are kept (one float32 each, preallocated
    when n_pixels is given): the 3-object validation of Q4 (224M pixels) fits in Colab RAM.
    """
    from common.eval import image_scores, postprocess
    labels, scores, pos, neg, i_neg = [], [], [], None, 0
    for maps, masks, types in batches:
        s = postprocess(maps)
        labels.extend(t != "good" for t in types)
        scores.append(image_scores(s))
        pos.append(s[masks])
        n = s[~masks]
        if neg is None or i_neg + len(n) > len(neg):
            grown = np.empty(max(n_pixels or 0, 2 * (i_neg + len(n))), np.float32)
            if neg is not None:
                grown[:i_neg] = neg[:i_neg]
            neg = grown
        neg[i_neg:i_neg + len(n)] = n
        i_neg += len(n)
    labels, pos = np.array(labels, dtype=int), np.concatenate(pos) if pos else np.empty(0, np.float32)
    neg = neg[:i_neg] if neg is not None else np.empty(0, np.float32)
    out = {}
    if 0 < labels.sum() < len(labels):
        out["image_auroc"] = float(roc_auc_score(labels, np.concatenate(scores)))
    if len(pos) and len(neg):
        out["pixel_auroc"], out["pixel_ap"] = pixel_metrics(pos, neg)
    keys = [k for k in ("image_auroc", "pixel_auroc", "pixel_ap") if k in out]
    out["score"] = float(np.mean([out[k] for k in keys])) if keys else 0.0
    return out


# ----------------------------------------------------------------- train ----

def build_model(cfg: TrainConfig, device) -> Detector:
    return Detector(cfg.mode, build_backbone(cfg.backbone), cfg.width, cfg.hidden).to(device)


def load_model(out_dir, device=None, which="checkpoint.pt"):
    """Rebuild a trained detector from <out_dir>/checkpoint.pt (best epoch on validation)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(out_dir) / which, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    model = build_model(cfg, device)
    model.head.load_state_dict(ckpt["head"])
    model.eval()
    return model, cfg


def _loader(ds, cfg, shuffle):
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=shuffle and len(ds) > cfg.batch_size)


def fit(cfg: TrainConfig, train_ds, val_ds, out_dir, device=None, log=print):
    """Train the head; keep the epoch with the best validation score in checkpoint.pt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (out_dir / "done.json").is_file():
        log(f"{out_dir.name}: already trained, skipping")
        return json.loads((out_dir / "done.json").read_text())

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg, device)
    opt = torch.optim.AdamW(model.head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    history, best, start = [], {"score": -1.0, "epoch": -1}, 0

    last = out_dir / "last.pt"
    if last.is_file():                                  # resume after a disconnection
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        history, best, start = state["history"], state["best"], state["epoch"] + 1
        log(f"{out_dir.name}: resuming from epoch {start}")
    else:
        io.write_meta(out_dir, config=asdict(cfg), trainable_parameters=count_parameters(model.head),
                      n_train=len(train_ds), n_validation=len(val_ds))

    val_loader = _loader(val_ds, cfg, shuffle=False)
    for epoch in range(start, cfg.epochs):
        if hasattr(train_ds, "epoch"):
            train_ds.epoch = epoch + 1                  # fresh 2D placeholder defects
        model.train()
        t0, losses = time.time(), []
        for batch in _loader(train_ds, cfg, shuffle=True):
            image = batch["image"].to(device, non_blocking=True)
            ref = batch["ref"].to(device, non_blocking=True) if cfg.mode == "two" else None
            mask = batch["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                logits = model(image, ref)
            loss = segmentation_loss(logits.float(), mask, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        val = _validation_from_batches(
            ((m, k, t) for m, k, t, _ in predict_batches(model, val_loader, device, cfg.amp)),
            n_pixels=len(val_ds) * io.EVAL_SIZE ** 2)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0, 1),
               **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        if val["score"] > best["score"]:
            best = {"score": val["score"], "epoch": epoch, **val}
            torch.save({"head": model.head_state(), "config": asdict(cfg), "epoch": epoch,
                        "validation": val}, out_dir / "checkpoint.pt")
        log(f"{out_dir.name} ep {epoch:2d} loss {row['train_loss']:.4f} "
            + " ".join(f"{k} {v:.3f}" for k, v in val.items()) + f" ({row['seconds']}s)")
        torch.save({"head": model.head_state(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(), "epoch": epoch,
                    "history": history, "best": best}, last)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if epoch - best["epoch"] >= cfg.patience:
            log(f"{out_dir.name}: early stop, best epoch {best['epoch']}")
            break

    summary = {"best": best, "epochs_run": len(history)}
    (out_dir / "done.json").write_text(json.dumps(summary, indent=2))
    last.unlink(missing_ok=True)                         # keep only the selected head on Drive
    return summary
