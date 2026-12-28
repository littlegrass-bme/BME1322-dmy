"""Training script for BME1322 Assignment 5 (Parts A/B/C and ablation support).

Protocol matches handout §2.3 / baselines.py strictly:
- AdamW(lr=1e-3, weight_decay=0.05)
- 3-epoch linear warmup + cosine decay to 0, updated per step
- CrossEntropyLoss(label_smoothing=0.1)
- batch_size=128, epochs=40, num_workers=4
- Best checkpoint selected by validation macro-F1
- AMP enabled only on CUDA
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import math
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data import (
    CLASSES,
    MEAN,
    STD,
    build_loaders,
    get_nested_subset_indices,
    load_arrays,
    set_seed,
)
from models import build_model, count_params


def compute_ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (same edge rule as baselines.py)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece_val = 0.0
    for i in range(bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece_val += float(mask.mean() * abs(correct[mask].mean() - conf[mask].mean()))
    return float(ece_val)


def compute_mel_binary_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Derived binary task: melanoma (class 4) vs rest from 7-class probabilities."""
    y_bin = (y == 4).astype(np.int64)
    p_mel = probs[:, 4]
    out: dict[str, Any] = {
        "auc": float(roc_auc_score(y_bin, p_mel)),
        "thresholds": {},
    }
    pred_argmax = (probs.argmax(axis=1) == 4).astype(np.int64)
    out["argmax"] = _binary_stats(y_bin, pred_argmax)
    for thr in (0.5, 0.3, 0.2):
        pred_bin = (p_mel >= thr).astype(np.int64)
        out["thresholds"][f"{thr:.1f}"] = _binary_stats(y_bin, pred_bin)
    return out


def _binary_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "f1": float(f1),
    }


def compute_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute all required metrics, explicitly separating recall and F1 (Errata #1)."""
    labels = list(range(len(CLASSES)))
    pred = probs.argmax(axis=1)
    bacc = float(balanced_accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro", labels=labels, zero_division=0))
    per_class_recall = recall_score(y, pred, average=None, labels=labels, zero_division=0)
    per_class_f1 = f1_score(y, pred, average=None, labels=labels, zero_division=0)
    per_class_precision = precision_score(y, pred, average=None, labels=labels, zero_division=0)

    # Sanity checks directly enforcing Errata #1 invariants.
    assert abs(float(np.mean(per_class_recall)) - bacc) < 1e-6, (
        f"Mean per-class recall ({np.mean(per_class_recall):.6f}) != balanced_accuracy ({bacc:.6f})"
    )
    assert abs(float(np.mean(per_class_f1)) - macro_f1) < 1e-6, (
        f"Mean per-class F1 ({np.mean(per_class_f1):.6f}) != macro_f1 ({macro_f1:.6f})"
    )

    auc_ovr = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    mel_binary = compute_mel_binary_metrics(probs, y)
    return {
        "acc": float((pred == y).mean()),
        "bacc": bacc,
        "macro_f1": macro_f1,
        "per_class_recall": [float(v) for v in per_class_recall],
        "per_class_f1": [float(v) for v in per_class_f1],
        "per_class_precision": [float(v) for v in per_class_precision],
        "auc_ovr": auc_ovr,
        "auc_mel": mel_binary["auc"],
        "mel_binary": mel_binary,
        "ece": compute_ece(probs, y, bins=15),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


@torch.no_grad()
def predict_loader(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run eval-mode inference over a DataLoader and return (probs, labels)."""
    model.eval()
    probs_list, ys_list = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs_list.append(F.softmax(logits.float(), dim=1).cpu())
        ys_list.append(y)
    return torch.cat(probs_list).numpy(), torch.cat(ys_list).numpy()


def _get_peak_memory_mb(device: torch.device, tracemalloc_started: bool) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    if tracemalloc_started:
        _, peak = tracemalloc.get_traced_memory()
        return float(peak / (1024 ** 2))
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))
    except Exception:
        return -1.0


def run_training(
    model_name: str,
    seed: int = 0,
    epochs: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    label_smoothing: float = 0.1,
    warmup_epochs: int = 3,
    num_workers: int = 4,
    data_path: Optional[str] = None,
    run_dir: Optional[str | Path] = None,
    hidden: int = 256,
    freeze_pos_embed: bool = False,
    mask_mode: Optional[str] = None,
    subset_frac: float = 1.0,
    subset_seed: int = 0,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute one full training run and persist best.pt, log.csv, and metrics.json."""
    if model_name in ("mlp", "cnn") and batch_size < 2:
        raise ValueError("BatchNorm models (mlp, cnn) require batch_size >= 2 during training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    arrays = load_arrays(data_path)
    subset_indices = None
    if subset_frac < 1.0:
        subset_indices = get_nested_subset_indices(len(arrays["train_y"]), subset_frac, seed=subset_seed)

    tr_loader, va_loader, te_loader = build_loaders(
        arrays,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        subset_indices=subset_indices,
        mask_mode=mask_mode,
        pin_memory=True,
        mean=MEAN,
        std=STD,
    )

    model_kwargs: dict[str, Any] = {"num_classes": len(CLASSES)}
    if model_name == "mlp":
        model_kwargs["hidden"] = hidden
    elif model_name == "vit" and freeze_pos_embed:
        model_kwargs["freeze_pos_embed"] = True

    model = build_model(model_name, **model_kwargs).to(device)
    n_param = count_params(model)

    if run_dir is None:
        run_dir = BASE_DIR / "runs" / f"{model_name}_s{seed}"
    else:
        run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(len(tr_loader) * epochs, 1)
    warmup_steps = len(tr_loader) * warmup_epochs

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        tm_started = False
    else:
        tm_started = False
        try:
            tracemalloc.start()
            tm_started = True
        except Exception:
            tm_started = False

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_val_metrics: dict[str, Any] = {}
    epoch_times: list[float] = []
    log_rows: list[dict[str, Any]] = []

    print(
        f"[TRAIN] run={run_dir.name} model={model_name} kwargs={model_kwargs} "
        f"params={n_param} ({n_param/1e6:.3f}M) seed={seed} subset={subset_frac} "
        f"mask={mask_mode} lr={lr} nw={num_workers} device={device}",
        flush=True,
    )

    t_start = time.time()
    try:
        for ep in range(epochs):
            ep_t0 = time.time()
            model.train()
            running_loss = 0.0
            n_samples = 0
            for x, y in tr_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
                with amp_ctx:
                    logits = model(x)
                    loss = crit(logits, y)
                if scaler is not None:
                    old_scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        sched.step()
                else:
                    loss.backward()
                    opt.step()
                    sched.step()
                running_loss += float(loss.item()) * y.size(0)
                n_samples += int(y.size(0))

            train_loss = running_loss / max(n_samples, 1)
            vp, vy = predict_loader(model, va_loader, device)
            v_pred = vp.argmax(axis=1)
            val_acc = float((v_pred == vy).mean())
            val_f1 = float(f1_score(vy, v_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0))
            cur_lr = float(opt.param_groups[0]["lr"])
            ep_sec = time.time() - ep_t0
            epoch_times.append(ep_sec)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = ep + 1
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                best_val_metrics = compute_metrics(vp, vy)

            log_rows.append({
                "epoch": ep + 1,
                "train_loss": f"{train_loss:.6f}",
                "val_acc": f"{val_acc:.6f}",
                "val_macro_f1": f"{val_f1:.6f}",
                "lr": f"{cur_lr:.8e}",
                "seconds": f"{ep_sec:.3f}",
            })
            if not quiet and ((ep + 1) % 5 == 0 or ep == 0 or ep + 1 == epochs):
                print(
                    f"  ep {ep+1:02d}/{epochs}  loss={train_loss:.4f}  "
                    f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  "
                    f"lr={cur_lr:.2e}  ({time.time()-t_start:.1f}s)",
                    flush=True,
                )

        total_seconds = time.time() - t_start
        avg_epoch_seconds = float(np.mean(epoch_times))
        peak_py_mem_mb = _get_peak_memory_mb(device, tm_started)
    finally:
        if tm_started:
            tracemalloc.stop()

    rss_mb = -1.0
    try:
        import psutil
        rss_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))
    except Exception:
        pass

    # Save log.csv with exact required columns.
    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"]
        )
        writer.writeheader()
        writer.writerows(log_rows)

    # Restore best checkpoint and evaluate on test set.
    assert best_state is not None
    model.load_state_dict(best_state)
    tp, ty = predict_loader(model, te_loader, device)
    test_metrics = compute_metrics(tp, ty)

    ckpt_path = run_dir / "best.pt"
    ckpt = {
        "state_dict": best_state,
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "classes": list(CLASSES),
        "mean": list(MEAN),
        "std": list(STD),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "params": int(n_param),
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "label_smoothing": float(label_smoothing),
        "warmup_epochs": int(warmup_epochs),
        "num_workers": int(num_workers),
        "subset_frac": float(subset_frac),
        "mask_mode": mask_mode or "none",
        "train_seconds": float(total_seconds),
        "avg_epoch_seconds": float(avg_epoch_seconds),
        "peak_mem_mb": float(peak_py_mem_mb),
        "rss_mem_mb": float(rss_mb),
        "device": str(device),
        "amp": bool(use_amp),
    }
    torch.save(ckpt, ckpt_path)

    result = {
        "run_name": run_dir.name,
        "model": model_name,
        "model_kwargs": model_kwargs,
        "seed": int(seed),
        "params": int(n_param),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "subset_frac": float(subset_frac),
        "train_size": int(len(subset_indices) if subset_indices is not None else len(arrays["train_y"])),
        "mask_mode": mask_mode or "none",
        "lr": float(lr),
        "epochs": int(epochs),
        "num_workers": int(num_workers),
        "device": str(device),
        "amp": bool(use_amp),
        "seconds": float(total_seconds),
        "avg_epoch_seconds": float(avg_epoch_seconds),
        "peak_mem_mb": float(peak_py_mem_mb),
        "rss_mem_mb": float(rss_mb),
        "val_metrics": best_val_metrics,
        **test_metrics,
    }
    metrics_path = run_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE] {run_dir.name}: best_ep={best_epoch} val_f1={best_val_f1:.4f} | "
        f"test acc={test_metrics['acc']:.4f} bacc={test_metrics['bacc']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f} auc_ovr={test_metrics['auc_ovr']:.4f} "
        f"auc_mel={test_metrics['auc_mel']:.4f} ece={test_metrics['ece']:.4f} | "
        f"{total_seconds:.1f}s ({avg_epoch_seconds:.2f}s/ep)",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train MLP/CNN/ViT on DermaMNIST.")
    ap.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--freeze-pos-embed", action="store_true")
    ap.add_argument("--mask-mode", choices=["none", "border_only", "center_only"], default="none")
    ap.add_argument("--subset-frac", type=float, default=1.0)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--data", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    mask_mode = None if args.mask_mode == "none" else args.mask_mode
    run_training(
        model_name=args.model,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_path=args.data,
        run_dir=args.run_dir,
        hidden=args.hidden,
        freeze_pos_embed=args.freeze_pos_embed,
        mask_mode=mask_mode,
        subset_frac=args.subset_frac,
        subset_seed=args.subset_seed,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
