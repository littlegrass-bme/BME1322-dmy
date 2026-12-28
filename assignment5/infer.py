"""Standalone inference, contract checks, temperature scaling, and selective prediction (Part D).

IMPORTANT: This module MUST NOT import train.py. It reconstructs models purely from
checkpoint metadata stored inside best.pt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import build_model, count_params


def _resolve_npz(path: Optional[str | Path] = None) -> Path:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    here = Path(__file__).resolve().parent
    candidates.extend([
        Path("assignment5-data/dermamnist_28.npz"),
        Path("dermamnist_28.npz"),
        here / "assignment5-data" / "dermamnist_28.npz",
        here.parent / "assignment5-data" / "dermamnist_28.npz",
        here.parent / "BME1322-Assignment-5-2026F" / "assignment5-data" / "dermamnist_28.npz",
        here.parent.parent / "hw5" / "BME1322-Assignment-5-2026F" / "assignment5-data" / "dermamnist_28.npz",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Could not locate dermamnist_28.npz; tried {candidates}")


class EvalDataset(Dataset):
    """Deterministic evaluation dataset configured solely from checkpoint metadata."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, mean: Sequence[float], std: Sequence[float]):
        self.images = images
        self.labels = labels
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(tuple(mean), tuple(std)),
        ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.tf(Image.fromarray(self.images[idx])), int(self.labels[idx])


def _enforce_deterministic_fp32() -> None:
    """Disable TF32 and enforce deterministic cuDNN for strict batch-size invariance."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_checkpoint_model(
    ckpt_path: str | Path, device: Optional[torch.device] = None
) -> Tuple[nn.Module, dict[str, Any], torch.device]:
    """Rebuild model purely from best.pt metadata and put it in eval() mode."""
    _enforce_deterministic_fp32()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, device


def load_split_arrays(split: str, data_path: Optional[str | Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split!r}")
    npz_path = _resolve_npz(data_path)
    with np.load(npz_path) as d:
        x = d[f"{split}_images"].astype(np.uint8)
        y = d[f"{split}_labels"].ravel().astype(np.int64)
    return x, y


def compute_ece_and_bins(
    probs: np.ndarray, y: np.ndarray, bins: int = 15
) -> Tuple[float, list[dict[str, float]]]:
    """Compute ECE and per-bin statistics for 15 equal-width reliability bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    bin_rows: list[dict[str, float]] = []
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += float(mask.mean() * abs(acc_b - conf_b))
        else:
            acc_b = float("nan")
            conf_b = float("nan")
        bin_rows.append({
            "bin_lo": lo,
            "bin_hi": hi,
            "count": count,
            "acc": acc_b,
            "conf": conf_b,
        })
    return float(ece), bin_rows


def compute_eval_metrics(probs: np.ndarray, y: np.ndarray, classes: Sequence[str]) -> dict[str, Any]:
    labels = list(range(len(classes)))
    pred = probs.argmax(axis=1)
    bacc = float(balanced_accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro", labels=labels, zero_division=0))
    per_class_recall = recall_score(y, pred, average=None, labels=labels, zero_division=0)
    per_class_f1 = f1_score(y, pred, average=None, labels=labels, zero_division=0)
    per_class_precision = precision_score(y, pred, average=None, labels=labels, zero_division=0)
    ece_val, _ = compute_ece_and_bins(probs, y, bins=15)

    mel_idx = list(classes).index("mel")
    y_mel = (y == mel_idx).astype(np.int64)
    p_mel = probs[:, mel_idx]
    auc_mel = float(roc_auc_score(y_mel, p_mel)) if len(np.unique(y_mel)) == 2 else float("nan")
    auc_ovr = float(roc_auc_score(y, probs, multi_class="ovr", average="macro")) if len(np.unique(y)) == len(classes) else float("nan")

    def _bin_stats(yp: np.ndarray) -> dict[str, float]:
        tp = int(((y_mel == 1) & (yp == 1)).sum())
        fn = int(((y_mel == 1) & (yp == 0)).sum())
        tn = int(((y_mel == 0) & (yp == 0)).sum())
        fp = int(((y_mel == 0) & (yp == 1)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * sens / max(prec + sens, 1e-12)
        return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1}

    return {
        "acc": float((pred == y).mean()),
        "bacc": bacc,
        "macro_f1": macro_f1,
        "per_class_recall": [float(v) for v in per_class_recall],
        "per_class_f1": [float(v) for v in per_class_f1],
        "per_class_precision": [float(v) for v in per_class_precision],
        "auc_ovr": auc_ovr,
        "auc_mel": auc_mel,
        "mel_binary": {
            "auc": auc_mel,
            "argmax": _bin_stats((pred == mel_idx).astype(np.int64)),
            "thresholds": {f"{t:.1f}": _bin_stats((p_mel >= t).astype(np.int64)) for t in (0.5, 0.3, 0.2)},
        },
        "ece": ece_val,
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


@torch.no_grad()
def infer_logits_and_probs(
    model: nn.Module,
    images: np.ndarray,
    labels: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (logits, probs, labels, throughput_img_per_sec) in strict eval + no_grad mode."""
    model.eval()
    ds = EvalDataset(images, labels, mean=mean, std=std)
    if device.type == "cuda" and len(ds) > 0:
        warm_x = ds[0][0].unsqueeze(0).to(device)
        _ = model(warm_x)
        torch.cuda.synchronize()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits_list, probs_list, ys_list = [], [], []
    t0 = time.perf_counter()
    for x, y in loader:
        logits = model(x.to(device)).float()
        probs = F.softmax(logits, dim=1)
        logits_list.append(logits.cpu())
        probs_list.append(probs.cpu())
        ys_list.append(y)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-9)
    all_logits = torch.cat(logits_list).numpy()
    all_probs = torch.cat(probs_list).numpy()
    all_y = torch.cat(ys_list).numpy()
    throughput = float(len(all_y) / dt)
    return all_logits, all_probs, all_y, throughput


def write_predictions_csv(out_path: str | Path, probs: np.ndarray, classes: Sequence[str]) -> Path:
    """Write predictions CSV matching exact required schema from handout §4.6."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["index"] + [f"prob_{c}" for c in classes] + ["pred", "confidence"]
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(probs)):
            row = [i] + [f"{float(p):.8f}" for p in probs[i]] + [int(preds[i]), f"{float(confs[i]):.8f}"]
            writer.writerow(row)
    return out_path


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_ckpt_str(ckpt_path: str | Path) -> str:
    """Return portable POSIX path relative to BASE_DIR when inside the assignment folder."""
    p = Path(ckpt_path).resolve()
    try:
        return p.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(ckpt_path)


def run_inference(
    ckpt_path: str | Path,
    split: str = "test",
    out_csv: Optional[str | Path] = None,
    metrics_out: Optional[str | Path] = None,
    batch_size: int = 256,
    data_path: Optional[str | Path] = None,
    num_workers: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run standalone checkpoint inference and save CSV + metrics.json."""
    model, ckpt, device = load_checkpoint_model(ckpt_path)
    classes = list(ckpt["classes"])
    mean = ckpt["mean"]
    std = ckpt["std"]
    images, labels = load_split_arrays(split, data_path=data_path)

    logits, probs, y, throughput = infer_logits_and_probs(
        model, images, labels, mean=mean, std=std, device=device, batch_size=batch_size, num_workers=num_workers
    )
    metrics = compute_eval_metrics(probs, y, classes)
    max_row_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    metrics.update({
        "ckpt": _rel_ckpt_str(ckpt_path),
        "model": ckpt["model_name"],
        "seed": int(ckpt.get("seed", -1)),
        "params": int(ckpt.get("params", count_params(model))),
        "split": split,
        "batch_size": int(batch_size),
        "device": str(device),
        "throughput_img_per_sec": throughput,
        "max_row_sum_err": max_row_sum_err,
    })

    if out_csv is not None:
        write_predictions_csv(out_csv, probs, classes)
    if metrics_out is None and out_csv is not None:
        metrics_out = Path(out_csv).with_suffix(".metrics.json")
    if metrics_out is not None:
        mpath = Path(metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

    return logits, probs, y, metrics


def verify_inference_contract(
    ckpt_path: str | Path,
    split: str = "test",
    data_path: Optional[str | Path] = None,
    tmp_dir: str | Path = BASE_DIR / "runs" / "contract_check",
) -> dict[str, Any]:
    """Verify row-sum < 1e-5, batch-size invariance < 1e-6, and two-run MD5 equality."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(ckpt_path).parent.name}_{Path(ckpt_path).stem}".strip("_") or "ckpt"
    csv1 = tmp_dir / f"{stem}_run1.csv"
    csv2 = tmp_dir / f"{stem}_run2.csv"

    _, probs_256_a, _, met_a = run_inference(ckpt_path, split=split, out_csv=csv1, batch_size=256, data_path=data_path)
    _, probs_256_b, _, _ = run_inference(ckpt_path, split=split, out_csv=csv2, batch_size=256, data_path=data_path)
    _, probs_64, _, _ = run_inference(ckpt_path, split=split, out_csv=None, batch_size=64, data_path=data_path)

    row_sum_err = float(np.max(np.abs(probs_256_a.sum(axis=1) - 1.0)))
    batch_diff = float(np.max(np.abs(probs_256_a - probs_64)))
    run_diff = float(np.max(np.abs(probs_256_a - probs_256_b)))
    md5_1 = file_md5(csv1)
    md5_2 = file_md5(csv2)
    return {
        "ckpt": _rel_ckpt_str(ckpt_path),
        "model": met_a["model"],
        "seed": met_a["seed"],
        "device": met_a["device"],
        "throughput_img_per_sec": met_a["throughput_img_per_sec"],
        "max_row_sum_err": row_sum_err,
        "row_sum_pass": bool(row_sum_err < 1e-5),
        "max_batch_size_diff_64_vs_256": batch_diff,
        "batch_invariance_pass": bool(batch_diff < 1e-6),
        "max_repeat_diff": run_diff,
        "md5_run1": md5_1,
        "md5_run2": md5_2,
        "md5_equal": bool(md5_1 == md5_2),
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> Tuple[float, float, float]:
    """Fit a single positive scalar temperature T by minimizing NLL on the VALIDATION split only."""
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    y_t = torch.tensor(val_y, dtype=torch.long)
    nll_before = float(F.cross_entropy(logits_t, y_t).item())

    def nll_obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        return float(F.cross_entropy(logits_t / t, y_t).item())

    res = minimize_scalar(nll_obj, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    temp = float(np.exp(res.x))
    nll_after = float(res.fun)
    return temp, nll_before, nll_after


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = torch.tensor(logits, dtype=torch.float64) / float(temperature)
    return F.softmax(t, dim=1).numpy()


def compute_calibration_report(
    ckpt_path: str | Path, data_path: Optional[str | Path] = None
) -> dict[str, Any]:
    """Fit temperature scaling on val, then evaluate ECE/NLL/reliability bins on test."""
    val_logits, val_probs, val_y, _ = run_inference(ckpt_path, split="val", data_path=data_path)
    test_logits, test_probs, test_y, met = run_inference(ckpt_path, split="test", data_path=data_path)

    temp, val_nll_before, val_nll_after = fit_temperature(val_logits, val_y)
    test_probs_cal = apply_temperature(test_logits, temp)

    test_nll_before = float(F.cross_entropy(torch.tensor(test_logits, dtype=torch.float64), torch.tensor(test_y)).item())
    test_nll_after = float(
        F.cross_entropy(torch.tensor(test_logits, dtype=torch.float64) / temp, torch.tensor(test_y)).item()
    )

    ece_before, bins_before = compute_ece_and_bins(test_probs, test_y, bins=15)
    ece_after, bins_after = compute_ece_and_bins(test_probs_cal, test_y, bins=15)
    mean_conf_before = float(test_probs.max(axis=1).mean())
    mean_conf_after = float(test_probs_cal.max(axis=1).mean())
    acc = float((test_probs.argmax(axis=1) == test_y).mean())

    return {
        "model": met["model"],
        "seed": met["seed"],
        "temperature": temp,
        "test_acc": acc,
        "mean_conf_before": mean_conf_before,
        "mean_conf_after": mean_conf_after,
        "val_nll_before": val_nll_before,
        "val_nll_after": val_nll_after,
        "test_nll_before": test_nll_before,
        "test_nll_after": test_nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "bins_before": bins_before,
        "bins_after": bins_after,
        "probs_before": test_probs,
        "probs_after": test_probs_cal,
        "y": test_y,
    }


def compute_risk_coverage(probs: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Compute risk-coverage curve sorted by descending confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    errors = (pred != y).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    sorted_errors = errors[order]
    n = len(y)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = np.cumsum(sorted_errors) / np.arange(1, n + 1, dtype=np.float64)

    # Max coverage where cumulative error rate <= 10%.
    below_10 = np.where(risks <= 0.10)[0]
    max_cov_at_10pct = float(coverages[below_10[-1]]) if len(below_10) else 0.0
    # Error rate at 80% coverage.
    idx_80 = min(n - 1, max(0, int(round(0.80 * n)) - 1))
    err_at_80 = float(risks[idx_80])
    # Error rate at 50% coverage.
    idx_50 = min(n - 1, max(0, int(round(0.50 * n)) - 1))
    err_at_50 = float(risks[idx_50])
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    aurc = float(_trapz(risks, coverages))
    return {
        "coverages": coverages,
        "risks": risks,
        "max_cov_below_10pct_err": max_cov_at_10pct,
        "err_at_80pct_cov": err_at_80,
        "err_at_50pct_cov": err_at_50,
        "err_at_100pct_cov": float(risks[-1]),
        "aurc": aurc,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone inference from a saved best.pt checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", required=True, help="Output CSV path.")
    ap.add_argument("--metrics-out", default=None, help="Output metrics JSON path.")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--data", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    _, _, _, metrics = run_inference(
        ckpt_path=args.ckpt,
        split=args.split,
        out_csv=args.out,
        metrics_out=args.metrics_out,
        batch_size=args.batch_size,
        data_path=args.data,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
