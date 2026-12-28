"""Orchestrator for BME1322 Assignment 5: end-to-end reproduction & report assets.

Supports:
  python main.py --stage all      # Full reproduction (EDA + train + ablations + infer + explain + figures)
  python main.py --stage infer    # Re-run inference, contracts, calibration, attribution & all figures from best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ablations import run_all_ablations
from data import (
    CLASSES,
    CLASS_NAMES_ZH,
    load_arrays,
    resolve_baseline_scores_path,
)
from explain import generate_all_attributions, plot_pos_embed_rollout_comparison
from infer import (
    compute_calibration_report,
    compute_risk_coverage,
    run_inference,
    verify_inference_contract,
)
from train import run_training


def _cfg_mpl() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "WenQuanYi Micro Hei", "PingFang SC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#E5E5E5"
    plt.rcParams["grid.linewidth"] = 0.7


# Nature 2026 5-color palette: teal, purple, soft blue, blush pink, neutral gray.
NATURE_TEAL = "#018C94"
NATURE_PURPLE = "#764D9C"
NATURE_BLUE = "#89B2F4"
NATURE_PINK = "#EBB9BC"
NATURE_PINK_LINE = "#B86B73"
NATURE_GRAY = "#7F7F7F"
NATURE_MLP_BAR = "#C4C9CE"
NATURE_TEAL_CMAP = LinearSegmentedColormap.from_list(
    "nature_teal", ["#FFFFFF", "#E3F2F3", "#7CC3C9", "#018C94", "#003438"]
)

MODEL_COLORS = {"mlp": NATURE_GRAY, "cnn": NATURE_TEAL, "vit": NATURE_PURPLE}
MODEL_LABELS = {"mlp": "MLP (0.671M)", "cnn": "CNN (0.647M)", "vit": "ViT (0.544M)"}


def plot_eda(data_path: Optional[str], figures_dir: Path) -> dict[str, Any]:
    """Generate class distribution bar chart and 3-samples-per-class grid."""
    _cfg_mpl()
    arrays = load_arrays(data_path)
    figures_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for sp in ("train", "val", "test"):
        y = arrays[f"{sp}_y"]
        counts[sp] = [int((y == c).sum()) for c in range(len(CLASSES))]

    # 1. Class distribution (log-scale bar chart)
    x = np.arange(len(CLASSES))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8.8, 4.6), constrained_layout=True)
    b1 = ax.bar(x - w, counts["train"], width=w, label="训练集 (7007)", color=NATURE_TEAL, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x, counts["val"], width=w, label="验证集 (1003)", color=NATURE_PURPLE, edgecolor="white", linewidth=0.6)
    b3 = ax.bar(x + w, counts["test"], width=w, label="测试集 (2005)", color=NATURE_BLUE, edgecolor="white", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(5, 11000)
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h * 1.12, f"{int(h)}", ha="center", va="bottom", fontsize=7.5, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{CLASS_NAMES_ZH[c]}" for c in CLASSES], fontsize=9)
    ax.set_ylabel("样本数量（对数坐标）", fontsize=10)
    ax.set_title("DermaMNIST 官方划分各类别样本分布（对数坐标）", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    ax.grid(axis="y", which="major", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(figures_dir / "eda_class_dist.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. 3 samples per class (transposed: 3 rows x 7 cols, from training set)
    rng = np.random.RandomState(42)
    tx, ty = arrays["train_x"], arrays["train_y"]
    fig, axes = plt.subplots(3, len(CLASSES), figsize=(11.2, 5.0), constrained_layout=True)
    for col, c in enumerate(CLASSES):
        idxs = np.where(ty == col)[0]
        picked = rng.choice(idxs, size=3, replace=False)
        for row, idx in enumerate(picked):
            axes[row, col].imshow(tx[idx])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(f"{c}\n{CLASS_NAMES_ZH[c]} ({len(idxs)})", fontsize=9, fontweight="bold")
            axes[row, col].set_xlabel(f"train[{int(idx)}]", fontsize=7, color="#555555")
            if col == 0:
                axes[row, col].set_ylabel(f"样本 {row + 1}", fontsize=9, rotation=0, ha="right", va="center", labelpad=10)
    fig.suptitle("DermaMNIST 各类别 28×28 原始样图（每类 3 张，取自训练集）", fontsize=11, fontweight="bold")
    fig.savefig(figures_dir / "eda_samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    total_per_class = [counts["train"][i] + counts["val"][i] + counts["test"][i] for i in range(len(CLASSES))]
    total = sum(total_per_class)
    return {
        "counts": counts,
        "total_per_class": {CLASSES[i]: total_per_class[i] for i in range(len(CLASSES))},
        "total_pct": {CLASSES[i]: float(total_per_class[i] / total) for i in range(len(CLASSES))},
        "imbalance_ratio_nv_to_df": float(total_per_class[5] / total_per_class[3]),
        "majority_baseline": {
            "acc": float(counts["test"][5] / sum(counts["test"])),
            "bacc": float(1.0 / len(CLASSES)),
            "macro_f1": float((2 * (counts["test"][5] / sum(counts["test"])) / (1 + counts["test"][5] / sum(counts["test"]))) / len(CLASSES)),
            "auc_ovr": 0.5,
            "auc_mel": 0.5,
        },
    }


def _read_log_csv(path: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": [], "lr": [], "seconds": []}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in data:
                data[k].append(float(row[k]))
    return data


def plot_training_curves(runs_root: Path, figures_dir: Path) -> None:
    _cfg_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    plotted = False
    for m in ("mlp", "cnn", "vit"):
        losses, f1s, epochs = [], [], None
        for s in (0, 1, 2):
            lp = runs_root / f"{m}_s{s}" / "log.csv"
            if lp.is_file():
                d = _read_log_csv(lp)
                epochs = np.array(d["epoch"])
                losses.append(d["train_loss"])
                f1s.append(d["val_macro_f1"])
        if not losses:
            continue
        plotted = True
        la = np.asarray(losses)
        fa = np.asarray(f1s)
        c = MODEL_COLORS[m]
        lbl = MODEL_LABELS[m]
        axes[0].plot(epochs, la.mean(0), color=c, lw=2, label=lbl)
        axes[0].fill_between(epochs, la.mean(0) - la.std(0), la.mean(0) + la.std(0), color=c, alpha=0.16)
        axes[1].plot(epochs, fa.mean(0), color=c, lw=2, label=lbl)
        axes[1].fill_between(epochs, fa.mean(0) - fa.std(0), fa.mean(0) + fa.std(0), color=c, alpha=0.16)
    if not plotted:
        plt.close(fig)
        print("[SKIP] No log.csv files found; keeping existing train_curves.png.", flush=True)
        return
    axes[0].set_title("训练损失 (CrossEntropy, label_smoothing=0.1)", fontsize=10.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[1].set_title("验证集 macro-F1（3 种子均值 ± 标准差）", fontsize=10.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val macro-F1")
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
        ax.grid(linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("主实验训练曲线（40 Epochs，AdamW + 3ep Warmup + Cosine）", fontsize=11.5, fontweight="bold")
    fig.savefig(figures_dir / "train_curves.png", dpi=180)
    plt.close(fig)


def plot_confusion_and_recalls(main_infer: dict[str, dict[int, dict[str, Any]]], figures_dir: Path) -> None:
    _cfg_mpl()
    # 1. Confusion matrices (row-normalized + raw counts for seed 0).
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)
    for ax, m in zip(axes, ("mlp", "cnn", "vit")):
        cm = np.asarray(main_infer[m][0]["confusion"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(cm_norm, cmap=NATURE_TEAL_CMAP, vmin=0.0, vmax=1.0)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                val = int(cm[i, j])
                txt_color = "white" if cm_norm[i, j] > 0.45 else "#222222"
                ax.text(j, i, f"{val}", ha="center", va="center", fontsize=7.5, color=txt_color)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, fontsize=8, rotation=30)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("预测类别")
        if m == "mlp":
            ax.set_ylabel("真实类别")
        ax.set_title(f"{m.upper()} (seed 0)\nmacro-F1={main_infer[m][0]['macro_f1']:.3f}", fontsize=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("行归一化召回率", fontsize=9)
    fig.suptitle("测试集混淆矩阵（seed 0，格子数值为样本数，颜色为行归一化召回率）", fontsize=11.5, fontweight="bold")
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. True per-class recall vs per-class F1 (vertical 2x1, value labels, high-contrast error bars).
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.8), sharex=True, constrained_layout=True)
    x = np.arange(len(CLASSES))
    w = 0.26
    bar_colors = {"mlp": NATURE_MLP_BAR, "cnn": NATURE_TEAL, "vit": NATURE_PURPLE}
    bar_edges = {"mlp": "#8E949A", "cnn": "white", "vit": "white"}
    for idx_m, m in enumerate(("mlp", "cnn", "vit")):
        recs = np.asarray([main_infer[m][s]["per_class_recall"] for s in (0, 1, 2)])
        f1s = np.asarray([main_infer[m][s]["per_class_f1"] for s in (0, 1, 2)])
        offset = (idx_m - 1) * w
        for ax, mat in ((axes[0], recs), (axes[1], f1s)):
            means = mat.mean(0)
            stds = mat.std(0)
            pos = x + offset
            ax.bar(
                pos, means, width=w,
                color=bar_colors[m], edgecolor=bar_edges[m], linewidth=0.6,
                label=MODEL_LABELS[m], zorder=2,
            )
            # Crisp white halo + dark inner stroke so error bars stay readable on dark purple & teal.
            ax.errorbar(
                pos, means, yerr=stds, fmt="none", ecolor="white",
                elinewidth=2.6, capsize=3.2, capthick=2.2, zorder=4,
            )
            ax.errorbar(
                pos, means, yerr=stds, fmt="none", ecolor="#1A1A1A",
                elinewidth=1.2, capsize=2.8, capthick=1.1, zorder=5,
            )
            for xi, mu, sd in zip(pos, means, stds):
                ax.text(
                    xi, mu + sd + 0.016, f"{mu:.3f}",
                    ha="center", va="bottom", fontsize=7.2, color="#222222", zorder=6,
                )
    axes[0].set_title("逐类召回率 Recall（均值 = BAcc）", fontsize=10.5, fontweight="bold")
    axes[1].set_title("逐类 F1（均值 = macro-F1）", fontsize=10.5, fontweight="bold")
    cm0 = np.asarray(main_infer["cnn"][0]["confusion"])
    cls_n = [int(cm0[i].sum()) for i in range(len(CLASSES))]
    x_labels = [f"{c}\n(n={n})" for c, n in zip(CLASSES, cls_n)]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.2)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("测试集逐类召回率与 F1 对比（3 种子优化均值 ± 标准差，不含抽样误差）", fontsize=11.0, fontweight="bold")
    fig.savefig(figures_dir / "per_class_recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_mel_binary_heatmap(main_infer: dict[str, dict[int, dict[str, Any]]], figures_dir: Path) -> None:
    """Plot 1x3 melanoma binary metric heatmaps: Sensitivity, Specificity, and Binary F1."""
    _cfg_mpl()
    models = ["mlp", "cnn", "vit"]
    row_labels = ["MLP", "CNN", "ViT"]
    rules = [("argmax", None), ("p_mel ≥ 0.5", "0.5"), ("p_mel ≥ 0.3", "0.3"), ("p_mel ≥ 0.2", "0.2")]
    col_labels = [r[0] for r in rules]
    metrics_spec = [("敏感度 (Sensitivity)", "sensitivity"), ("特异度 (Specificity)", "specificity"), ("二分类 F1", "f1")]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.55), constrained_layout=True)
    im_ref = None
    for ax, (title, key) in zip(axes, metrics_spec):
        mat = np.zeros((len(models), len(rules)), dtype=np.float64)
        for i, m in enumerate(models):
            for j, (_, thr) in enumerate(rules):
                vals = []
                for s in (0, 1, 2):
                    mb = main_infer[m][s]["mel_binary"]
                    stats = mb["argmax"] if thr is None else mb["thresholds"][thr]
                    vals.append(stats[key])
                mat[i, j] = float(np.mean(vals))
        im_ref = ax.imshow(mat, cmap=NATURE_TEAL_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(models)):
            for j in range(len(rules)):
                v = mat[i, j]
                txt_color = "white" if v > 0.48 else "#222222"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.0, fontweight="medium", color=txt_color)
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels(col_labels, fontsize=9)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(row_labels if ax is axes[0] else [], fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
    if im_ref is not None:
        cb = fig.colorbar(im_ref, ax=axes, fraction=0.022, pad=0.02)
        cb.set_label("3 种子均值", fontsize=9)
    fig.suptitle("派生黑色素瘤二分类指标热力图（测试集 n_mel=223/2005, 11.1%；3 种子均值）", fontsize=11.0, fontweight="bold")
    fig.savefig(figures_dir / "mel_binary_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(cal_reports: dict[str, dict[str, Any]], figures_dir: Path) -> None:
    _cfg_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), constrained_layout=True)
    for ax, m in zip(axes, ("mlp", "cnn", "vit")):
        rep = cal_reports[m]
        confs_b = [b["conf"] for b in rep["bins_before"] if b["count"] > 0]
        accs_b = [b["acc"] for b in rep["bins_before"] if b["count"] > 0]
        confs_a = [b["conf"] for b in rep["bins_after"] if b["count"] > 0]
        accs_a = [b["acc"] for b in rep["bins_after"] if b["count"] > 0]
        ax.plot([0, 1], [0, 1], "--", color=NATURE_GRAY, lw=1.1, alpha=0.85, label="理想校准")
        ax.plot(confs_b, accs_b, "o-", color=NATURE_PURPLE, lw=1.7, ms=4.8,
                markeredgecolor="white", markeredgewidth=0.6,
                label=f"原始 (ECE={rep['ece_before']:.4f})")
        ax.plot(confs_a, accs_a, "s-", color=NATURE_TEAL, lw=1.7, ms=4.8,
                markeredgecolor="white", markeredgewidth=0.6,
                label=f"缩放 T={rep['temperature']:.2f} (ECE={rep['ece_after']:.4f})")
        ax.fill_between(
            confs_a, confs_a, accs_a, color=NATURE_PINK, alpha=0.22, label="校准残差"
        )
        for b in rep["bins_before"]:
            if 0 < b["count"] < 10:
                ax.annotate(
                    f"n={b['count']}", (b["conf"], b["acc"]),
                    textcoords="offset points", xytext=(-20, 2),
                    fontsize=7.2, color=NATURE_PURPLE, fontweight="medium",
                )
        for b in rep["bins_after"]:
            if 0 < b["count"] < 10:
                if b["acc"] > 0.85:
                    offset = (8, -4)
                elif b["acc"] < 0.05:
                    offset = (8, 4)
                else:
                    offset = (8, 4)
                ax.annotate(
                    f"n={b['count']}", (b["conf"], b["acc"]),
                    textcoords="offset points", xytext=offset,
                    fontsize=7.2, color=NATURE_TEAL, fontweight="medium",
                )
        ax.set_title(f"{m.upper()} (seed 0)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("分箱平均置信度")
        if m == "mlp":
            ax.set_ylabel("分箱实际准确率")
        ax.set_xlim(0.18, 1.02)
        ax.set_ylim(0.0, 1.04)
        ax.grid(linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("测试集 15-bin 可靠性图与温度缩放（T 仅在验证集拟合）", fontsize=11.5, fontweight="bold")
    fig.savefig(figures_dir / "calibration_reliability.png", dpi=180)
    plt.close(fig)


def plot_risk_coverage(rc_reports: dict[str, dict[str, Any]], figures_dir: Path) -> None:
    _cfg_mpl()
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    for m in ("mlp", "cnn", "vit"):
        rc = rc_reports[m]
        ax.plot(
            rc["coverages"], rc["risks"], color=MODEL_COLORS[m], lw=2.0,
            label=(
                f"{m.upper()} (cov@10%err={rc['max_cov_below_10pct_err']:.3f}, "
                f"err@80%={rc['err_at_80pct_cov']:.3f}, AURC={rc['aurc']:.3f})"
            ),
        )
    cnn_no_rank = rc_reports["cnn"]["err_at_100pct_cov"]
    ax.axhline(cnn_no_rank, color="#555555", linestyle="-.", lw=1.05, alpha=0.8, label=f"CNN 无排序基线 Risk={cnn_no_rank:.3f}")
    ax.axhspan(0.0, 0.10, color=NATURE_PINK, alpha=0.20, label="10% 错误率安全区")
    ax.axhline(0.10, color=NATURE_PINK_LINE, linestyle="--", lw=1.15, alpha=0.9, label="10% 错误率参考线")
    ax.axvline(0.80, color=NATURE_BLUE, linestyle=":", lw=1.35, alpha=0.95, label="80% 覆盖率参考线")
    ax.set_xlabel("覆盖率 Coverage（按置信度从高到低保留）", fontsize=10)
    ax.set_ylabel("选择性错误率 Risk (1 - Accuracy)", fontsize=10)
    ax.set_title("选择性预测风险—覆盖率曲线（seed 0，测试集；AURC 越低越好）", fontsize=11.0, fontweight="bold")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, 0.34)
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=8.3, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(figures_dir / "risk_coverage.png", dpi=180)
    plt.close(fig)


def plot_ablation_data_curve(
    data_curve: dict[str, dict[str, Any]],
    figures_dir: Path,
    main_infer: Optional[dict[str, dict[int, dict[str, Any]]]] = None,
) -> None:
    _cfg_mpl()
    fracs = [0.10, 0.25, 0.50, 1.00]
    tags = ["10pct", "25pct", "50pct", "100pct"]
    # Explicit per-point offsets so overlapping labels at 10% and 100% stay crisp.
    label_offsets = {
        "mlp": [(-14, 10), (0, -13), (0, 8), (-16, 12)],
        "cnn": [(0, 8), (0, 8), (0, 8), (-24, 12)],
        "vit": [(12, -13), (15, -12), (0, -13), (-2, -18)],
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    for m in ("mlp", "cnn", "vit"):
        ys = [data_curve[m][t]["macro_f1"] for t in tags]
        ax.plot([f * 100 for f in fracs], ys, "o-", color=MODEL_COLORS[m], lw=2.1, ms=6.8,
                markeredgecolor="white", markeredgewidth=0.9, label=MODEL_LABELS[m])
        for f, y, (dx, dy) in zip(fracs, ys, label_offsets[m]):
            ax.annotate(
                f"{y:.3f}", (f * 100, y), textcoords="offset points", xytext=(dx, dy),
                ha="center", fontsize=7.8, color=MODEL_COLORS[m], fontweight="medium",
            )
    if main_infer is not None:
        x_offsets = {"mlp": 102.0, "cnn": 102.8, "vit": 103.6}
        for m in ("mlp", "cnn", "vit"):
            vals = [main_infer[m][s]["macro_f1"] for s in (0, 1, 2)]
            mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=0))
            ax.errorbar(
                x_offsets[m], mu, yerr=sd, fmt="s", ms=4.0, color=MODEL_COLORS[m],
                elinewidth=1.4, capsize=2.8, alpha=0.85, zorder=5,
            )
    ax.set_xticks([10, 25, 50, 100])
    ax.set_xticklabels(["10%\n(701)", "25%\n(1752)", "50%\n(3504)", "100%\n(7007)"])
    ax.set_xlim(4, 108)
    ax.set_ylim(0.295, 0.615)
    ax.set_xlabel("训练集比例（括号内为嵌套子集样本数；右侧方块为 3 种子均值±标准差）", fontsize=9.3)
    ax.set_ylabel("测试集 macro-F1 (seed 0)", fontsize=10)
    ax.set_title("消融 1：嵌套数据量学习曲线（单种子探索，100% 处附 3 种子均值±标准差）", fontsize=10.5, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(figures_dir / "ablation_data_curve.png", dpi=180)
    plt.close(fig)


def plot_ablation_mask_probe(mask_probe: dict[str, dict[str, Any]], majority_acc: float, figures_dir: Path) -> None:
    _cfg_mpl()
    labels = ["完整图像\n(Full CNN)", "仅中心 20×20\n(Center-only)", "仅边框 4px\n(Border-only)"]
    keys = ["full", "center_only", "border_only"]
    accs = [mask_probe[k]["acc"] for k in keys]
    f1s = [mask_probe[k]["macro_f1"] for k in keys]
    aucs = [mask_probe[k]["auc_ovr"] for k in keys]

    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 4.5), constrained_layout=True)
    b1 = ax.bar(x - w, accs, width=w, color=NATURE_TEAL, edgecolor="white", linewidth=0.6, label="Accuracy")
    b2 = ax.bar(x, f1s, width=w, color=NATURE_PURPLE, edgecolor="white", linewidth=0.6, label="macro-F1")
    b3 = ax.bar(x + w, aucs, width=w, color=NATURE_BLUE, edgecolor="white", linewidth=0.6, label="AUC (OvR)")
    for bars in (b1, b2, b3):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.axhspan(0.0, 0.115, color=NATURE_PINK, alpha=0.18)
    ax.axhline(majority_acc, color=NATURE_GRAY, linestyle="--", lw=1.2, label=f"多数类基线 Acc ({majority_acc:.3f})")
    ax.axhline(0.115, color=NATURE_PINK_LINE, linestyle=":", lw=1.25, label="多数类基线 macro-F1 (0.115)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("测试集指标 (seed 0)", fontsize=10)
    ax.set_title("消融 3：CNN 输入掩码探针（测试期严格掩码，训练期含随机裁剪）", fontsize=11.0, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(figures_dir / "ablation_mask_probe.png", dpi=180)
    plt.close(fig)


def build_repro_comparison(main_infer: dict[str, dict[int, dict[str, Any]]], baseline_path: Path) -> dict[str, Any]:
    with open(baseline_path, "r", encoding="utf-8") as f:
        ref = json.load(f)
    out: dict[str, Any] = {}
    all_pass = True
    for m in ("mlp", "cnn", "vit"):
        rows = []
        for s in (0, 1, 2):
            mine = main_infer[m][s]
            r = ref[m]["seeds"][str(s)]
            d_f1 = mine["macro_f1"] - r["macro_f1"]
            d_acc = mine["acc"] - r["acc"]
            ok = abs(d_f1) <= 0.03 and abs(d_acc) <= 0.015
            all_pass = all_pass and ok
            rows.append({
                "seed": s,
                "my_macro_f1": mine["macro_f1"],
                "ref_macro_f1": r["macro_f1"],
                "delta_macro_f1": d_f1,
                "my_acc": mine["acc"],
                "ref_acc": r["acc"],
                "delta_acc": d_acc,
                "pass": bool(ok),
            })
        out[m] = {"rows": rows, "ref_mean": ref[m]["mean"], "ref_std": ref[m]["std"], "ref_per_class_f1_misnamed_recall": ref[m]["per_class_recall_mean"]}
    out["all_pass"] = bool(all_pass)
    return out


def summarize_main_models(main_infer: dict[str, dict[int, dict[str, Any]]], runs_root: Path) -> dict[str, Any]:
    keys = ["acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece"]
    summary: dict[str, Any] = {}
    for m in ("mlp", "cnn", "vit"):
        m_dict: dict[str, Any] = {"mean": {}, "std": {}, "seeds": {}}
        for k in keys:
            vals = [main_infer[m][s][k] for s in (0, 1, 2)]
            m_dict["mean"][k] = float(np.mean(vals))
            m_dict["std"][k] = float(np.std(vals, ddof=0))
        recs = np.asarray([main_infer[m][s]["per_class_recall"] for s in (0, 1, 2)])
        f1s = np.asarray([main_infer[m][s]["per_class_f1"] for s in (0, 1, 2)])
        m_dict["per_class_recall_mean"] = recs.mean(0).tolist()
        m_dict["per_class_recall_std"] = recs.std(0).tolist()
        m_dict["per_class_f1_mean"] = f1s.mean(0).tolist()
        m_dict["per_class_f1_std"] = f1s.std(0).tolist()
        # Runtime stats from train metrics.json.
        train_secs, ep_secs, peak_mems, rss_mems = [], [], [], []
        for s in (0, 1, 2):
            mp = runs_root / f"{m}_s{s}" / "metrics.json"
            if mp.is_file():
                tm = json.load(open(mp, "r", encoding="utf-8"))
                train_secs.append(tm.get("seconds", 0.0))
                ep_secs.append(tm.get("avg_epoch_seconds", 0.0))
                peak_mems.append(tm.get("peak_mem_mb", -1.0))
                rss_mems.append(tm.get("rss_mem_mb", -1.0))
                m_dict["params"] = tm.get("params")
                m_dict["seeds"][str(s)] = {
                    "best_epoch": tm.get("best_epoch"),
                    "best_val_macro_f1": tm.get("best_val_macro_f1"),
                    "seconds": tm.get("seconds"),
                    **{k: main_infer[m][s][k] for k in keys},
                    "mel_binary": main_infer[m][s]["mel_binary"],
                }
        m_dict["runtime"] = {
            "total_seconds_mean": float(np.mean(train_secs)) if train_secs else 0.0,
            "avg_epoch_seconds_mean": float(np.mean(ep_secs)) if ep_secs else 0.0,
            "peak_py_mem_mb_mean": float(np.mean(peak_mems)) if peak_mems else -1.0,
            "rss_mem_mb_mean": float(np.mean(rss_mems)) if rss_mems else -1.0,
        }
        summary[m] = m_dict
    return summary


def run_stage_infer_and_figures(
    runs_root: Path,
    preds_dir: Path,
    figures_dir: Path,
    data_path: Optional[str],
    summary_out: Optional[Path] = None,
) -> dict[str, Any]:
    preds_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    eda_summary = plot_eda(data_path, figures_dir)
    plot_training_curves(runs_root, figures_dir)

    main_infer: dict[str, dict[int, dict[str, Any]]] = {"mlp": {}, "cnn": {}, "vit": {}}
    s0_preds: dict[str, np.ndarray] = {}
    test_y_ref: Optional[np.ndarray] = None
    contracts: list[dict[str, Any]] = []
    cal_reports: dict[str, dict[str, Any]] = {}
    rc_reports: dict[str, dict[str, Any]] = {}

    for m in ("mlp", "cnn", "vit"):
        for s in (0, 1, 2):
            ckpt = runs_root / f"{m}_s{s}" / "best.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
            csv_out = preds_dir / f"{m}_s{s}.csv" if s == 0 else None
            met_out = preds_dir / f"{m}_s{s}.metrics.json"
            _, probs, y, met = run_inference(ckpt, split="test", out_csv=csv_out, metrics_out=met_out, data_path=data_path)
            main_infer[m][s] = met
            if s == 0:
                s0_preds[m] = probs.argmax(axis=1)
                test_y_ref = y
                contracts.append(verify_inference_contract(ckpt, split="test", data_path=data_path, tmp_dir=runs_root / "contract_check"))
                cal_reports[m] = compute_calibration_report(ckpt, data_path=data_path)
                rc_reports[m] = compute_risk_coverage(probs, y)

    plot_confusion_and_recalls(main_infer, figures_dir)
    plot_mel_binary_heatmap(main_infer, figures_dir)
    plot_calibration(cal_reports, figures_dir)
    plot_risk_coverage(rc_reports, figures_dir)

    repro = {"all_pass": None, "note": "baseline_scores.json not found; skipped comparison"}
    candidate_baseline = (Path(data_path).parent / "baseline_scores.json") if data_path else None
    try:
        baseline_path = resolve_baseline_scores_path(
            candidate_baseline if (candidate_baseline and candidate_baseline.is_file()) else None
        )
        repro = build_repro_comparison(main_infer, baseline_path)
    except FileNotFoundError as exc:
        print(f"[WARN] {exc}; skipping baseline reproduction comparison.", flush=True)
    main_summary = summarize_main_models(main_infer, runs_root)

    # Attribution figures + Grad-CAM self-checks.
    attr_summary = generate_all_attributions(
        runs_root / "cnn_s0" / "best.pt",
        runs_root / "vit_s0" / "best.pt",
        figures_dir=figures_dir,
        data_path=data_path,
    )

    # Ablations summary + plots (reuse saved metrics if present).
    abl_summary: dict[str, Any] = {}
    abl_path = runs_root / "ablations_summary.json"
    if abl_path.is_file():
        with open(abl_path, "r", encoding="utf-8") as f:
            abl_summary = json.load(f)
    if "data_curve" in abl_summary:
        plot_ablation_data_curve(abl_summary["data_curve"], figures_dir, main_infer=main_infer)
    if "mask_probe" in abl_summary:
        plot_ablation_mask_probe(abl_summary["mask_probe"], eda_summary["majority_baseline"]["acc"], figures_dir)

    pos_embed_vis = None
    nopos_ckpt = runs_root / "ablate_vit_nopos_s0" / "best.pt"
    if nopos_ckpt.is_file():
        # Pick 4 test images (first 4 from ViT attribution set) for rollout comparison.
        idxs = [e["index"] for e in attr_summary["vit_triplets"][:4]]
        pos_embed_vis = plot_pos_embed_rollout_comparison(
            runs_root / "vit_s0" / "best.pt",
            nopos_ckpt,
            indices=idxs,
            out_path=figures_dir / "ablation_pos_embed_rollout.png",
            data_path=data_path,
        )

    # Strip large numpy arrays before JSON serialization.
    cal_json = {
        m: {k: v for k, v in rep.items() if k not in ("probs_before", "probs_after", "y")}
        for m, rep in cal_reports.items()
    }
    rc_json = {
        m: {k: v for k, v in rep.items() if k not in ("coverages", "risks")}
        for m, rep in rc_reports.items()
    }
    # Compact ablation dict without huge val_metrics blobs.
    def _compact_run(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "val_metrics"}

    abl_compact: dict[str, Any] = {}
    if "mlp_wide" in abl_summary:
        abl_compact["mlp_wide"] = _compact_run(abl_summary["mlp_wide"])
    if "data_curve" in abl_summary:
        abl_compact["data_curve"] = {
            m: {t: _compact_run(v) for t, v in d.items()}
            for m, d in abl_summary["data_curve"].items()
        }
    if "vit_no_pos_embed" in abl_summary:
        abl_compact["vit_no_pos_embed"] = _compact_run(abl_summary["vit_no_pos_embed"])
    if "mask_probe" in abl_summary:
        abl_compact["mask_probe"] = {k: _compact_run(v) for k, v in abl_summary["mask_probe"].items()}

    # Extra melanoma miss breakdown for CNN seed 0 (and ViT seed 0).
    mel_miss = {}
    for m in ("mlp", "cnn", "vit"):
        cm = np.asarray(main_infer[m][0]["confusion"])
        row = cm[4]
        mel_miss[m] = {CLASSES[j]: int(row[j]) for j in range(len(CLASSES))}
        mel_miss[m]["total"] = int(row.sum())

    # Reproducible biostatistical checks (paired t, Welch t, 2000x bootstrap, Wilson 95% CI, malignant-to-benign miss, pi=1% PPV).
    from scipy import stats as _scipy_stats
    from sklearn.metrics import f1_score as _sk_f1

    cnn_f1_3 = [main_infer["cnn"][s]["macro_f1"] for s in (0, 1, 2)]
    vit_f1_3 = [main_infer["vit"][s]["macro_f1"] for s in (0, 1, 2)]
    t_rel, p_rel = _scipy_stats.ttest_rel(cnn_f1_3, vit_f1_3)
    t_ind, p_ind = _scipy_stats.ttest_ind(cnn_f1_3, vit_f1_3, equal_var=False)

    def _wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> list[float]:
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * float(np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        return [float(center - half), float(center + half)]

    boot_summary: dict[str, Any] = {}
    if test_y_ref is not None and "cnn" in s0_preds and "vit" in s0_preds:
        rng = np.random.default_rng(42)
        n_te = len(test_y_ref)
        lbls = list(range(len(CLASSES)))
        diffs = []
        cp, vp = s0_preds["cnn"], s0_preds["vit"]
        for _ in range(2000):
            idx = rng.integers(0, n_te, size=n_te)
            fc = _sk_f1(test_y_ref[idx], cp[idx], average="macro", labels=lbls, zero_division=0)
            fv = _sk_f1(test_y_ref[idx], vp[idx], average="macro", labels=lbls, zero_division=0)
            diffs.append(float(fc - fv))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot_summary = {
            "n_resamples": 2000,
            "seed": 42,
            "mean_diff": float(np.mean(diffs)),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
        }

    benign_idx = [CLASSES.index(c) for c in ("bkl", "df", "nv", "vasc")]
    mal_to_benign: dict[str, Any] = {}
    for m in ("cnn", "vit"):
        cm = np.asarray(main_infer[m][0]["confusion"])
        mal_to_benign[m] = {}
        for cls_name in ("akiec", "bcc"):
            ci = CLASSES.index(cls_name)
            miss = int(cm[ci, benign_idx].sum())
            tot = int(cm[ci].sum())
            mal_to_benign[m][cls_name] = {"benign_miss": miss, "total": tot, "rate": float(miss / max(tot, 1))}

    cnn_p02 = main_infer["cnn"][0]["mel_binary"]["thresholds"]["0.2"]
    sens02, fpr02 = float(cnn_p02["sensitivity"]), float(1.0 - cnn_p02["specificity"])
    pi_comm = 0.01
    r_ref_comm = pi_comm * sens02 + (1.0 - pi_comm) * fpr02
    ppv_comm = (pi_comm * sens02) / max(r_ref_comm, 1e-12)

    df_idx, vasc_idx = CLASSES.index("df"), CLASSES.index("vasc")
    df_rec_mean = float(np.mean([main_infer["cnn"][s]["per_class_recall"][df_idx] for s in (0, 1, 2)]))
    vasc_rec_mean = float(np.mean([main_infer["cnn"][s]["per_class_recall"][vasc_idx] for s in (0, 1, 2)]))
    cm_cnn0 = np.asarray(main_infer["cnn"][0]["confusion"])
    biostatistics = {
        "cnn_vs_vit_macro_f1_3seed": {
            "cnn_ddof0": float(np.std(cnn_f1_3, ddof=0)),
            "cnn_ddof1": float(np.std(cnn_f1_3, ddof=1)),
            "vit_ddof0": float(np.std(vit_f1_3, ddof=0)),
            "vit_ddof1": float(np.std(vit_f1_3, ddof=1)),
            "paired_t": float(t_rel),
            "paired_p": float(p_rel),
            "welch_t": float(t_ind),
            "welch_p": float(p_ind),
        },
        "cnn_vs_vit_macro_f1_s0_bootstrap_2000": boot_summary,
        "wilson_95ci": {
            "cnn_df_recall": {"mean": df_rec_mean, "n": int(cm_cnn0[df_idx].sum()), "ci95": _wilson_ci(df_rec_mean, int(cm_cnn0[df_idx].sum()))},
            "cnn_vasc_recall": {"mean": vasc_rec_mean, "n": int(cm_cnn0[vasc_idx].sum()), "ci95": _wilson_ci(vasc_rec_mean, int(cm_cnn0[vasc_idx].sum()))},
        },
        "malignant_to_benign_s0": mal_to_benign,
        "community_pi_1pct_cnn_s0_p02": {
            "pi": pi_comm,
            "sensitivity": sens02,
            "fpr": fpr02,
            "r_refer": float(r_ref_comm),
            "ppv": float(ppv_comm),
        },
    }

    full_summary = {
        "eda": eda_summary,
        "reproduction": repro,
        "main_models": main_summary,
        "biostatistics": biostatistics,
        "mel_confusion_row_s0": mel_miss,
        "inference_contracts": contracts,
        "calibration_s0": cal_json,
        "selective_prediction_s0": rc_json,
        "attribution": attr_summary,
        "ablations": abl_compact,
        "pos_embed_rollout_comparison": pos_embed_vis,
    }
    summary_path = summary_out if summary_out is not None else (runs_root.parent / "results_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    print(f"[SUMMARY] Saved {summary_path} | repro_all_pass={repro['all_pass']}", flush=True)
    return full_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="BME1322 Assignment 5 pipeline.")
    ap.add_argument("--stage", choices=["all", "eda", "train", "ablations", "infer"], default="all")
    ap.add_argument("--data", default=None)
    ap.add_argument("--runs-dir", default=str(BASE_DIR / "runs"))
    ap.add_argument("--preds-dir", default=str(BASE_DIR / "preds"))
    ap.add_argument("--figures-dir", default=str(BASE_DIR / "figures"))
    ap.add_argument("--summary-out", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    runs_root = Path(args.runs_dir)
    preds_dir = Path(args.preds_dir)
    figures_dir = Path(args.figures_dir)
    summary_out = Path(args.summary_out) if args.summary_out else None

    if args.stage in ("all", "eda"):
        plot_eda(args.data, figures_dir)

    if args.stage in ("all", "train"):
        for m in ("mlp", "cnn", "vit"):
            for s in (0, 1, 2):
                rd = runs_root / f"{m}_s{s}"
                if (rd / "best.pt").is_file() and (rd / "metrics.json").is_file():
                    print(f"[SKIP] {rd.name} already trained.", flush=True)
                    continue
                run_training(
                    model_name=m, seed=s, epochs=args.epochs,
                    num_workers=args.num_workers, data_path=args.data, run_dir=rd,
                )

    if args.stage in ("all", "ablations"):
        abl = run_all_ablations(runs_root=runs_root, data_path=args.data, num_workers=args.num_workers, epochs=args.epochs)
        runs_root.mkdir(parents=True, exist_ok=True)
        with open(runs_root / "ablations_summary.json", "w", encoding="utf-8") as f:
            json.dump(abl, f, indent=2, ensure_ascii=False)

    if args.stage in ("all", "infer"):
        run_stage_infer_and_figures(runs_root, preds_dir, figures_dir, args.data, summary_out=summary_out)


if __name__ == "__main__":
    main()
