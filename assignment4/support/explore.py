"""BME1322 Assignment 4: 数据探索图。

官方报告建议的第 2 节要求至少两张图：
1. 标签 `num` 五个等级的样本分布；
2. 某一临床特征与标签的关系。

这里只做这两张，不额外堆图。第二张选 `oldpeak`（运动诱发的 ST 段压低），
理由是它是负荷试验的核心缺血指标，且与 `num` 的关系在数据中真实存在，
不是为了迎合某个既定结论而挑的。303 个样本点会重叠，因此用抖动散点 + 箱线图 +
每级样本数标注，同时展示分布形状与离散程度。
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .utils import RANDOM_SEED, find_data_dir, load_dataset
from . import viz
from .utils import ensure_utf8_stdout

ensure_utf8_stdout()

viz.apply_style()

ASSIGNMENT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ASSIGNMENT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_label_distribution(y_reg: np.ndarray, save_path: Path) -> dict:
    """num 五个等级的样本数与占比。"""
    levels = np.arange(5)
    counts = np.array([(y_reg == v).sum() for v in levels])
    shares = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 3.8))
    # 用中性灰表示阴性 vs 蓝表示阳性，避免与"基线/调参"语义色冲突
    colors = [viz.COLOR_REFERENCE] + [viz.COLOR_BASELINE] * 4
    bars = ax.bar(levels, counts, color=colors, width=0.62)

    for b, c, s in zip(bars, counts, shares):
        ax.text(b.get_x() + b.get_width() / 2, c + 5, f"{c}\n({s:.1f}%)",
                ha="center", va="bottom", fontsize=8.5)

    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(facecolor=viz.COLOR_REFERENCE, label="num=0（无显著狭窄）"),
                       Patch(facecolor=viz.COLOR_BASELINE, label="num>0（有显著狭窄）")],
              loc="upper right", fontsize=8)

    ax.axhline(0, color=viz.COLOR_NEUTRAL, linewidth=0.8)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"num={v}" for v in levels])
    ax.set_xlabel("狭窄程度分级 num（0 = 狭窄 <50%；1–4 = ≥50% 且递增）")
    ax.set_ylabel("样本数（例）")
    ax.set_ylim(0, counts.max() * 1.22)

    positive = counts[1:].sum()
    ax.set_title(
        f"标签分布：n={counts.sum()}，num=0 占 {shares[0]:.1f}%，"
        f"num>0 合计 {positive} 例（{positive / counts.sum() * 100:.1f}%）",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)
    return {
        "counts": counts.tolist(),
        "shares_pct": [round(float(s), 2) for s in shares],
        "n_total": int(counts.sum()),
        "n_positive": int(positive),
        "positive_rate": float(positive / counts.sum()),
    }


def plot_feature_vs_label(X: np.ndarray, y_reg: np.ndarray, feature_names: list,
                          save_path: Path, feature: str = "oldpeak") -> dict:
    """某一连续临床特征在各 num 等级下的分布（抖动散点 + 箱线图）。"""
    j = feature_names.index(feature)
    values = X[:, j]
    levels = np.arange(5)
    rng = np.random.default_rng(RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 4.2))

    groups = [values[y_reg == v] for v in levels]
    # 箱体与散点共用同一单色系色阶（蓝色系，与 viz.COLOR_BASELINE 同族）：
    # num 是有序等级，用由浅到深的同色系同时编码等级与分布，
    # 不用跨色相的 viridis，避免读者把色相差异误读成类别差异。
    base = mcolors.to_rgb(viz.COLOR_BASELINE)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "a4_blue_ramp", [(1.0, 1.0, 1.0), base])
    shades = [cmap(t) for t in np.linspace(0.34, 0.95, len(levels))]

    bp = ax.boxplot(groups, positions=levels, widths=0.5, patch_artist=True,
                    showfliers=False, zorder=2)
    for patch, c in zip(bp["boxes"], shades):
        patch.set(facecolor=c, edgecolor=viz.COLOR_NEUTRAL, alpha=0.55,
                  linewidth=0.9)
    for line, c in zip(bp["medians"], shades):
        # 中位线用同色系的深色描边，保证在浅色箱体上仍可辨认
        line.set(color=viz.COLOR_NEUTRAL, linewidth=1.8, zorder=4)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set(color=viz.COLOR_REFERENCE, linewidth=1.0)

    for v, c in zip(levels, shades):
        g = values[y_reg == v]
        xj = v + rng.uniform(-0.19, 0.19, size=len(g))
        ax.scatter(xj, g, s=13, alpha=0.68, color=c,
                   edgecolor=viz.COLOR_NEUTRAL, linewidth=0.25, zorder=3)
        ax.text(v, np.nanmax(values) + 0.35,
                f"n={len(g)}", ha="center", fontsize=8, color=viz.COLOR_NEUTRAL)

    ax.set_xticks(levels)
    ax.set_xticklabels([f"num={v}" for v in levels])
    ax.set_xlabel("狭窄程度分级 num")
    ax.set_ylabel(f"{feature}（运动诱发 ST 段压低，mm）")
    ax.set_ylim(-0.4, np.nanmax(values) + 0.9)

    medians = [float(np.median(g)) if len(g) else float("nan") for g in groups]
    ax.set_title(
        f"oldpeak 与狭窄程度分级的关系（各等级中位数 "
        f"{'/'.join(f'{m:.2f}' for m in medians)} mm）",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)
    return {
        "feature": feature,
        "median_by_level": medians,
        "n_by_level": [int((y_reg == v).sum()) for v in levels],
    }


def run_data_exploration(data_dir: str = None) -> dict:
    """生成两张数据探索图并返回统计量。"""
    data_path = find_data_dir(data_dir)
    X, y_cls, y_reg, feature_names = load_dataset(str(data_path))

    print("\n" + "=" * 78)
    print(">>> 数据探索")
    print("=" * 78)

    label_stats = plot_label_distribution(y_reg, FIG_DIR / "data_label_distribution.png")
    print(f"  标签分布: {label_stats['counts']}（num>0 占 {label_stats['positive_rate']:.4f}）")

    feat_stats = plot_feature_vs_label(
        X, y_reg, feature_names, FIG_DIR / "data_feature_oldpeak.png", feature="oldpeak")
    print(f"  oldpeak 各级中位数: "
          f"{[round(m, 3) for m in feat_stats['median_by_level']]}")

    # 附带的描述统计（供报告引用，不单独成图）
    import pandas as pd

    df = pd.DataFrame(X, columns=feature_names)
    describe = {
        col: {
            "min": float(df[col].min()),
            "median": float(df[col].median()),
            "max": float(df[col].max()),
            "n_missing": int(df[col].isna().sum()),
        }
        for col in feature_names
    }

    return {
        "data_dir": str(data_path),
        "n_samples": int(len(y_reg)),
        "n_features": int(X.shape[1]),
        "label_distribution": label_stats,
        "oldpeak_vs_label": feat_stats,
        "feature_describe": describe,
        "n_missing_cells": int(np.isnan(X).sum()),
        "missing_by_feature": {
            col: int(np.isnan(X[:, i]).sum())
            for i, col in enumerate(feature_names) if np.isnan(X[:, i]).any()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数据探索图")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    args = parser.parse_args()
    run_data_exploration(args.data_dir)
