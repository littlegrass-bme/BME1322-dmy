"""Generate IEEE/MICCAI publication-grade figures (300 DPI, white bg, orthogonal routing, minimal palette)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"

# Publication palette (strictly aligned)
EXTRA_COL = "#BDBDBD"
EXTRA_EDGE = "#757575"
TOOL_COL = "#6B8EAD"
TOOL_EDGE = "#3E5C76"
OUR_COL = "#0B6E4F"
OUR_SOFT = "#EDF6F3"
WARN_COL = "#B85D43"
DARK = "#1F2937"
AXIS_COL = "#374151"
GRID_COL = "#CBD5E1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "Helvetica"],
    "font.size": 9.0,
    "text.color": DARK,
    "axes.labelsize": 10.0,
    "axes.labelcolor": DARK,
    "axes.linewidth": 0.9,
    "axes.edgecolor": AXIS_COL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.unicode_minus": False,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "grid.color": GRID_COL,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.45,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def rect_box(ax, x, y, w, h, title, sub, fc="white", ec="#4B5563", lw=1.0, ls="-", title_col=DARK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    cx = x + w / 2
    ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_col, zorder=3)
    ax.text(cx, y + h * 0.30, sub, ha="center", va="center", fontsize=8.5, color=DARK, zorder=3)


def ortho_arrow(ax, pts, col="#374151", lw=1.1, ls="-"):
    """Draw 90-degree orthogonal polyline ending with an arrowhead on the last segment."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=col, linewidth=lw, linestyle=ls, solid_capstyle="butt", zorder=1)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=col, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=2,
    ))


def make_fig1():
    fig, ax = plt.subplots(figsize=(11.4, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Col 1: x=0.01..0.18 (cx=0.095), y=0.45..0.67 (cy=0.56)
    rect_box(ax, 0.01, 0.45, 0.17, 0.22, "输入与肤色感知", "外围 ITA° · 双模型四视角", ec=TOOL_EDGE, lw=1.1)

    # Col 2: x=0.22..0.43 (cx=0.325), y centers 0.80, 0.56, 0.32
    rect_box(ax, 0.22, 0.71, 0.21, 0.18, "双模型动态调权", "按估计肤色 50%±5% · 标定 B", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.47, 0.21, 0.18, "相似病例参考分数", "折内 2良2恶余弦差映射 Q", ec=TOOL_EDGE, lw=1.0)
    rect_box(ax, 0.22, 0.23, 0.21, 0.18, "文字评阅（独立审计）", "20 例回执 · 2 例采用", ec=TOOL_EDGE, lw=1.0)

    # Col 3 Top: x=0.48..0.69 (cx=0.585), y=0.47..0.65 (cy=0.56) -> Core innovation box
    rect_box(ax, 0.48, 0.47, 0.21, 0.18, "规则融合与 FairCal", "0.95B+0.05Q · 估计肤色校准",
             fc=OUR_SOFT, ec=OUR_COL, lw=1.4, title_col=OUR_COL)

    # Col 3 Bot: x=0.48..0.69 (cx=0.585), y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.48, 0.23, 0.21, 0.16, "低置信区间判定", "概率 35%–65% 触发再取证", ec=WARN_COL, lw=1.1, title_col=WARN_COL)

    # Feedback box: x=0.25..0.65, y=0.03..0.14
    rect_box(ax, 0.25, 0.03, 0.40, 0.11, "渐进式闭环再取证", "第 2 轮 BiomedCLIP+DDI → 第 3 轮中央区+PAD", ec=TOOL_EDGE, lw=1.0)

    # Col 4 Top: x=0.79..0.99, y=0.57..0.75 (cy=0.66)
    rect_box(ax, 0.79, 0.57, 0.20, 0.18, "自动结案 v1", "离开区间 · 自动结案 609/651", ec=OUR_COL, lw=1.3, title_col=OUR_COL)

    # Col 4 Bot: x=0.79..0.99, y=0.23..0.39 (cy=0.31)
    rect_box(ax, 0.79, 0.23, 0.20, 0.16, "转交医生 v2", "三轮未收敛 · 医生纠偏存 v2", ec=WARN_COL, lw=1.2, ls="--", title_col=WARN_COL)

    # Orthogonal lines (midpoint-to-midpoint)
    # Col 1 -> Col 2
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.80), (0.22, 0.80)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.22, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.18, 0.56), (0.20, 0.56), (0.20, 0.32), (0.22, 0.32)], TOOL_EDGE)

    # Col 2 -> Col 3 Top
    ortho_arrow(ax, [(0.43, 0.80), (0.455, 0.80), (0.455, 0.56), (0.48, 0.56)], TOOL_EDGE)
    ortho_arrow(ax, [(0.43, 0.56), (0.48, 0.56)], TOOL_EDGE)

    # Col 3 Top -> Col 4 Top + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.36), (0.718, 0.36), (0.718, 0.66), (0.79, 0.66)], OUR_COL, lw=1.3)
    ax.text(0.74, 0.685, "离开区间", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OUR_COL)

    # Col 3 Top -> Col 3 Bot + short label
    ortho_arrow(ax, [(0.585, 0.47), (0.585, 0.39)], WARN_COL, lw=1.2)
    ax.text(0.593, 0.43, "初评概率", ha="left", va="center", fontsize=8.5, color=WARN_COL)

    # Col 3 Bot -> Col 4 Bot + short label (wide 0.10 gap)
    ortho_arrow(ax, [(0.69, 0.31), (0.79, 0.31)], WARN_COL, lw=1.2, ls="--")
    ax.text(0.74, 0.245, "三轮未决", ha="center", va="bottom", fontsize=8.3, color=WARN_COL)

    # Col 3 Bot -> Feedback -> Middle Fusion column (x=0.455 -> 0.48, 0.56)
    ortho_arrow(ax, [(0.585, 0.23), (0.585, 0.14)], TOOL_EDGE, lw=1.1)
    ortho_arrow(ax, [(0.455, 0.14), (0.455, 0.31), (0.48, 0.31)], TOOL_EDGE, lw=1.1)
    ax.text(0.448, 0.185, "补查概率", ha="right", va="center", fontsize=8.5, color=TOOL_EDGE)

    out_path = FIG_DIR / "fig1_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig4():
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=300)

    # Low-confidence band 35%-65%
    ax.axhspan(35, 65, color=WARN_COL, alpha=0.10, zorder=0)
    ax.axhline(35, color=WARN_COL, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax.axhline(65, color=WARN_COL, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax.text(2.96, 62.5, "低置信区间 (35%–65%)", ha="right", va="top", fontsize=8.8, color=WARN_COL, fontweight="bold")

    ax.grid(axis="y", alpha=0.25, zorder=0)

    # Case 1: DDI_315 (light skin, direct benign lipoma, 8.8%)
    ax.plot([1], [8.8], marker="o", markersize=7.5, color=OUR_COL, linestyle="None",
            label="DDI_315（浅色 · 脂肪瘤 · 直接结案）", zorder=4)
    ax.text(1.06, 8.8, "8.8% (直接结案)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=OUR_COL)

    # Case 2: DDI_140 (dark skin, acrochordon, 59.6 -> 39.4 -> 28.6)
    x2, y2 = [1, 2, 3], [59.6, 39.4, 28.6]
    ax.plot(x2, y2, marker="s", markersize=6.2, color=TOOL_COL, mec=TOOL_EDGE, linewidth=2.0,
            label="DDI_140（深色 · 皮赘 · 再取证收敛）", zorder=3)
    ax.text(1.0, 59.6 - 2.6, "59.6%", ha="center", va="top", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)
    ax.text(2.0, 39.4 + 4.0, "39.4%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)
    ax.text(2.96, 28.6 - 2.6, "28.6% (收敛退出)", ha="right", va="top", fontsize=8.8, fontweight="bold", color=TOOL_EDGE)

    # Case 3: DDI_479 (medium skin, epidermal cyst, 43.0 -> 38.9 -> 49.5)
    x3, y3 = [1, 2, 3], [43.0, 38.9, 49.5]
    ax.plot(x3, y3, marker="D", markersize=6.0, color=WARN_COL, linestyle="--", linewidth=2.0,
            label="DDI_479（中等 · 表皮样囊肿 · 转交 v2）", zorder=3)
    ax.text(1.0, 43.0 + 2.4, "43.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=WARN_COL)
    ax.text(2.06, 33.8, "38.9%", ha="left", va="top", fontsize=8.8, fontweight="bold", color=WARN_COL)
    ax.text(2.96, 49.5 + 2.4, "49.5% (转交 v2)", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=WARN_COL)

    ax.set_xticks([1, 2, 3], ["第 1 轮（初评）", "第 2 轮（DDI+BiomedCLIP）", "第 3 轮（PAD+中央区）"], fontsize=9.0)
    ax.set_xlim(0.75, 3.12)
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 20, 35, 50, 65, 80])
    ax.set_ylabel("恶性概率 (%)", fontsize=10.0)

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=1, fontsize=8.8, handlelength=1.8)

    out_path = FIG_DIR / "fig4_case_trajectories.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    import runpy
    make_fig1()
    runpy.run_path(str(ROOT / "results/visual_ablation/figures/plot_main.py"))
    make_fig4()


if __name__ == "__main__":
    main()

