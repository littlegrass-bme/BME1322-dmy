"""BME1322 Assignment 4: 统一科研可视化规范。

所有正式图表共用本模块的样式常量与辅助函数，保证：
- 字体、字号、线宽、图例位置一致；
- 色彩语义固定（基线=蓝、调参后=橙、参考线=灰）；
- 色觉友好，顺序量用 viridis、零中心差值用发散色图；
- 不使用 jet / 彩虹 / 3D / 阴影；
- 轴标签含指标名与优劣方向，单位随指标给出；
- 布局用 constrained 布局，避免标题与色条被裁切。

参考：
- PLOS Comput Biol, Ten Simple Rules for Better Figures
- Nature, Preparing Figures (specifications)
- Matplotlib, Choosing Colormaps
- Nat Biomed Eng, Show the Dots in Plots
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# 全局样式
# --------------------------------------------------------------------------
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
FIG_WIDTH_SINGLE = 7.2   # 单栏图（Markdown 正文宽度缩放后仍可读）
FIG_WIDTH_DOUBLE = 9.0   # 双子图
BASE_FONT_SIZE = 10
TITLE_FONT_SIZE = 11
LABEL_FONT_SIZE = 10
TICK_FONT_SIZE = 9
LEGEND_FONT_SIZE = 8.5

# 色彩语义（全项目统一，不按图随意改）
COLOR_BASELINE = "#1f5fa9"    # 官方固定基线 / 未调参
COLOR_TUNED = "#e07b39"       # 调参后 / 我的最优
COLOR_REFERENCE = "#8a8a8a"   # 朴素参考线 / 参考基准
COLOR_NEUTRAL = "#4a4a4a"     # 中性数据
COLOR_TRAIN = "#b03a48"       # 训练集指标
COLOR_VALID = "#1f5fa9"       # 验证/交叉验证指标
COLOR_POSITIVE = "#2e7d5b"    # 正向/达标
COLOR_NEGATIVE = "#a83232"    # 负向/退化

LINESTYLES = {
    "baseline": ("-", "o"),
    "tuned": ("--", "s"),
    "reference": (":", None),
    "train": ("--", "^"),
    "valid": ("-", "o"),
}

# 顺序型连续量：感知均匀色图
CMAP_SEQUENTIAL = "viridis"
# 零中心差值：发散色图
CMAP_DIVERGING = "RdBu_r"


def apply_style():
    """应用全局 rcParams。每次绘图入口调用一次即可。"""
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": BASE_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.constrained_layout.use": True,
        "legend.frameon": False,
    })


def save(fig, path: Path, note: str = "") -> Path:
    """保存并关闭，打印一行日志。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    suffix = f"（{note}）" if note else ""
    print(f"[图表] {path.name}{suffix}")
    return path


def direction(metric: str) -> str:
    """返回指标的优劣方向标记，用于轴标签。"""
    arrows = {
        "r2": "↑ 越高越好",
        "auc": "↑ 越高越好",
        "accuracy": "↑ 越高越好",
        "f1": "↑ 越高越好",
        "precision": "↑ 越高越好",
        "recall": "↑ 越高越好",
        "sensitivity": "↑ 越高越好",
        "specificity": "↑ 越高越好",
        "mae": "↓ 越低越好",
        "rmse": "↓ 越低越好",
    }
    return arrows.get(metric.lower(), "")


def axis_label(name: str, metric: str = "") -> str:
    """构造带方向说明的轴标签。"""
    arrow = direction(metric) if metric else ""
    return f"{name}（{arrow}）" if arrow else name


def annotate_best(ax, x, y, text, offset=(0, 12), color=COLOR_TUNED, fontsize=8.5):
    """用箭头标注图中的最优/关键点，样式统一。"""
    ax.annotate(
        text, xy=(x, y), xytext=offset, textcoords="offset points",
        fontsize=fontsize, color=color, ha="center",
        arrowprops=dict(arrowstyle="->", lw=1.0, color=color,
                        shrinkA=0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.7, alpha=0.9),
    )


def reference_line(ax, y, label, horizontal=True):
    """朴素参考线/基线参考线，统一灰虚线。"""
    if horizontal:
        return ax.axhline(y, color=COLOR_REFERENCE, linestyle=":",
                          linewidth=1.4, label=label, zorder=1)
    return ax.axvline(y, color=COLOR_REFERENCE, linestyle=":",
                      linewidth=1.4, label=label, zorder=1)


def panel_label(ax, text):
    """子图编号 (a)/(b)，放在左上角外侧。"""
    ax.text(-0.02, 1.04, text, transform=ax.transAxes,
            fontsize=TITLE_FONT_SIZE, fontweight="bold",
            ha="right", va="bottom")
