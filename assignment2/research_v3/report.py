"""Generate the single report from saved cross-validation results.

Model fitting and official-test loading are outside this report generator.
Training images are read only when the caller explicitly supplies --train-mnist
to rebuild the three cross-validation error examples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from assignment2.research_v2.evaluation import metrics
from assignment2.research_v2.reporting.report import (
    FONT_BODY, FONT_HEADING, FONT_NOTE, FONT_TITLE, _configure_chinese_font,
)
from assignment2.research_v3 import model


FEATURES = model.FEATURE_NAMES
PRIMARY_EDGES = (("H", "Ru"), ("BU", "BL"))
DEFAULT_INITIAL = Path("assignment2/runs/v3/feature-study-20261013")
DEFAULT_REFINED = Path("assignment2/runs/v3/feature-refine-20261013")
DEFAULT_GATING = Path("assignment2/runs/v3/core-gating-20261015")
DEFAULT_COMBINED = Path("assignment2/runs/v3/core-gating-combined-20261015")
DEFAULT_ENDPOINT = Path("assignment2/runs/v3/endpoint-repair-20261013-v1")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close_metric(actual, recorded, key):
    if not np.isclose(actual[key], recorded[key], rtol=0.0, atol=1e-12):
        raise ValueError(f"saved {key} differs from recomputed prediction metric")


def _load_prediction(directory: Path, record: dict, *, expected_truth=None):
    archive = (directory / record["predictions"]).resolve()
    archive.relative_to(directory.resolve())
    if _sha256(archive) != record["predictions_sha256"]:
        raise ValueError(f"prediction checksum mismatch: {archive.name}")
    with np.load(archive, allow_pickle=False) as saved:
        truth = saved["y_true"].copy()
        pred = saved["y_pred"].copy()
        indices = saved["indices"].copy()
    n = int(record["metrics"]["n"])
    if truth.shape != (n,) or pred.shape != (n,) or not np.array_equal(indices, np.arange(n)):
        raise ValueError(f"prediction rows or indices are incomplete: {archive.name}")
    if expected_truth is not None and not np.array_equal(truth, expected_truth):
        raise ValueError(f"prediction labels do not align: {archive.name}")
    actual = metrics(truth, pred)
    for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        _close_metric(actual, record["metrics"], name)
    if not np.array_equal(actual["confusion_matrix"], record["metrics"]["confusion_matrix"]):
        raise ValueError(f"confusion matrix differs from saved metrics: {archive.name}")
    return truth, pred, actual


def _read_summary(directory: Path, expected_n=60000):
    payload = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if payload.get("n") != expected_n or payload.get("official_test_opened") is not False:
        raise ValueError(f"expected a train-only {expected_n}-row development summary: {directory}")
    return payload


def _plot_confusion(summary: dict, destination: Path, title: str):
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    matrix = np.asarray(summary["confusion_matrix"], dtype=np.int64)
    if matrix.shape != (10, 10) or matrix.sum() != 60000:
        raise ValueError("fixed candidate confusion matrix must contain all 60,000 OOF predictions")
    row_rates = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(8.4, 7.2))
    image = axis.imshow(row_rates, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    for true in range(10):
        for predicted in range(10):
            value = matrix[true, predicted]
            axis.text(predicted, true, str(int(value)), ha="center", va="center",
                      fontsize=FONT_BODY,
                      color="white" if row_rates[true, predicted] >= 0.58 else "#17212b")
    axis.set_xticks(range(10), labels=range(10))
    axis.set_yticks(range(10), labels=range(10))
    axis.set_xlabel("预测类别", fontsize=FONT_BODY)
    axis.set_ylabel("真实类别", fontsize=FONT_BODY)
    axis.set_title(title, fontsize=FONT_TITLE, pad=14)
    axis.tick_params(labelsize=FONT_BODY)
    figure.subplots_adjust(left=0.12, right=0.86, bottom=0.13, top=0.86)
    cax = figure.add_axes((0.89, 0.16, 0.025, 0.64))
    colorbar = figure.colorbar(image, cax=cax)
    colorbar.set_label("该真实类别内的比例", fontsize=FONT_BODY)
    colorbar.ax.tick_params(labelsize=FONT_NOTE)
    figure.text(0.5, 0.035, "行是真实类别，列是预测类别；格内为原始样本计数，颜色按真实类别归一化。",
                ha="center", fontsize=FONT_NOTE)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_pipeline(destination: Path):
    """Draw the preprocessing and fixed-feature path for this candidate."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    _configure_chinese_font(plt)
    figure, axis = plt.subplots(figsize=(11.2, 4.2))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 4.3)
    axis.axis("off")
    boxes = [
        (0.25, 2.4, 2.2, 1.05, "28×28 灰度输入", "保留灰度与孔洞"),
        (3.15, 2.4, 3.0, 1.05, "固定图像归一化", "非零外框裁切；最长边缩至20\n灰度质心居中"),
        (6.85, 2.4, 2.2, 1.05, "十二个离散状态", "A,V,L,K,Ru,Rl,H\nBU,BL,DU,DL,MX"),
        (9.8, 2.4, 1.9, 1.05, "固定 BN", "Y→全部特征\nH→Ru；BU→BL"),
    ]
    for x, y, w, h, title, detail in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                               facecolor="#eaf1f8", edgecolor="#52708f", linewidth=1.3)
        axis.add_patch(patch)
        axis.text(x + w / 2, y + 0.68, title, ha="center", va="center", fontsize=FONT_HEADING,
                  fontweight="bold", color="#203449")
        axis.text(x + w / 2, y + 0.28, detail, ha="center", va="center", fontsize=FONT_NOTE,
                  color="#34495e")
    for start, end in ((2.45, 3.15), (6.15, 6.85), (9.05, 9.8)):
        axis.annotate("", xy=(end - 0.05, 2.92), xytext=(start + 0.05, 2.92),
                      arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": "#52697e"})
    axis.text(6.0, 1.25,
              "特征在 >64 的前景上测量；A 至 H 进一步清除面积 <3 的八连通小块，孔洞保持原有闭合结构。",
              ha="center", va="center", fontsize=FONT_BODY, color="#34495e")
    axis.text(6.0, 0.63, "结构和分箱预先固定；每个 CPT 使用 Laplace α=1。",
              ha="center", va="center", fontsize=FONT_NOTE, color="#52697e")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_comparison(nb_metrics: dict, candidate_metrics: dict, destination: Path):
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    values = [100 * nb_metrics["accuracy"], 100 * candidate_metrics["accuracy"]]
    names = ["朴素贝叶斯 NB", "手工贝叶斯网络 BN"]
    colors = ["#66c2a5", "#fc8d62"]
    figure, axis = plt.subplots(figsize=(8.8, 3.6))
    bars = axis.barh(names, values, color=colors, height=0.58)
    axis.set_xlim(0, 100)
    axis.set_xlabel("准确率（%）", fontsize=FONT_BODY)
    axis.set_title("同一六折划分上的验证准确率", fontsize=FONT_TITLE, pad=14)
    axis.tick_params(axis="x", labelsize=FONT_NOTE)
    axis.tick_params(axis="y", labelsize=FONT_BODY)
    axis.grid(axis="x", color="#d7dee7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(value + 1.0, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%",
                  ha="left", va="center", fontsize=FONT_BODY, color="#1f2937")
    figure.tight_layout(rect=(0.03, 0.02, 0.96, 0.96))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_per_class(metrics_record: dict, destination: Path):
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    rows = metrics_record["per_class"]
    labels = np.arange(10)
    height = 0.22
    values = {
        "Precision": np.array([100 * row["precision"] for row in rows]),
        "Recall": np.array([100 * row["recall"] for row in rows]),
        "F1": np.array([100 * row["f1"] for row in rows]),
    }
    colors = {"Precision": "#4477aa", "Recall": "#66a182", "F1": "#dd8452"}
    figure, axis = plt.subplots(figsize=(10.6, 7.4))
    offsets = {"Precision": -height, "Recall": 0.0, "F1": height}
    for name, series in values.items():
        bars = axis.barh(labels + offsets[name], series, height=height * 0.92,
                         color=colors[name], label=name)
        for bar, value in zip(bars, series):
            axis.text(value + 0.12, bar.get_y() + bar.get_height() / 2,
                      f"{value:.1f}", ha="left", va="center", fontsize=FONT_NOTE,
                      color="#243447")
    axis.set_yticks(labels, labels=[str(i) for i in labels])
    axis.invert_yaxis()
    axis.set_xlim(75, 100)
    axis.set_xticks([75, 80, 85, 90, 95, 100])
    axis.set_xlabel("指标（%，横轴从 75% 起）", fontsize=FONT_BODY)
    axis.set_ylabel("真实数字类别", fontsize=FONT_BODY)
    axis.set_title("固定十二特征 BN 的逐类验证指标", fontsize=FONT_TITLE, pad=12)
    axis.tick_params(labelsize=FONT_BODY)
    axis.grid(axis="x", color="#d7dee7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", ncol=3, fontsize=FONT_BODY, frameon=False)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_moment_control(base_pred: np.ndarray, mx_pred: np.ndarray,
                         truth: np.ndarray, destination: Path):
    """Compare selected confusion cells for the saved 10-feature/MX pair."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    cells = ((8, 9), (3, 5), (6, 0), (2, 3))
    labels = [f"{actual} → {predicted}" for actual, predicted in cells]
    base_counts = [int(np.count_nonzero((truth == actual) & (base_pred == predicted)))
                   for actual, predicted in cells]
    mx_counts = [int(np.count_nonzero((truth == actual) & (mx_pred == predicted)))
                 for actual, predicted in cells]

    figure, axis = plt.subplots(figsize=(8.8, 4.9))
    positions = np.arange(len(cells))
    height = 0.34
    bars_base = axis.barh(positions - height / 2, base_counts, height=height,
                          color="#7895b2", label="10特征核心")
    bars_mx = axis.barh(positions + height / 2, mx_counts, height=height,
                        color="#e08b62", label="加入 MX")
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(left=0, right=max(base_counts + mx_counts) * 1.22)
    axis.set_xlabel("错误样本数", fontsize=FONT_BODY)
    axis.set_ylabel("真实类别 → 预测类别", fontsize=FONT_BODY)
    axis.tick_params(labelsize=FONT_BODY)
    axis.grid(axis="x", color="#d7dee7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for bars in (bars_base, bars_mx):
        for bar in bars:
            value = int(bar.get_width())
            axis.text(value + 3, bar.get_y() + bar.get_height() / 2, str(value),
                      ha="left", va="center", fontsize=FONT_BODY, color="#243447")
    figure.suptitle("增加 MX 前后的指定混淆格", fontsize=FONT_TITLE, y=0.98)
    figure.legend(handles=(bars_base, bars_mx), labels=("10特征核心", "加入 MX"),
                  loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2,
                  fontsize=FONT_BODY, frameon=False)
    figure.text(0.5, 0.025,
                "固定核心：V、L、K、Ru、Rl、H、BU、BL、DU、DL。\n"
                "两配置使用相同折分与 BU→BL、DU→DL 依赖边；后一配置增加 MX。",
                ha="center", va="bottom", fontsize=FONT_NOTE, color="#465569")
    figure.subplots_adjust(left=0.15, right=0.98, bottom=0.28, top=0.80)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_error_examples(train_data: Path, truth: np.ndarray, pred: np.ndarray, destination: Path):
    from matplotlib import pyplot as plt
    from assignment2.research_v2.dataset_roles import load_mnist_training_data

    images, labels = load_mnist_training_data(train_data)
    if labels.shape != truth.shape or not np.array_equal(labels, truth):
        raise ValueError("explicit training IDX labels do not align with saved out-of-fold predictions")
    pairs = ((5, 3), (2, 5), (7, 4))
    examples = []
    for actual, guessed in pairs:
        candidates = np.flatnonzero((truth == actual) & (pred == guessed))
        if not len(candidates):
            raise ValueError(f"saved out-of-fold run has no {actual}→{guessed} error to illustrate")
        index = int(candidates[0])
        examples.append((index, actual, guessed))
    _configure_chinese_font(plt)
    figure, axes = plt.subplots(1, len(examples), figsize=(8.6, 3.7))
    for axis, (index, actual, guessed) in zip(axes, examples):
        axis.imshow(images[index].reshape(28, 28), cmap="gray", vmin=0, vmax=255,
                    interpolation="nearest")
        axis.set_title(f"真实 {actual} → 预测 {guessed}\n六折验证样本 {index}", fontsize=FONT_BODY)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("六折验证中的三个误分类样例", fontsize=FONT_TITLE)
    figure.text(0.5, 0.015, "图像来自训练集；每个预测由未包含该样本的外折模型产生。",
                ha="center", fontsize=FONT_NOTE)
    figure.tight_layout(rect=(0.01, 0.08, 0.99, 0.90))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _pct(value):
    return 100.0 * float(value)


def _render_markdown(root: Path, initial: dict, refined: dict, controls: dict,
                     candidate_record: dict, baseline_oof: dict, gate: dict,
                     combined: dict, endpoint: dict, moment_control: dict) -> str:
    historical = initial["baseline"]
    chosen = candidate_record["metrics"]
    nb = controls["results"]["NB"]["metrics"]
    bn = controls["results"]["BN"]["metrics"]
    gates = {(item["group"], item["name"]): item for item in gate["results"]}
    original = gates[("primary_original", "ungated")]
    ru = gates[("primary_original", "Ru_off_1")]
    bl = gates[("primary_original", "BL_off_3")]
    combo = combined["metrics"]
    combo_counts = combined["comparisons"]["ungated"]
    endpoint_results = [r for r in endpoint["results"] if r.get("model") == "shape_core_full"]
    endpoint_best = max(endpoint_results, key=lambda r: r["metrics"]["accuracy"])
    endpoint_base = endpoint["baselines"]["shape_core"]["metrics"]["accuracy"]

    lines = [
        "# 手写数字识别：朴素贝叶斯与手工贝叶斯网络",
        "",
        "本文从 28×28 灰度图像提取十二个有明确形态含义的离散特征，分别用朴素贝叶斯和手工设计的小型贝叶斯网络完成 0–9 分类。两种分类器使用相同特征和六折划分，便于观察特征条件独立假设与两条显式依赖边所带来的差异。",
        "",
        "## 输入处理",
        "",
        "归一化先按所有非零灰度像素的外框裁切，再按比例缩放使最长边为 20 像素，并以灰度质心将笔迹放到 28×28 画布中心。特征以灰度值 >64 的前景确定外框和测量区域；A 至 H 的支路进一步清除面积小于 3 像素的八连通小块。墨量、边缘方向与二阶矩保留相应前景内的灰度作为权重，孔洞保持原有闭合结构。前景提取与归一化共同构成固定的基础处理。",
        "",
        "![预处理与分类流程](figures/fixed12_pipeline.png)",
        "",
        "图 1. 从灰度输入到特征和分类器的处理流程。几何掩模负责轮廓/拓扑测量，灰度图保留墨量信息。",
        "",
        "## 特征定义与设计",
        "",
        "十二项特征由宽高比例、墨量分布、横截面笔画段、孔洞、区域凹口、局部笔画方向及整体二阶矩构成。每项离散为 4 或 5 个状态；这些状态直接作为分类器输入。",
        "",
        "| 特征 | 含义 | 状态数 |",
        "|---|---|---:|",
        "| A | 轮廓宽高比 | 4 |",
        "| V | 上下墨量偏置 | 4 |",
        "| L | 左右墨量偏置 | 4 |",
        "| K | 中部墨量占比 | 4 |",
        "| Ru | 上部横截面笔画段数 | 4 |",
        "| Rl | 下部横截面笔画段数 | 4 |",
        "| H | 孔洞数量与位置 | 5 |",
        "| BU | 上半区凹口方向 | 5 |",
        "| BL | 下半区凹口方向 | 5 |",
        "| DU | 上半区笔画方向 | 5 |",
        "| DL | 下半区笔画方向 | 5 |",
        "| MX | 横纵灰度矩相关 | 5 |",
        "",
        "### 外形和墨量：A、V、L、K、Ru、Rl",
        "",
        "**A（宽高比）** 用前景外框宽度除以高度，按 0.45、0.65、0.85 分箱为四态。它先描述整体轮廓的宽窄，为识别 1 一类窄长字形提供形状信息。",
        "",
        "**V（上下墨量差）** 用上三分之一墨量减下三分之一墨量，再除以总墨量，按 −0.15、0、0.15 分箱。正值表示墨迹偏上，负值表示偏下；它把整体重心的垂直差异转化为离散信息，与孔洞位置相互补充。",
        "",
        "**L（左右墨量差）** 用左半墨量减右半墨量，再除以总墨量，同样按 −0.15、0、0.15 分箱。正值表示偏左，负值表示偏右，用于描述左右笔画布局的不对称性。",
        "",
        "**K（中部墨量比）** 是外框中间三分之一墨量占总墨量的比例，按 0.25、0.40、0.55 分箱。它突出中部横笔、交叉和密集连接，使整体宽高相近的字形仍能呈现内部密度差异。",
        "",
        "连续量等于分箱切点时进入后一状态。",
        "",
        "**Ru（上部截面段数）** 在外框高度约 30% 处取中心行及相邻两行，计算前景连续段数的中位数，编码为 0、1、2、至少 3 段。它记录上部水平截面穿过的笔画数量，描述上部环、分叉与单笔结构。",
        "",
        "**Rl（下部截面段数）** 用相同方法在外框高度约 70% 处测量。与 Ru 联合使用时，上下截面的差异可表达上部成环、下部成环或上下均成环的组织方式。三行中位数降低单行锯齿和笔画落点的影响。",
        "",
        "### 孔洞和负空间：H、BU、BL",
        "",
        "**H（孔洞）** 用四连通背景识别面积至少 2 像素的封闭区域：状态 0 表示无孔，1/2/3 分别表示单孔偏上/居中/偏下，4 表示至少两孔。单孔位置按孔洞质心在外框高度的三分区确定。这个设计同时表达 8 的双环，以及 6、9 中单环的垂直位置；实际状态随书写形态变化。",
        "",
        "**BU（上半区凹口）** 记录上部负空间朝向。对每个背景像素沿上、右、下、左四条射线检查前景；恰好三向有前景包围时，余下一向作为开口方向。上半区各方向按凹区像素数投票，最大面积达到 max(2, 区域面积×1%) 时采用主方向，编码 1/2/3/4 分别表示上/右/下/左，状态 0 表示凹口面积低于阈值。",
        "",
        "**BL（下半区凹口）** 在下半区使用相同测量和编码。分区的动机在于：同一数字的上部与下部可能向不同方向开口。图 2 中，2 与 3 的 BU 同为 4，BL 分别为 3 和 4；3 与 5 的 BL 同为 4，BU 分别为 4 和 2。上下组合保留了单个区域之外的形态差异。",
        "",
        "孔洞与凹口分别承担闭合拓扑和开放轮廓的描述：H 记录封闭区域，BU、BL 记录有开口的负空间。",
        "",
        "![上下区域凹口测量示意](figures/feature_design_examples.png)",
        "",
        "图 2. 训练图像 2、3、5 的上下凹口编码。白色表示前景，颜色表示开口方向，虚线划分上下半区。",
        "",
        "### 局部笔势和整体矩：DU、DL、MX",
        "",
        "**DU（上部方向）** 对上半区前景灰度图计算中央差分梯度，将边缘法向旋转 90° 得到无向笔画主轴，再按梯度强度投票。状态 1/2/3/4 分别为横、右下斜、竖、右上斜；最高票占比低于 35% 时以状态 0 表示混合方向。它补充上部横笔、斜笔和竖笔的走向信息。",
        "",
        "**DL（下部方向）** 在下半区独立投票，编码与 DU 相同。局部方向的组合可表达 7 的上横下斜、部分 9 的上环下直等笔势。区域凹口描述背景形状，DU、DL 则从前景方向提供互补信息。",
        "",
        "**MX（横纵矩相关）** 以灰度为权重，计算横纵中心二阶矩的标准化相关量 Mxy/√(Mxx·Myy)，按 −0.45、−0.15、0.15、0.45 分箱为五态。图像坐标向右、向下递增，正相关表示整体灰度沿右下方向排列，负相关表示沿右上方向排列。方差为零时将相关量设为 0，归入中间状态 2。它以一个状态补充全局对角分布，与 DU、DL 的局部方向形成互补。",
        "",
        f"在同一六折划分和十特征核心上加入 MX 后，准确率由 {_pct(moment_control['base_accuracy']):.4f}% 升至 {_pct(moment_control['mx_accuracy']):.4f}%。指定错误格中，8→9 从 {moment_control['cells'][(8, 9)][0]} 降至 {moment_control['cells'][(8, 9)][1]}，3→5 从 {moment_control['cells'][(3, 5)][0]} 降至 {moment_control['cells'][(3, 5)][1]}，6→0 从 {moment_control['cells'][(6, 0)][0]} 降至 {moment_control['cells'][(6, 0)][1]}；2→3 则从 {moment_control['cells'][(2, 3)][0]} 增至 {moment_control['cells'][(2, 3)][1]}。总体变化需结合完整分类指标评价。",
        "",
        "![增加 MX 前后的混淆格计数](figures/fixed12_moment_control.png)",
        "",
        "图 3. 十特征核心与增加 MX 的同折错误格对照。对照结构固定为 BU→BL、DU→DL，评估范围为该十特征核心上的 MX 增量。",
        "",
        "",
        "## 分类方法",
        "",
        "### 朴素贝叶斯：特征条件独立假设",
        "",
        "令类别为 Y、十二个离散特征为 X₁,…,X₁₂。朴素贝叶斯假设给定类别后各特征条件独立：",
        "",
        r"$$P(Y=y\mid X) \propto P(Y=y)\prod_{i=1}^{12}P(X_i=x_i\mid Y=y).$$",
        "",
        "模型从训练计数估计每个类别先验和特征条件概率，使用 Laplace α=1：类别先验为 (Nᵧ+α)/(N+10α)，状态概率为 (Nᵧᵢₛ+α)/(Nᵧ+αrᵢ)，其中 rᵢ 是第 i 个特征的状态数。平滑为训练中未出现的类别/特征状态组合保留非零概率。预测时将乘积改写为对数和，取下式最大的类别：",
        "",
        r"$$\log P(Y=y)+\sum_{i=1}^{12}\log P(X_i=x_i\mid Y=y).$$",
        "",
        "这种假设使参数表简单、预测直接：每项特征的条件分布以类别 Y 为唯一条件。",
        "",
        "### 手工贝叶斯网络：两条特征依赖边",
        "",
        "网络由根节点 Y 和十二个观测特征节点组成。Y 指向所有特征；依据形态关系手工增加 **H→Ru** 和 **BU→BL**，每个特征至多具有两个父节点。所有特征由图像直接测得。",
        "",
        "![固定十二特征 BN 的 DAG](figures/candidate_dag.png)",
        "",
        "图 4. 类别节点 Y 指向所有特征，另有 H→Ru 和 BU→BL。",
        "",
        "H→Ru 将孔洞数量/位置纳入上部截面段数的条件分布，模型估计 P(Ru|Y,H)，表达数字闭合结构与上部笔画组织的关联。BU→BL 将上部凹口方向纳入下部凹口的条件分布，模型估计 P(BL|Y,BU)，表达上下负空间的共同轮廓信息。其余十个特征以 Y 为唯一父节点。",
        "",
        "BN 的联合分布按 DAG 分解为 P(Y)×P(Ru|Y,H)×P(BL|Y,BU)×其余 P(Xᵢ|Y)。各 CPT 按父状态分组计数并使用 α=1 Laplace 平滑；预测仍使用类别先验与所有已观测特征因子的对数联合分数。与朴素贝叶斯相比，BN 只在预先指定的两处放宽特征条件独立假设，其他条件分解保持一致。",
        "",
        "## 六折验证结果",
        "",
        "下表和图均报告训练集六折验证的外折预测。每折以 50,000 张训练、10,000 张验证，60,000 张样本合并后每个样本恰有一次预测。两种模型使用相同的特征矩阵和折分。",
        "",
        "| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|",
        f"| 朴素贝叶斯（同一十二特征） | {_pct(nb['accuracy']):.4f}% | {_pct(nb['macro_precision']):.4f}% | {_pct(nb['macro_recall']):.4f}% | {_pct(nb['macro_f1']):.4f}% |",
        f"| 手工贝叶斯网络（H→Ru、BU→BL） | {_pct(chosen['accuracy']):.4f}% | {_pct(chosen['macro_precision']):.4f}% | {_pct(chosen['macro_recall']):.4f}% | {_pct(chosen['macro_f1']):.4f}% |",
        "",
        f"在这组六折验证中，BN 准确率比同特征 NB 高 {_pct(chosen['accuracy']-nb['accuracy']):.4f} 个百分点。",
        "",
        "![两种模型六折验证的准确率](figures/fixed12_comparison.png)",
        "",
        "图 5. 同一特征矩阵和六折下的 NB 与 BN 验证准确率。",
        "",
        "![BN 六折验证混淆矩阵](figures/fixed12_confusion.png)",
        "",
        "图 6. BN 混淆矩阵；行是真实类别，列是预测类别，格内是 60,000 个外折样本的计数，颜色按真实类别归一化。",
        "",
        "![NB 六折验证混淆矩阵](figures/fixed12_nb_confusion.png)",
        "",
        "图 7. 同样定义的 NB 混淆矩阵。",
        "",
        "![BN 逐类指标](figures/fixed12_per_class_metrics.png)",
        "",
        "图 8. 每类 Precision、Recall、F1 的横向分组条形图；横轴从 75% 起以展示类间差异。",
        "",
        "### 误分类样例",
        "",
        "![六折验证误分类样例](figures/fixed12_error_examples.png)",
        "",
        "图 9. 三张真实训练图像的外折误分类：5→3、2→5、7→4；图像来自训练集，预测由未训练该样本的外折模型给出。",
        "",
        "第一张 5 的上部开口较明显，整体轮廓接近 3；第二张 2 的弯折与下部横笔组合接近 5 的局部笔势；第三张 7 的长横笔和斜笔组合呈现 4 的交叉结构。例图显示，固定分箱仍会压缩笔画端点和连笔位置等细节。",
        "",
        "## 讨论",
        "",
        "相同十二特征下，NB 和 BN 的差异集中在类别条件下的特征依赖表达。两条手工边把孔洞与上部截面、上部与下部凹口分别联系起来，BN 的整体验证指标略高。DAG 边表达本模型的条件概率分解假设，用于描述预测依赖关系。",
        "",
        "离散表示便于计数和平滑，其分辨率由固定切点决定；相邻连续值可能落入不同状态，端点和连笔位置则需要更细的几何描述。书写风格也会改变同一数字的轮廓。后续改进可围绕具体混淆对提出少量具有明确语义的特征或依赖边，并以新的独立评估检验整体收益，同时检查各类召回的变化。",
        "",
        "## 配置与所用数据",
        "",
        "验证使用标准 MNIST 60,000 张训练图像，按固定六折完成；每折以 50,000 张估计模型、10,000 张验证。两模型 α=1，连续量分箱切点、特征状态和 DAG 固定。当前报告提供六折验证结果；固定十二特征候选的独立一万张测试集指标将在该评估完成后补充。",
        "",
        "MNIST 数据使用课程 manifest 指定的[数据镜像](https://storage.googleapis.com/cvdf-datasets/mnist/)。",
        "",
        "误分类示意图使用 MNIST 训练图像，并与六折验证标签逐行对应。方法实现见 [research_v3/model.py](research_v3/model.py)、[research_v3/explore.py](research_v3/explore.py) 和 [research_v2/preprocessing.py](research_v2/preprocessing.py)。",
        "",
        "## Bonus：后续方法尝试",
        "",
        "### 端点连接",
        "",
        f"在固定候选的六折预测上，保留孔洞的短距离端点连接从 {_pct(endpoint_base):.4f}% 变为 {_pct(endpoint_best['metrics']['accuracy']):.4f}%（+{_pct(endpoint_best['metrics']['accuracy']-endpoint_base):.4f} 个百分点）。这项图像处理尝试带来小幅准确率变化。",
        "",
        "### 固定十二特征条件 CPT 共享",
        "",
        "门控消融保持十二项特征及其状态、α=1 和原 DAG 不变；在预先指定的父状态下，把子特征 CPT 行跨十类汇总共享，使该条件因子在类别间相同。预声明 38 配置：原始 DAG 18 项，两个替代 DAG 各 10 项；替代 DAG 的变化均相对各自未门控基线。Ru/BL 联合配置根据单项结果后续提出，仍属同一训练集上的探索。",
        "",
        "| 配置 | Accuracy | Macro F1 | 净改正（相对基线） |",
        "|---|---:|---:|---:|",
        f"| 无门控 BN | {_pct(original['metrics']['accuracy']):.4f}% | {_pct(original['metrics']['macro_f1']):.4f}% | 0 |",
        f"| 上部单孔偏上时共享 Ru | {_pct(ru['metrics']['accuracy']):.4f}% | {_pct(ru['metrics']['macro_f1']):.4f}% | {ru['paired_vs_group_ungated']['corrected']-ru['paired_vs_group_ungated']['regressed']} |",
        f"| 上半区凹口朝下时共享 BL | {_pct(bl['metrics']['accuracy']):.4f}% | {_pct(bl['metrics']['macro_f1']):.4f}% | {bl['paired_vs_group_ungated']['corrected']-bl['paired_vs_group_ungated']['regressed']} |",
        f"| 后续组合：Ru@H=1 与 BL@BU=3 | {_pct(combo['accuracy']):.4f}% | {_pct(combo['macro_f1']):.4f}% | {combo_counts['net_corrected']} |",
        "",
        f"单门控的 Accuracy 与 Macro F1 均上升：Ru 配置净增 {ru['paired_vs_group_ungated']['corrected']-ru['paired_vs_group_ungated']['regressed']} 个正确预测，LogLoss/Brier 为 {ru['log_loss']:.6f}/{ru['brier_score']:.6f}，自由参数 709→{ru['free_parameter_count_shared']}；BL 配置净增 {bl['paired_vs_group_ungated']['corrected']-bl['paired_vs_group_ungated']['regressed']} 个，LogLoss 略升至 {bl['log_loss']:.6f}，Brier 略降至 {bl['brier_score']:.6f}，自由参数 709→{bl['free_parameter_count_shared']}。BL 门控配对改正 {bl['paired_vs_group_ungated']['corrected']}、回退 {bl['paired_vs_group_ungated']['regressed']}，McNemar p=0.001547；0、1、3、9 类召回略降。",
        "",
        f"初轮 38 项中，原 DAG 的最佳配置是在 BU=3（上半区凹口开口朝下）时共享 BL CPT。该状态覆盖 1,545/60,000 个样本（2.575%），这些样本的 BL 因子在十类间相同。组合配置达到 {_pct(combo['accuracy']):.4f}% Accuracy、{_pct(combo['macro_f1']):.4f}% Macro F1；相对原基线改正 {combo_counts['corrected']}、回退 {combo_counts['regressed']}、净增 {combo_counts['net_corrected']}（{combined['delta_pp_vs_original_candidate']:+.4f} 个百分点）。六折准确率均高于基线，0、1、3 类召回略降；LogLoss/Brier 从 {original['log_loss']:.6f}/{original['brier_score']:.6f} 降至 {combined['log_loss']:.6f}/{combined['brier_score']:.6f}，自由参数 709→646。至少一个条件触发 6,270/60,000 样本（10.45%），两个条件同时触发 293 个。",
        "",
        "![门控最佳候选与原基线混淆矩阵](figures/core_gating_confusions.png)",
        "",
        "图 10. 初轮最佳单门控 BL@BU=3 与固定十二特征基线的混淆矩阵。",
        "",
        "![门控对各类错误单元的变化](figures/core_gating_error_changes.png)",
        "",
        "图 11. 同一单门控配置的错误计数变化，用于观察不同数字对上的收益和回退。",
        "",
        "门控结果作为 Bonus 研究扩展展示，课程采用方式待与助教确认。正文分类器仍为固定十二特征、H→Ru 与 BU→BL 的无门控 BN。",
        "",
        "### 交互演示与手写样本采集",
        "",
        "中文界面展示首选与次选、十类概率，以及每项特征的测量状态、启用情况和对两候选的对数分数差。图 12 使用上述十二特征联合门控扩展；每次书写后可用 0–9 平铺单选按钮填写真实标签并保存原始笔迹、识别图像与预测记录。清空画板会重置标签。界面从 [ui/main.py](ui/main.py) 直接用 Python 启动，使用说明见 [docs/UI_USAGE.md](docs/UI_USAGE.md)。",
        "",
        "![中文手写识别界面实际运行截图](ui/assets/preview.png)",
        "",
        "图 12. 实际运行的手写界面；图中的模型概率对应当前单个输入，个人书写表现由保存的真实标签样本另行统计。",
        "",
    ]
    return "\n".join(lines)

def render(root: Path, initial_path: Path, refined_path: Path, gating_path: Path,
           combined_path: Path, endpoint_path: Path,
           train_mnist: Path | None = None) -> Path:
    root = root.resolve()
    run_root = (root / "assignment2" / "runs").resolve()
    paths = [Path(p).resolve() for p in (initial_path, refined_path, gating_path, combined_path, endpoint_path)]
    for path in paths:
        path.relative_to(run_root)
    initial_path, refined_path, gating_path, combined_path, endpoint_path = paths
    initial = _read_summary(initial_path)
    refined = _read_summary(refined_path)
    gating = _read_summary(gating_path)
    combined = _read_summary(combined_path)
    endpoint = _read_summary(endpoint_path)
    if len(gating.get("results", ())) != 38:
        raise ValueError("Bonus report expects the 38 predeclared gate configurations")
    if combined.get("stage") != "post-hoc exploratory train-only interaction check":
        raise ValueError("expected the separate follow-up two-gate interaction check")
    candidate_record = next(r for r in refined["results"] if r["name"] == "shape_core_H_Ru")
    if tuple(candidate_record["features"]) != FEATURES and set(candidate_record["features"]) != set(FEATURES):
        raise ValueError("saved selected feature schema differs from fixed 12-feature candidate")
    if tuple(gating["features"]) != FEATURES or tuple(combined["features"]) != FEATURES:
        raise ValueError("gate results do not use the fixed 12-feature matrix")
    controls = json.loads((refined_path / "controls.json").read_text(encoding="utf-8"))
    if controls.get("official_test_opened") is not False or controls.get("features") != list(FEATURES):
        raise ValueError("same-feature controls must be train-only and use the selected schema")

    truth, pred, recomputed = _load_prediction(refined_path, candidate_record)
    base_truth = np.asarray(truth)
    refine_lookup = {r["name"]: r for r in refined["results"]}
    mx_base_record = refine_lookup.get("shape_core_10")
    mx_record = refine_lookup.get("shape_core_MX")
    if mx_base_record is None or mx_record is None:
        raise ValueError("MX comparison requires saved shape_core_10 and shape_core_MX predictions")
    expected_core = ["V", "L", "K", "Ru", "Rl", "H", "BU", "BL", "DU", "DL"]
    expected_edges = [["BU", "BL"], ["DU", "DL"]]
    if mx_base_record.get("features") != expected_core or mx_record.get("features") != expected_core + ["MX"]:
        raise ValueError("saved MX comparison does not match the fixed ten-feature core")
    if mx_base_record.get("edges") != expected_edges or mx_record.get("edges") != expected_edges:
        raise ValueError("saved MX comparison DAG differs from the documented BU→BL, DU→DL pair")
    mx_truth, mx_base_pred, mx_base_metrics = _load_prediction(
        refined_path, mx_base_record, expected_truth=base_truth)
    mx_truth2, mx_pred, mx_metrics = _load_prediction(
        refined_path, mx_record, expected_truth=base_truth)
    if not np.array_equal(mx_truth, mx_truth2):
        raise ValueError("ten-feature and MX predictions do not share aligned labels")
    moment_cells = {}
    for actual, predicted in ((8, 9), (3, 5), (6, 0), (2, 3)):
        base_count = int(np.count_nonzero((mx_truth == actual) & (mx_base_pred == predicted)))
        mx_count = int(np.count_nonzero((mx_truth2 == actual) & (mx_pred == predicted)))
        moment_cells[(actual, predicted)] = (base_count, mx_count)
    if moment_cells != {(8, 9): (241, 213), (3, 5): (224, 200),
                        (6, 0): (61, 46), (2, 3): (268, 280)}:
        raise ValueError("saved MX confusion cells differ from the documented evidence")
    moment_control = {"base_accuracy": mx_base_metrics["accuracy"],
                      "mx_accuracy": mx_metrics["accuracy"], "cells": moment_cells}
    nb_record = controls["results"]["NB"]
    nb_truth, nb_pred, _ = _load_prediction(refined_path, nb_record, expected_truth=base_truth)
    baseline_model = initial["baseline"]
    if baseline_model["n"] != len(truth) or baseline_model["confusion_matrix"] != initial["baseline"]["confusion_matrix"]:
        raise ValueError("old feature baseline is not aligned with the candidate sample count")
    if not np.isclose(recomputed["accuracy"], candidate_record["metrics"]["accuracy"], atol=1e-12, rtol=0):
        raise ValueError("main candidate metric verification failed")
    gate_lookup = {(r["group"], r["name"]): r for r in gating["results"]}
    baseline_gate = gate_lookup[("primary_original", "ungated")]
    gate_truth, gate_pred, _ = _load_prediction(gating_path, baseline_gate, expected_truth=base_truth)
    if not np.array_equal(gate_pred, pred):
        raise ValueError("primary gate baseline does not reproduce the fixed main candidate")
    combined_record = {"predictions": combined["predictions"],
                       "predictions_sha256": combined["predictions_sha256"],
                       "metrics": combined["metrics"]}
    _load_prediction(combined_path, combined_record, expected_truth=base_truth)
    endpoint_record = max((r for r in endpoint["results"] if r.get("model") == "shape_core_full"),
                          key=lambda r: r["metrics"]["accuracy"])
    _load_prediction(endpoint_path, endpoint_record, expected_truth=base_truth)

    figure_dir = root / "assignment2" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name in ("candidate_dag.png", "feature_design_examples.png",
                 "core_gating_confusions.png", "core_gating_error_changes.png"):
        destination = figure_dir / name
        if destination.is_file():
            continue
        source = root / "assignment2" / "research_v3" / "figures" / name
        if not source.is_file():
            raise ValueError(f"required final report figure is missing: {destination}")
        shutil.copyfile(source, destination)
    _plot_pipeline(figure_dir / "fixed12_pipeline.png")
    _plot_confusion(candidate_record["metrics"], figure_dir / "fixed12_confusion.png",
                    "固定十二特征 BN：六折验证混淆矩阵")
    _plot_confusion(nb_record["metrics"], figure_dir / "fixed12_nb_confusion.png",
                    "固定十二特征 NB：六折验证混淆矩阵")
    _plot_comparison(nb_record["metrics"], candidate_record["metrics"],
                     figure_dir / "fixed12_comparison.png")
    _plot_per_class(candidate_record["metrics"], figure_dir / "fixed12_per_class_metrics.png")
    _plot_moment_control(mx_base_pred, mx_pred, base_truth,
                         figure_dir / "fixed12_moment_control.png")
    examples_path = figure_dir / "fixed12_error_examples.png"
    if train_mnist is not None:
        _plot_error_examples(Path(train_mnist).resolve(), base_truth, pred, examples_path)
    elif not examples_path.is_file():
        raise ValueError("error-example figure is missing; provide --train-mnist with the external MNIST directory")
    output = root / "assignment2" / "report.md"
    markdown = _render_markdown(root, initial, refined, controls, candidate_record,
                                baseline_gate, gating, combined, endpoint, moment_control)
    output.write_text(markdown, encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    parser.add_argument("--refined", type=Path, default=DEFAULT_REFINED)
    parser.add_argument("--gating", type=Path, default=DEFAULT_GATING)
    parser.add_argument("--combined", type=Path, default=DEFAULT_COMBINED)
    parser.add_argument("--endpoint", type=Path, default=DEFAULT_ENDPOINT)
    parser.add_argument("--train-mnist", type=Path,
                        help="explicit external MNIST directory; reads only training IDX to rebuild error-example figure")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    values = []
    for value in (args.initial, args.refined, args.gating, args.combined, args.endpoint):
        values.append(value if value.is_absolute() else root / value)
    output = render(root, *values, train_mnist=args.train_mnist)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
