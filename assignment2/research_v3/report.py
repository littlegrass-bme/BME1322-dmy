"""Generate the single report from saved development and final-test results.

This module never fits models. The official-test summary is mandatory; raw test
images are read only when --test-mnist is explicitly supplied to create the
final-test error-example figure.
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
PRIMARY_EDGES = model.FEATURE_EDGES
DEFAULT_INITIAL = Path("assignment2/runs/v3/feature-study-20261013")
DEFAULT_REFINED = Path("assignment2/runs/v3/feature-refine-20261013")
DEFAULT_GATING = Path("assignment2/runs/v3/core-gating-20261015")
DEFAULT_COMBINED = Path("assignment2/runs/v3/core-gating-combined-20261015")
DEFAULT_ENDPOINT = Path("assignment2/runs/v3/endpoint-repair-20261013-v1")
DEFAULT_FINAL = Path("assignment2/runs/v3/final-fixed12-20261015")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_sha256(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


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


def _read_final_summary(directory: Path):
    path = directory / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"正式测试结果缺失：{path}。先运行固定十二特征完整测试评估，再生成报告。"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "stage": "final-test", "official_test_opened": True, "n": 10_000,
        "train_samples": 60_000, "gates": [], "alpha": 1.0,
    }
    for key, value in required.items():
        if payload.get(key) != value:
            raise ValueError(f"正式测试 summary 字段 {key} 应为 {value!r}，实际为 {payload.get(key)!r}")
    if payload.get("features") != list(FEATURES):
        raise ValueError("正式测试使用的特征顺序与固定十二特征不一致")
    if payload.get("feature_cardinalities") != list(model.FEATURE_CARDINALITIES):
        raise ValueError("正式测试特征状态数与固定十二特征不一致")
    saved_edges = payload.get("feature_edges", ())
    if len(saved_edges) != len(PRIMARY_EDGES) or {tuple(edge) for edge in saved_edges} != set(PRIMARY_EDGES):
        raise ValueError("正式测试 DAG 边与固定无门控 BN 不一致")
    if (not _is_sha256(payload.get("configuration_sha256"))
            or not isinstance(payload.get("configuration"), str)
            or not payload["configuration"]):
        raise ValueError("正式测试 summary 缺少冻结配置及其 SHA-256")
    config_path = (directory / payload["configuration"]).resolve()
    config_path.relative_to(directory.resolve())
    if not config_path.is_file() or _sha256(config_path) != payload["configuration_sha256"]:
        raise ValueError("正式测试冻结配置缺失或 SHA-256 校验失败")
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    if (configuration.get("stage") != "final-test"
            or configuration.get("dataset") != "MNIST"
            or configuration.get("training_samples") != 60_000
            or configuration.get("features") != list(FEATURES)
            or configuration.get("feature_cardinalities") != list(model.FEATURE_CARDINALITIES)
            or {tuple(edge) for edge in configuration.get("feature_edges", ())} != set(PRIMARY_EDGES)
            or configuration.get("gates") != [] or configuration.get("alpha") != 1.0
            or configuration.get("official_test_split") != "official_test"
            or configuration.get("models", {}).get("NB")
            != "NaiveBayesClassifier(alpha=1.0, pixel threshold >128)"
            or configuration.get("models", {}).get("BN")
            != "BayesNetClassifier(fixed 12-feature CPT model)"
            or not _is_sha256(configuration.get("train_feature_matrix_sha256"))
            or configuration.get("train_feature_matrix_sha256")
            != payload.get("train_feature_matrix_sha256")):
        raise ValueError("冻结配置内容与固定十二特征无门控正式评估不一致")
    if set(payload.get("results", {})) != {"NB", "BN"}:
        raise ValueError("正式测试必须同时包含课程像素 NB 和固定十二特征 BN")
    if payload.get("training_data", {}).get("samples") != 60_000:
        raise ValueError("正式评估摘要未记录完整 60,000 张训练集")
    archive_name = payload.get("training_feature_archive")
    archive_hash = payload.get("training_feature_archive_sha256")
    if (not isinstance(archive_name, str) or not archive_name
            or not _is_sha256(archive_hash)):
        raise ValueError("正式评估摘要缺少 BN 训练特征矩阵存档")
    archive_path = (directory / archive_name).resolve()
    archive_path.relative_to(directory.resolve())
    if not archive_path.is_file() or _sha256(archive_path) != archive_hash:
        raise ValueError("BN 训练特征存档缺失或 SHA-256 校验失败")
    with np.load(archive_path, allow_pickle=False) as saved:
        train_features = saved["features"]
        if train_features.shape != (60_000, len(FEATURES)):
            raise ValueError("BN 训练特征存档的形状与 60,000×12 不一致")
        matrix_hash = hashlib.sha256(
            np.ascontiguousarray(train_features, dtype=np.uint8).tobytes(order="C")
        ).hexdigest()
    if not _is_sha256(payload.get("train_feature_matrix_sha256")):
        raise ValueError("正式评估摘要缺少训练特征矩阵 SHA-256")
    if matrix_hash != payload["train_feature_matrix_sha256"]:
        raise ValueError("BN 训练特征矩阵与正式评估记录中的摘要不一致")
    return payload


def _plot_confusion(summary: dict, destination: Path, title: str, *, expected_n=60000):
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    matrix = np.asarray(summary["confusion_matrix"], dtype=np.int64)
    if matrix.shape != (10, 10) or matrix.sum() != expected_n:
        raise ValueError(f"confusion matrix must contain all {expected_n:,} predictions")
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
    figure, axis = plt.subplots(figsize=(11.2, 4.8))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 5.1)
    axis.axis("off")
    boxes = [
        (0.25, 1.95, 2.0, 1.05, "28×28 灰度输入", "课程 MNIST 图像"),
        (3.4, 3.15, 2.7, 1.1, "像素 Bernoulli NB", "784 个二值像素\n阈值 >128"),
        (3.4, 0.7, 2.7, 1.1, "基础图像处理", "前景裁切、比例缩放\n灰度质心居中"),
        (6.8, 0.7, 2.6, 1.1, "十二个离散形态特征", "A,V,L,K,Ru,Rl,H\nBU,BL,DU,DL,MX"),
        (10.0, 0.7, 1.85, 1.1, "固定无门控 BN", "Y→全部特征\nH→Ru；BU→BL"),
    ]
    for x, y, w, h, title, detail in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                               facecolor="#eaf1f8", edgecolor="#52708f", linewidth=1.3)
        axis.add_patch(patch)
        axis.text(x + w / 2, y + 0.68, title, ha="center", va="center", fontsize=FONT_TITLE,
                  fontweight="bold", color="#203449")
        axis.text(x + w / 2, y + 0.28, detail, ha="center", va="center", fontsize=FONT_NOTE,
                  color="#34495e")
    branch_x = 2.75
    axis.plot((2.25, branch_x), (2.475, 2.475), color="#52697e", linewidth=1.5)
    axis.plot((branch_x, branch_x), (1.25, 3.7), color="#52697e", linewidth=1.5)
    for y in (3.7, 1.25):
        axis.annotate("", xy=(3.4, y), xytext=(branch_x, y),
                      arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": "#52697e"})
    for start, end in ((6.1, 6.8), (9.4, 10.0)):
        axis.annotate("", xy=(end - 0.05, 1.25), xytext=(start + 0.05, 1.25),
                      arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": "#52697e"})
    axis.text(6.0, 4.75, "两种课程分类器分别使用原始像素与固定形态特征输入",
              ha="center", va="center", fontsize=FONT_BODY, color="#34495e")
    axis.text(6.0, 0.2, "特征前景阈值 >64；A 至 H 的几何支路移除面积 <3 的八连通小块；各 CPT 使用 Laplace α=1。",
              ha="center", va="center", fontsize=FONT_NOTE, color="#52697e")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_comparison(nb_metrics: dict, candidate_metrics: dict, destination: Path,
                     *, title="正式测试集准确率"):
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    values = [100 * nb_metrics["accuracy"], 100 * candidate_metrics["accuracy"]]
    names = ["像素朴素贝叶斯 NB", "十二特征贝叶斯网络 BN"]
    colors = ["#66c2a5", "#fc8d62"]
    figure, axis = plt.subplots(figsize=(8.8, 3.6))
    bars = axis.barh(names, values, color=colors, height=0.58)
    axis.set_xlim(0, 100)
    axis.set_xlabel("准确率（%）", fontsize=FONT_BODY)
    axis.set_title(title, fontsize=FONT_TITLE, pad=14)
    axis.tick_params(axis="x", labelsize=FONT_NOTE)
    axis.tick_params(axis="y", labelsize=FONT_BODY)
    axis.grid(axis="x", color="#d7dee7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(value - 1.2, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%",
                  ha="right", va="center", fontsize=FONT_BODY, color="#1f2937")
    figure.tight_layout(rect=(0.03, 0.02, 0.96, 0.96))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _plot_per_class(metrics_record: dict, destination: Path,
                    *, title="固定十二特征 BN：逐类正式测试指标"):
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
    axis.set_title(title, fontsize=FONT_TITLE, pad=12)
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
                          color="#7895b2", label="10特征 BN")
    bars_mx = axis.barh(positions + height / 2, mx_counts, height=height,
                        color="#e08b62", label="10特征 BN + MX")
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(left=0, right=max(base_counts + mx_counts) * 1.22)
    axis.set_xlabel("错误样本数", fontsize=FONT_BODY)
    axis.set_ylabel("错误类别", fontsize=FONT_BODY)
    axis.tick_params(labelsize=FONT_BODY)
    axis.grid(axis="x", color="#d7dee7", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    for bars in (bars_base, bars_mx):
        for bar in bars:
            value = int(bar.get_width())
            axis.text(value + 3, bar.get_y() + bar.get_height() / 2, str(value),
                      ha="left", va="center", fontsize=FONT_BODY, color="#243447")
    figure.suptitle("十特征核心加入 MX 前后的错误数", fontsize=FONT_TITLE, y=0.98)
    figure.legend(handles=(bars_base, bars_mx), labels=("10特征 BN", "10特征 BN + MX"),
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


def _plot_test_error_examples(test_data_dir: Path, truth: np.ndarray, pred: np.ndarray,
                              destination: Path):
    """Explicitly load test images only for the report's three error examples."""
    from matplotlib import pyplot as plt
    from assignment2.data_pipeline import load_official_test

    test = load_official_test(test_data_dir)
    images = np.asarray(test.X_test)
    labels = np.asarray(test.y_test)
    if labels.shape != truth.shape or not np.array_equal(labels, truth):
        raise ValueError("external official-test labels do not align with frozen prediction rows")
    matrix = np.bincount(truth.astype(int) * 10 + pred.astype(int), minlength=100).reshape(10, 10)
    np.fill_diagonal(matrix, 0)
    pairs = []
    for _ in range(3):
        cell = np.unravel_index(int(matrix.argmax()), matrix.shape)
        if matrix[cell] == 0:
            raise ValueError("official test predictions contain fewer than three distinct error pairs")
        pairs.append((int(cell[0]), int(cell[1])))
        matrix[cell] = 0
    examples = []
    for actual, guessed in pairs:
        candidates = np.flatnonzero((truth == actual) & (pred == guessed))
        if not len(candidates):
            raise ValueError(f"official test has no {actual}→{guessed} error to illustrate")
        examples.append((int(candidates[0]), actual, guessed))

    _configure_chinese_font(plt)
    figure, axes = plt.subplots(1, len(examples), figsize=(8.6, 3.7))
    for axis, (index, actual, guessed) in zip(axes, examples):
        axis.imshow(images[index].reshape(28, 28), cmap="gray", vmin=0, vmax=255,
                    interpolation="nearest")
        axis.set_title(f"真实 {actual} → 预测 {guessed}\n测试样本 {index}", fontsize=FONT_BODY)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("正式测试集中的三个高频误分类", fontsize=FONT_TITLE)
    figure.text(0.5, 0.015, "每类错误对选取其首个官方测试样本；仅用于结果解释。",
                ha="center", fontsize=FONT_NOTE)
    figure.tight_layout(rect=(0.01, 0.08, 0.99, 0.90))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _pct(value):
    return 100.0 * float(value)


def _render_markdown(root: Path, initial: dict, refined: dict, controls: dict,
                     candidate_record: dict, baseline_oof: dict, gate: dict,
                     combined: dict, endpoint: dict, moment_control: dict,
                     final_summary: dict, final_nb: dict, final_bn: dict) -> str:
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
    nb_matrix = np.asarray(final_nb["confusion_matrix"], dtype=np.int64)
    bn_matrix = np.asarray(final_bn["confusion_matrix"], dtype=np.int64)
    extra_correct = int(np.trace(bn_matrix) - np.trace(nb_matrix))
    per_class = final_bn["per_class"]
    gate_base_matrix = np.asarray(original["metrics"]["confusion_matrix"], dtype=np.int64)
    gate_bl_matrix = np.asarray(bl["metrics"]["confusion_matrix"], dtype=np.int64)

    lines = [
        "# 手写数字识别：朴素贝叶斯与手工贝叶斯网络",
        "",
        "本文以两条互补路径完成 0–9 手写数字分类：像素朴素贝叶斯（NB）直接统计 28×28 二值像素；手工贝叶斯网络（BN）则从归一化灰度图测量十二个形态特征，并通过两条预先指定的依赖边表达特征关系。报告先说明十二项特征如何描述轮廓、笔画和负空间，即笔画之间或被笔画包围的背景区域，再给出两种课程分类器在固定配置下的完整测试结果。",
        "",
        "网络结构用有向无环图（DAG）表示：节点代表变量，箭头表示条件依赖，沿箭头方向不会绕回起点；指向某节点的节点称为其父节点。条件概率表（CPT）列出父节点取不同值时，该节点各取值的概率。DAG 描述模型的依赖结构，CPT 给出这些依赖关系对应的具体概率。",
        "",
        "## 输入处理",
        "",
        "像素 NB 将原始 28×28 灰度输入按阈值 >128 转为 784 个二值像素状态。形态 BN 使用统一的基础处理：按所有非零灰度像素的外框裁切，按比例缩放使最长边为 20 像素，再以灰度质心，即按灰度值加权的笔迹中心，将笔迹放到 28×28 画布中心。随后以灰度值 >64 的前景确定外框和测量区域；A 至 H 的几何支路进一步清除面积小于 3 像素的八连通小块。",
        "",
        "墨量是测量区域内前景像素灰度值的总和，用来衡量笔迹在该区域的分布。在本文白色笔迹、黑色背景的输入中，前景像素越亮，对墨量的贡献越大。边缘方向与二阶矩也保留相应前景内的灰度作为权重；封闭背景区域由孔洞特征单独统计。前景提取与归一化是形态特征计算的固定基础步骤。",
        "",
        "![预处理与分类流程](figures/fixed12_pipeline.png)",
        "",
        "图 1. 两种分类器分别使用原始二值像素与基础处理后的形态特征；几何掩模负责轮廓/拓扑测量，灰度图保留墨量信息。",
        "",
        "## 特征定义与设计",
        "",
        "十二项特征由宽高比例、墨量分布、横截面笔画段、孔洞、区域凹口、局部笔画方向及整体二阶矩构成。每项测量划分为 4 或 5 个状态，即 4 或 5 种离散取值，直接作为分类器输入。把连续测量值按固定阈值划入不同区间的过程称为分箱。",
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
        "六折验证将 60,000 张训练图像分成六个互不重叠的子集，每轮用其中五份（50,000 张）训练、一份（10,000 张）验证，轮换六次，使每张图像恰好作为一次验证样本。各轮验证预测合并后用于方法对照；完整官方测试集另行用于评价固定方案。",
        "",
        f"在同一六折划分和十特征核心上加入 MX 后，准确率由 {_pct(moment_control['base_accuracy']):.4f}% 升至 {_pct(moment_control['mx_accuracy']):.4f}%。指定错误格中，8→9 从 {moment_control['cells'][(8, 9)][0]} 降至 {moment_control['cells'][(8, 9)][1]}，3→5 从 {moment_control['cells'][(3, 5)][0]} 降至 {moment_control['cells'][(3, 5)][1]}，6→0 从 {moment_control['cells'][(6, 0)][0]} 降至 {moment_control['cells'][(6, 0)][1]}；2→3 则从 {moment_control['cells'][(2, 3)][0]} 增至 {moment_control['cells'][(2, 3)][1]}。总体变化需结合完整分类指标评价。",
        "",
        "![增加 MX 前后的混淆格计数](figures/fixed12_moment_control.png)",
        "",
        "图 3. 每行对应一个真实类别→预测类别错误格；蓝色为十特征基线，橙色为相同核心加入 MX 后的错误数。两配置采用相同折分和 BU→BL、DU→DL 依赖边。",
        "",
        "柱越短，表示该方向的误分类越少。加入 MX 后，8→9、3→5、6→0 的橙色柱变短，2→3 的橙色柱变长，说明整体矩对不同字形的区分作用存在差异。这组对照的整体准确率上升，同时呈现了局部错误增加的代价。",
        "",
        "## 分类方法",
        "",
        "### 课程朴素贝叶斯：784 个二值像素",
        "",
        "将第 j 个像素按灰度阈值 >128 编码为 bⱼ∈{0,1}。给定类别 Y 后，像素状态条件独立：",
        "",
        r"$$P(Y=y\mid b_1,\ldots,b_{784}) \propto P(Y=y)\prod_{j=1}^{784}P(b_j\mid Y=y).$$",
        "",
        "训练计数使用 Laplace 平滑 α=1，相当于给每种状态的计数加 1，为训练中尚未出现的状态保留非零概率。像素取值 b 的条件概率为 (Nᵧⱼᵦ+α)/(Nᵧ+2α)，每个像素有两个状态；类别先验 P(Y) 表示观察图像前各数字出现的概率，也按十类计数平滑。预测将 784 项似然乘积改写为对数和，取分数最高的类别：",
        "",
        r"$$\log P(Y=y)+\sum_{j=1}^{784}\log P(b_j\mid Y=y).$$",
        "",
        "该基线直接利用像素位置与前景状态，呈现课程朴素贝叶斯在像素级条件独立假设下的识别表现。",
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
        "BN 的联合分布按 DAG 分解为 P(Y)×P(Ru|Y,H)×P(BL|Y,BU)×其余 P(Xᵢ|Y)。各 CPT 按父状态分组计数并使用 α=1 Laplace 平滑；预测仍使用类别先验与所有已观测特征因子的对数联合分数。与使用相同十二特征的朴素模型相比，BN 仅在预先指定的两处放宽特征条件独立假设，其他条件分解保持一致。",
        "",
        "## 完整测试结果",
        "",
        "特征、状态切点、网络结构和 α 在读取官方测试集前固定。下表报告完整 10,000 张 MNIST 官方测试集结果；像素 NB 使用原始二值像素，BN 使用本文定义的十二个特征。",
        "",
        "Accuracy（准确率）是总体预测正确的比例。对某个数字，Precision（精确率）衡量预测为该数字的样本中有多少真正属于该数字；Recall（召回率）衡量真实属于该数字的样本中有多少被正确识别。F1 是 Precision 与 Recall 的调和平均，即 2×Precision×Recall/(Precision+Recall)，用于综合衡量误报与漏识别。Macro（宏平均）表示先逐类计算相应指标，再对 0–9 十类等权平均，使每类数字具有相同权重；Macro F1 是十类 F1 的平均。",
        "",
        "| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "|---|---:|---:|---:|---:|",
        f"| 课程朴素贝叶斯（784 像素） | {_pct(final_nb['accuracy']):.4f}% | {_pct(final_nb['macro_precision']):.4f}% | {_pct(final_nb['macro_recall']):.4f}% | {_pct(final_nb['macro_f1']):.4f}% |",
        f"| 固定十二特征 BN（H→Ru、BU→BL） | {_pct(final_bn['accuracy']):.4f}% | {_pct(final_bn['macro_precision']):.4f}% | {_pct(final_bn['macro_recall']):.4f}% | {_pct(final_bn['macro_f1']):.4f}% |",
        "",
        "![两种模型官方测试准确率](figures/fixed12_comparison.png)",
        "",
        "图 5. 课程像素 NB 与固定十二特征 BN 的官方测试集准确率。",
        "",
        f"固定十二特征 BN 的准确率为 {_pct(final_bn['accuracy']):.2f}%，相对像素 NB 的 {_pct(final_nb['accuracy']):.2f}% 提高 {_pct(final_bn['accuracy']-final_nb['accuracy']):.2f} 个百分点。在相同的 {final_summary['n']:,} 张测试图像中，预测正确数由 {int(np.trace(nb_matrix)):,} 张增至 {int(np.trace(bn_matrix)):,} 张，即多识别正确 {extra_correct} 张。",
        "",
        "![BN 官方测试混淆矩阵](figures/fixed12_confusion.png)",
        "",
        "图 6. BN 官方测试混淆矩阵；行是真实类别，列是预测类别，格内为 10,000 个样本的计数，颜色按真实类别归一化。",
        "",
        "混淆矩阵的对角线表示正确分类，非对角线表示误分类。颜色越深，表示该真实类别中落入该格的比例越高；各格的原始计数同时给出对应样本数。",
        "",
        f"BN 最突出的单向错误是 2→3（{bn_matrix[2, 3]} 张）、9→4（{bn_matrix[9, 4]} 张）和 3→7（{bn_matrix[3, 7]} 张）。其中 3→7 与 7→3 合计 {bn_matrix[3, 7]+bn_matrix[7, 3]} 张，表明 3 与 7 是主要的相互混淆对，后续误分类样例进一步展示这些字形的特征状态。",
        "",
        "![像素 NB 官方测试混淆矩阵](figures/fixed12_nb_confusion.png)",
        "",
        "图 7. 课程像素 NB 的官方测试混淆矩阵。",
        "",
        f"像素 NB 的突出错误集中在 4→9（{nb_matrix[4, 9]} 张）、5→3（{nb_matrix[5, 3]} 张）和 8→3（{nb_matrix[8, 3]} 张）。前两个错误格在 BN 中分别为 {bn_matrix[4, 9]} 张和 {bn_matrix[5, 3]} 张，说明两种模型在这些数字对上的识别表现有明显差异；两张矩阵共同补充了总体准确率之外的错误分布。",
        "",
        "![BN 逐类指标](figures/fixed12_per_class_metrics.png)",
        "",
        "图 8. BN 在十类上的 Precision、Recall、F1 横向分组条形图；横轴从 75% 起以展示类间差异。",
        "",
        f"Recall 较低的数字是 3（{_pct(per_class[3]['recall']):.2f}%）、9（{_pct(per_class[9]['recall']):.2f}%）和 8（{_pct(per_class[8]['recall']):.2f}%），说明这些真实数字更容易被分到其他类别。Precision 较低的预测类别是 3（{_pct(per_class[3]['precision']):.2f}%）、9（{_pct(per_class[9]['precision']):.2f}%）和 7（{_pct(per_class[7]['precision']):.2f}%），说明预测为这些数字的样本更容易混入其他数字。",
        "",
        f"数字 3 的 F1 最低，为 {_pct(per_class[3]['f1']):.2f}%，同时反映了漏识别和接收其他数字误报的困难；数字 1 的 F1 为 {_pct(per_class[1]['f1']):.2f}%，其 Precision 与 Recall 都较高，综合识别表现较好。F1 便于同时观察这两方面，而整体准确率可能掩盖个别数字的薄弱之处。",
        "",
        f"在同一十二特征六折验证结构对照中，特征 NB 的准确率为 {_pct(nb['accuracy']):.4f}%，加入 H→Ru 与 BU→BL 两条依赖边的 BN 为 {_pct(chosen['accuracy']):.4f}%。这组对照只用于说明网络结构对相同特征输入的作用；课程主结果中的 NB 是 784 像素模型。",
        "",
        "### 误分类样例",
        "",
        "![官方测试误分类样例](figures/fixed12_test_error_examples.png)",
        "",
        "图 9. 三个高频真实类别→预测类别组合的官方测试误分类样例。",
        "",
        "固定训练 CPT 的逐因子对数项说明了各样本的类别倾向。测试样本 199（2→3）中，BU=4、BL=4 均表示上下区域向左开口，L=0（小于 −0.15）；L 与 BL 因子支持 3，K=0（小于 0.25）支持 2，合并分数偏向 3。",
        "",
        "测试样本 92（9→4）中，阈值前景下上环呈开放结构，H=0、BU=1（上部凹口朝上）；这两项因子支持 4，V 与 K 因子支持 9，合并分数偏向 4。",
        "",
        "测试样本 30（3→7）中，V=3（墨迹偏上）、DU=0（方向混合）、DL=4（右上斜）。V 因子强烈支持 7，K 与 DU 因子支持 3，合并分数偏向 7。三个预测均与冻结 BN 预测记录一致；样例索引对应官方测试集。",
        "",
        "## 讨论",
        "",
        f"同十二特征的六折结构对照中，增加 H→Ru 和 BU→BL 后，BN 准确率由 {_pct(nb['accuracy']):.4f}% 升至 {_pct(chosen['accuracy']):.4f}%。完整测试中的课程基线比较则使用 784 像素 NB 与十二特征 BN。DAG 两条边表达类别条件下的孔洞—上部截面、上部—下部凹口关系。",
        "",
        "离散表示便于计数和平滑，其分辨率由固定切点决定；相邻连续值可能落入不同状态，端点和连笔位置则需要更细的几何描述。书写风格也会改变同一数字的轮廓。后续改进可围绕具体混淆对提出少量具有明确语义的特征或依赖边，并以新的独立评估检验整体收益，同时检查各类召回的变化。",
        "",
        "MNIST 标准书写与鼠标书写在笔画比例、连续性和连接方式上存在分布差异。界面保存的个人样本可结合人工标签单独统计，以补充标准测试集结果。",
        "",
        "## 配置与所用数据",
        "",
        "固定候选使用 60,000 张 MNIST 训练图像训练；正式评估使用独立官方测试集 10,000 张图像。测试评估前保存了特征、状态数、两条 DAG 边、无门控设置、α=1 及训练特征矩阵校验值。测试指标用于报告固定配置的最终表现。",
        "",
        "MNIST 数据使用课程 manifest 指定的[数据镜像](https://storage.googleapis.com/cvdf-datasets/mnist/)。",
        "",
        "误分类示例来自 MNIST 官方测试集，并与冻结预测文件逐行对应。方法实现见 [research_v3/model.py](research_v3/model.py)、[final_model.py](final_model.py)、[naive_bayes.py](naive_bayes.py) 和 [research_v2/preprocessing.py](research_v2/preprocessing.py)。",
        "",
        "## Bonus：后续方法尝试",
        "",
        "### 端点连接",
        "",
        f"在固定候选的六折预测上，保留孔洞的短距离端点连接从 {_pct(endpoint_base):.4f}% 变为 {_pct(endpoint_best['metrics']['accuracy']):.4f}%（+{_pct(endpoint_best['metrics']['accuracy']-endpoint_base):.4f} 个百分点）。这项图像处理尝试带来小幅准确率变化。",
        "",
        "### 固定十二特征条件 CPT 共享",
        "",
        "每组门控消融保持十二项特征的测量、状态和 α=1 固定，并与同一 DAG 的无门控基线比较。父状态满足条件时，子特征 CPT 在十类间共用同一行，因此该因子在类别分数比较中相消；条件之外仍使用原 CPT。预声明的 38 种配置包含原始及替代 DAG 下的无门控和门控结构，Ru/BL 组合则在同一训练集六折结果上进一步检查。",
        "",
        "| 配置 | Accuracy | Macro F1 | 净改正（相对基线） |",
        "|---|---:|---:|---:|",
        f"| 无门控 BN | {_pct(original['metrics']['accuracy']):.4f}% | {_pct(original['metrics']['macro_f1']):.4f}% | 0 |",
        f"| 上部单孔偏上时共享 Ru | {_pct(ru['metrics']['accuracy']):.4f}% | {_pct(ru['metrics']['macro_f1']):.4f}% | {ru['paired_vs_group_ungated']['corrected']-ru['paired_vs_group_ungated']['regressed']} |",
        f"| 上半区凹口朝下时共享 BL | {_pct(bl['metrics']['accuracy']):.4f}% | {_pct(bl['metrics']['macro_f1']):.4f}% | {bl['paired_vs_group_ungated']['corrected']-bl['paired_vs_group_ungated']['regressed']} |",
        f"| 后续组合：Ru@H=1 与 BL@BU=3 | {_pct(combo['accuracy']):.4f}% | {_pct(combo['macro_f1']):.4f}% | {combo_counts['net_corrected']} |",
        "",
        f"联合配置准确率为 {_pct(combo['accuracy']):.4f}%，Macro F1 为 {_pct(combo['macro_f1']):.4f}%；相对无门控基线改正 {combo_counts['corrected']}、回退 {combo_counts['regressed']}、净增 {combo_counts['net_corrected']}（{combined['delta_pp_vs_original_candidate']:+.4f} 个百分点）。改正表示原先预测错误的样本变为正确，回退表示原先预测正确的样本变为错误；净增是两者之差。0、1、3 类召回略降，体现门控收益与逐类召回之间的权衡。",
        "",
        f"LogLoss（对数损失）衡量模型赋给真实类别的概率，真实类别概率越低，惩罚越大；Brier 分数衡量十类预测概率与真实类别 0/1 目标的平方误差，二者均以较低为优。联合配置将 LogLoss/Brier 从 {original['log_loss']:.6f}/{original['brier_score']:.6f} 降至 {combined['log_loss']:.6f}/{combined['brier_score']:.6f}，说明这组验证样本上的整体概率预测也有所改善。自由参数，即需要独立估计的概率参数，从 709 降至 646。至少一个条件触发 6,270/60,000 个样本（10.45%），两个条件同时触发 293 个。",
        "",
        "![门控最佳候选与原基线混淆矩阵](figures/core_gating_confusions.png)",
        "",
        "图 10. 初轮最佳单门控 BL@BU=3 与固定十二特征基线的混淆矩阵，均来自训练集 60,000 张图像的六折验证预测。",
        "",
        f"这一单门控配置的主要收益集中在 7→9：错误数从 {gate_base_matrix[7, 9]} 降至 {gate_bl_matrix[7, 9]}。逐样本配对结果为改正 {bl['paired_vs_group_ungated']['corrected']} 张、回退 {bl['paired_vs_group_ungated']['regressed']} 张，净增 {bl['paired_vs_group_ungated']['net_corrected']} 个正确预测。图 10、11 展示的是同一单门控的六折对照，上表中的 Ru/BL 联合配置另行汇总。",
        "",
        "![门控对各类错误单元的变化](figures/core_gating_error_changes.png)",
        "",
        "图 11. 同一单门控配置的错误计数变化，用于观察不同数字对上的收益和回退。",
        "",
        "图中变化量定义为“门控后的错误数 − 基线错误数”：负数（蓝色）表示该方向误分类减少，正数（红色）表示增加，零表示数量持平。错误格变化描述错误在类别之间的分布，逐样本改正和回退则由配对预测另行统计。",
        "",
        f"最大的改善是 7→9 的 {gate_bl_matrix[7, 9]-gate_base_matrix[7, 9]:+d}，其余改善包括 0→9 的 {gate_bl_matrix[0, 9]-gate_base_matrix[0, 9]:+d} 和 8→9 的 {gate_bl_matrix[8, 9]-gate_base_matrix[8, 9]:+d}。增加较明显的错误包括 0→7（{gate_base_matrix[0, 7]}→{gate_bl_matrix[0, 7]}，{gate_bl_matrix[0, 7]-gate_base_matrix[0, 7]:+d}）、9→7（{gate_base_matrix[9, 7]}→{gate_bl_matrix[9, 7]}，{gate_bl_matrix[9, 7]-gate_base_matrix[9, 7]:+d}）和 1→5（{gate_base_matrix[1, 5]}→{gate_bl_matrix[1, 5]}，{gate_bl_matrix[1, 5]-gate_base_matrix[1, 5]:+d}）等，体现了总体收益与局部退步同时存在的权衡。",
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
           combined_path: Path, endpoint_path: Path, final_path: Path,
           test_mnist: Path | None = None) -> Path:
    root = root.resolve()
    run_root = (root / "assignment2" / "runs").resolve()
    paths = [Path(p).resolve() for p in (initial_path, refined_path, gating_path,
                                         combined_path, endpoint_path, final_path)]
    for path in paths:
        path.relative_to(run_root)
    initial_path, refined_path, gating_path, combined_path, endpoint_path, final_path = paths
    initial = _read_summary(initial_path)
    refined = _read_summary(refined_path)
    gating = _read_summary(gating_path)
    combined = _read_summary(combined_path)
    endpoint = _read_summary(endpoint_path)
    final_summary = _read_final_summary(final_path)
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

    if final_summary["official_test_data"].get("samples") != 10_000:
        raise ValueError("final summary does not record all 10,000 official-test samples")
    final_records = final_summary["results"]
    final_truth = None
    final_predictions = {}
    for name in ("NB", "BN"):
        final_truth, final_predictions[name], _ = _load_prediction(
            final_path, final_records[name], expected_truth=final_truth)
    final_nb_metrics = final_records["NB"]["metrics"]
    final_bn_metrics = final_records["BN"]["metrics"]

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
    _plot_confusion(final_bn_metrics, figure_dir / "fixed12_confusion.png",
                    "固定十二特征 BN：官方测试混淆矩阵", expected_n=10_000)
    _plot_confusion(final_nb_metrics, figure_dir / "fixed12_nb_confusion.png",
                    "课程像素 NB：官方测试混淆矩阵", expected_n=10_000)
    _plot_comparison(final_nb_metrics, final_bn_metrics,
                     figure_dir / "fixed12_comparison.png", title="官方测试集准确率")
    _plot_per_class(final_bn_metrics, figure_dir / "fixed12_per_class_metrics.png")
    _plot_moment_control(mx_base_pred, mx_pred, base_truth,
                         figure_dir / "fixed12_moment_control.png")
    examples_path = figure_dir / "fixed12_test_error_examples.png"
    if test_mnist is not None:
        _plot_test_error_examples(Path(test_mnist).resolve(), final_truth,
                                  final_predictions["BN"], examples_path)
    elif not examples_path.is_file():
        raise ValueError("正式测试误分类图尚未生成；提供 --test-mnist 和外部 MNIST 目录以生成")
    output = root / "assignment2" / "report.md"
    markdown = _render_markdown(root, initial, refined, controls, candidate_record,
                                baseline_gate, gating, combined, endpoint, moment_control,
                                final_summary, final_nb_metrics, final_bn_metrics)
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
    parser.add_argument("--final-run", type=Path, default=DEFAULT_FINAL,
                        help="frozen full 10,000-row official test evaluation; required, with no OOF fallback")
    parser.add_argument("--test-mnist", type=Path,
                        help="explicit external MNIST directory; reads test IDX only to rebuild final-test error examples")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    values = []
    for value in (args.initial, args.refined, args.gating, args.combined, args.endpoint,
                  args.final_run):
        values.append(value if value.is_absolute() else root / value)
    output = render(root, *values, test_mnist=args.test_mnist)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
