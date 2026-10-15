"""Paired gating confusion plots from saved, verified training-fold predictions."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

import numpy as np

from assignment2.research_v2 import analysis
from assignment2.research_v2.evaluation import metrics
from assignment2.research_v2.reporting.report import (
    _configure_chinese_font, FONT_BODY, FONT_TITLE, FONT_HEADING, FONT_NOTE,
)


def percent(summary):
    value = Decimal(str(summary["accuracy"])) * Decimal(100)
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_record(directory, name):
    payload = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if payload["n"] != 60000 or payload["official_test_opened"]:
        raise ValueError("gating plots require training-only 60,000-row predictions")
    record = next(row for row in payload["results"] if row["name"] == name)
    archive_path = (directory / record["predictions"]).resolve()
    archive_path.relative_to(directory.resolve())
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != record["predictions_sha256"]:
        raise ValueError("gating prediction hash mismatch")
    with np.load(archive_path, allow_pickle=False) as archive:
        truth, predicted = archive["y_true"].copy(), archive["y_pred"].copy()
        if not np.array_equal(archive["indices"], np.arange(60000)):
            raise ValueError("gating rows must be in original training order")
    summary = metrics(truth, predicted)
    if summary["confusion_matrix"] != record["metrics"]["confusion_matrix"]:
        raise ValueError("gating confusion matrix must match saved predictions")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        if not np.isclose(summary[key], record["metrics"][key], rtol=0, atol=1e-12):
            raise ValueError("gating aggregate metric mismatch")
    return truth, predicted, record


def pair_summary(truth, before, after, folds):
    old, new = metrics(truth, before), metrics(truth, after)
    old_cm, new_cm = np.asarray(old["confusion_matrix"]), np.asarray(new["confusion_matrix"])
    delta = new_cm - old_cm
    cells = [dict(true=a, prediction=b, before=int(old_cm[a, b]), after=int(new_cm[a, b]),
                  delta=int(delta[a, b])) for a in range(10) for b in range(10) if a != b]
    corrected = int(np.sum((before != truth) & (after == truth)))
    regressed = int(np.sum((before == truth) & (after != truth)))
    return dict(before=old, after=new,
                metric_delta_pp={key: 100 * (new[key] - old[key]) for key in
                                 ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                corrected=corrected, regressed=regressed, net_corrected=corrected - regressed,
                top_error_reductions=sorted((cell for cell in cells if cell["delta"] < 0), key=lambda cell: cell["delta"])[:6],
                top_error_increases=sorted((cell for cell in cells if cell["delta"] > 0), key=lambda cell: -cell["delta"])[:6],
                per_class_recall_delta_pp=[100 * (new["per_class"][digit]["recall"] - old["per_class"][digit]["recall"])
                                           for digit in range(10)],
                fold_accuracy_before=[float(np.mean(before[indices] == truth[indices])) for indices in folds],
                fold_accuracy_after=[float(np.mean(after[indices] == truth[indices])) for indices in folds])


def confusion_figure(pairs, output):
    from matplotlib import pyplot as plt
    _configure_chinese_font(plt)
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 11.7))
    for row, pair in enumerate(pairs):
        for column, key in enumerate(("before", "after")):
            axis = axes[row, column]
            summary = pair[key]
            counts = np.asarray(summary["confusion_matrix"])
            proportions = counts / counts.sum(axis=1, keepdims=True)
            displayed = axis.imshow(proportions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            for true in range(10):
                for predicted in range(10):
                    axis.text(predicted, true, str(int(counts[true, predicted])), ha="center", va="center",
                              fontsize=FONT_BODY, color="white" if proportions[true, predicted] > 0.5 else "#1e293b")
            axis.set_xticks(range(10))
            axis.set_yticks(range(10))
            axis.set_xlabel("预测数字")
            axis.set_ylabel("真实数字")
            title = pair["before_title"] if column == 0 else pair["after_title"]
            axis.set_title(title + f"\nAccuracy {percent(summary)}%", fontsize=FONT_TITLE)
    figure.suptitle("孔洞条件门控：同一六折的混淆矩阵", fontsize=FONT_HEADING)
    figure.subplots_adjust(left=0.055, right=0.885, bottom=0.085, top=0.91, wspace=0.28, hspace=0.28)
    color_axis = figure.add_axes((0.922, 0.19, 0.018, 0.60))
    bar = figure.colorbar(displayed, cax=color_axis)
    bar.set_label("该真实类别内的比例", fontsize=FONT_BODY)
    figure.text(0.5, 0.023, "格内为样本数；颜色按真实类别归一化。60,000 张训练图像，每张使用一次外折预测。",
                ha="center", fontsize=FONT_NOTE)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(figure)


def difference_figure(pairs, output):
    from matplotlib import pyplot as plt
    _configure_chinese_font(plt)
    deltas = [np.asarray(pair["after"]["confusion_matrix"]) - np.asarray(pair["before"]["confusion_matrix"])
              for pair in pairs]
    diagonal = np.eye(10, dtype=bool)
    maximum = max(1, max(int(np.abs(delta[~diagonal]).max()) for delta in deltas))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e7eb")
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 6.25))
    for axis, pair, delta in zip(axes, pairs, deltas):
        displayed = axis.imshow(np.ma.array(delta, mask=diagonal), cmap=cmap,
                                vmin=-maximum, vmax=maximum, interpolation="nearest")
        for true in range(10):
            for predicted in range(10):
                if true == predicted:
                    axis.text(predicted, true, "—", ha="center", va="center", fontsize=FONT_BODY, color="#6b7280")
                elif delta[true, predicted] != 0:
                    axis.text(predicted, true, f"{int(delta[true,predicted]):+d}", ha="center", va="center",
                              fontsize=FONT_BODY, color="white" if abs(delta[true, predicted]) > 0.6 * maximum else "#1e293b")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        axis.set_xlabel("预测数字")
        axis.set_ylabel("真实数字")
        axis.set_title(pair["label"] + f"\nAccuracy 变化 {pair['metric_delta_pp']['accuracy']:+.2f} 个百分点", fontsize=FONT_TITLE)
    figure.suptitle("门控后的方向性错误变化", fontsize=FONT_HEADING)
    figure.subplots_adjust(left=0.055, right=0.885, bottom=0.18, top=0.81, wspace=0.28)
    color_axis = figure.add_axes((0.922, 0.21, 0.018, 0.57))
    figure.colorbar(displayed, cax=color_axis).set_label("错误数变化：门控 − 原配置", fontsize=FONT_BODY)
    figure.text(0.5, 0.033, "蓝色表示错误减少，红色表示错误增加。灰色对角线为正确分类；空白格表示错误数保持。",
                ha="center", fontsize=FONT_NOTE)
    figure.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(figure)


def report_section(root):
    """Embed completed paired plots and their descriptive findings in Bonus."""
    figures = Path(root) / "assignment2/research_v3/figures"
    metadata = figures / "gating_summary.json"
    if not all((figures / name).is_file() for name in
               ("gating_confusion_comparison.png", "gating_confusion_changes.png", "gating_summary.json")):
        return []
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    if payload["n"] != 60000 or payload["official_test_opened"] or len(payload["pairs"]) != 2:
        raise ValueError("Bonus gating figures require two matched training-only comparisons")
    first, second = payload["pairs"]
    for pair in (first, second):
        for name in ("before", "after"):
            summary = pair[name]
            matrix = np.asarray(summary["confusion_matrix"])
            if matrix.shape != (10, 10) or matrix.sum() != 60000 or np.any(matrix < 0):
                raise ValueError("gating metadata requires complete nonnegative ten-class counts")
            if not np.isclose(np.trace(matrix) / matrix.sum(), summary["accuracy"], rtol=0, atol=1e-12):
                raise ValueError("gating metadata accuracy must match its confusion counts")
    old, new = np.asarray(second["before"]["confusion_matrix"]), np.asarray(second["after"]["confusion_matrix"])
    decline = [str(digit) for digit, value in enumerate(second["per_class_recall_delta_pp"]) if value < -1e-10]
    return [
        "![门控前后的配对混淆矩阵](research_v3/figures/gating_confusion_comparison.png)", "",
        "Bonus 图 B1. 行为真实数字，列为预测数字。上排比较原 V2 与其条件门控，下排比较凹口＋方向组合与其条件门控；格内为 60,000 张训练图像的外折样本数，颜色按真实类别归一化。两个比较均包含条件编码与依赖边的联合调整。", "",
        "![门控后的方向性错误变化](research_v3/figures/gating_confusion_changes.png)", "",
        "Bonus 图 B2. 蓝色为异类错误减少，红色为异类错误增加，灰色对角线保留正确分类的位置。差值采用门控后减去对应原配置，共用同一色标。", "",
        f"原 V2 门控改正 {first['corrected']:,} 张、回退 {first['regressed']:,} 张，净增加 {first['net_corrected']:,} 张正确预测。凹口＋方向组合门控改正 {second['corrected']:,} 张、回退 {second['regressed']:,} 张，净增加 {second['net_corrected']:,} 张。后者的 5→3 错误由 {old[5,3]} 变为 {new[5,3]}，7→4 由 {old[7,4]} 变为 {new[7,4]}，7→9 由 {old[7,9]} 变为 {new[7,9]}。数字 {'、'.join(decline)} 的召回率下降，呈现了总体收益与类别差异。", "",
        "该轮结果用于 Bonus 的条件编码研究，核心固定十二特征候选的开发结果单独展示。", "",
    ]


def render(root, development, initial, refined, output):
    root, development, initial, refined, output = [path.resolve() for path in (root, development, initial, refined, output)]
    output.relative_to(root / "assignment2/runs")
    verified = analysis.load_run(development / "results.json", stage="teacher_development",
                                source_root=root / "assignment2/research_v2")
    truth = np.empty(60000, dtype=np.uint8)
    baseline = np.empty(60000, dtype=np.uint8)
    seen = np.zeros(60000, dtype=np.uint8)
    folds = []
    for index in range(6):
        saved = verified["by_key"][(index, "N1+G+Q", "BN")]
        indices = saved["indices"]
        truth[indices], baseline[indices] = saved["y_true"], saved["y_pred"]
        seen[indices] += 1
        folds.append(indices)
    if not np.all(seen == 1):
        raise ValueError("baseline outer folds must cover all training rows once")
    gate_truth, gate, _ = load_record(refined, "hole_gate_E_J")
    compact_truth, compact, _ = load_record(initial, "compact_BU_BL_DU_DL")
    compact_gate_truth, compact_gate, _ = load_record(refined, "hole_gate_compact")
    if not all(np.array_equal(truth, other) for other in (gate_truth, compact_truth, compact_gate_truth)):
        raise ValueError("all gating comparisons must share true labels and row order")
    pairs = []
    for label, before_title, after_title, before, after in (
        ("原 V2", "原十二特征 V2", "V2 条件门控", baseline, gate),
        ("凹口＋方向组合", "凹口＋方向原组合", "凹口＋方向条件门控", compact, compact_gate),
    ):
        pair = pair_summary(truth, before, after, folds)
        pair.update(label=label, before_title=before_title, after_title=after_title)
        pairs.append(pair)
    figures = root / "assignment2/research_v3/figures"
    confusion_figure(pairs, figures / "gating_confusion_comparison.png")
    difference_figure(pairs, figures / "gating_confusion_changes.png")
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(n=60000, official_test_opened=False,
                   stage="paired visualization of saved training-fold predictions",
                   scope="conditional encoding and dependency-edge joint change", pairs=pairs)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    (output / "summary.json").write_text(serialized, encoding="utf-8")
    (figures / "gating_summary.json").write_text(serialized, encoding="utf-8")
    for pair in pairs:
        print(pair["label"], {key: pair[key] for key in ("metric_delta_pp", "corrected", "regressed", "net_corrected",
                                                         "top_error_reductions", "top_error_increases", "per_class_recall_delta_pp")}, flush=True)
    print("Wrote gating confusion figures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "initial", "refined", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.development, args.initial, args.refined, args.output)
