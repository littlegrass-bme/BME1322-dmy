"""Generate a descriptive endpoint-repair report from verified train predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from assignment2.research_v2.evaluation import metrics
from assignment2.research_v2.reporting.report import (
    _configure_chinese_font, FONT_BODY, FONT_HEADING, FONT_NOTE,
)
from assignment2.research_v3.endpoint_repair import hole_regions


CONFIG_LABELS = {
    "distance_2_preserve": "≤2 像素，保留原孔洞",
    "distance_3_preserve": "≤3 像素，保留原孔洞",
    "distance_4_preserve": "≤4 像素，保留原孔洞",
    "distance_3_unchanged": "≤3 像素，孔洞数不变",
}


def read_summary(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["n"] != 60000 or payload["official_test_opened"] or "adoption" not in payload:
        raise ValueError("completed training-only repair summary required")
    reference = None
    for row in payload["results"]:
        archive_path = (path.parent / row["predictions"]).resolve()
        archive_path.relative_to(path.parent)
        if hashlib.sha256(archive_path.read_bytes()).hexdigest() != row["predictions_sha256"]:
            raise ValueError("repair prediction hash differs from saved summary")
        with np.load(archive_path, allow_pickle=False) as archive:
            truth, predicted = archive["y_true"], archive["y_pred"]
            if not np.array_equal(archive["indices"], np.arange(payload["n"])):
                raise ValueError("repair predictions must cover every training row in order")
            if reference is not None and not np.array_equal(reference, truth):
                raise ValueError("repair variants must have identical true labels")
            reference = truth.copy()
            calculated = metrics(truth, predicted)
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            if not np.isclose(calculated[key], row["metrics"][key], rtol=0, atol=1e-12):
                raise ValueError("repair metrics must match saved predictions")
        if calculated["confusion_matrix"] != row["metrics"]["confusion_matrix"]:
            raise ValueError("repair confusion matrix must match saved predictions")
    return payload


def best_core(payload):
    return max((row for row in payload["results"] if row["model"] == "shape_core_full"),
               key=lambda row: row["metrics"]["accuracy"])


def compact_summary(payload):
    best = best_core(payload)
    before = payload["baselines"]["shape_core"]["metrics"]
    after = best["metrics"]
    delta = best["comparison"]["metric_delta_pp"]["accuracy"]
    decision = "该配置满足预设融入判据，作为预处理扩展采用。" if payload["adoption"]["eligible"] else "该阶段按综合判据保留为额外实验，主方案继续使用原始归一化输入。"
    return ("端点补线额外比较 2/3/4 像素的距离门槛与两种孔洞保护规则，使用相同的 60,000 张训练图像和六折。"
            f"当前十二特征候选在原输入上为 {100 * before['accuracy']:.4f}%，补线配置中准确率最高者为 "
            f"{100 * after['accuracy']:.4f}%（{delta:+.4f} 个百分点）。" + decision)


def example_figure(directory, tag, output):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    _configure_chinese_font(plt)
    with np.load(directory / (tag + "_examples.npz"), allow_pickle=False) as archive:
        before, after, indices = archive["before"], archive["after"], archive["indices"]
    count = min(3, len(before))
    if count == 0:
        return False
    figure, axes = plt.subplots(count, 3, figsize=(10.4, 2.7 * count + 1.0), squeeze=False)
    for row in range(count):
        original, repaired = before[row], after[row]
        protected, _ = hole_regions(original > 64)
        added = (repaired > 64) & (original <= 64)
        overlay = np.repeat((original.astype(float) / 255)[..., None], 3, axis=2)
        overlay[protected] = (0.58, 0.44, 0.75)
        overlay[added] = (0.19, 0.70, 0.42)
        axes[row, 0].imshow(original, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row, 1].imshow(repaired, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row, 2].imshow(overlay, interpolation="nearest")
        axes[row, 0].set_ylabel(f"训练样本 {int(indices[row])}", fontsize=FONT_BODY)
        for column, title in enumerate(("归一化输入", "端点连接后", "新增笔画与孔洞保护")):
            if row == 0:
                axes[row, column].set_title(title)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    figure.suptitle("短距离端点连接：形状与拓扑变化", fontsize=FONT_HEADING)
    figure.legend([Patch(color="#30b36b"), Patch(color="#9470bf")], ["新增笔画像素", "原有孔洞区域"],
                  loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0.02, 0.075, 0.99, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return True


def render(root, summary_path):
    root, summary_path = Path(root).resolve(), Path(summary_path).resolve()
    summary_path.relative_to(root / "assignment2/runs")
    payload = read_summary(summary_path)
    best = best_core(payload)
    baseline = payload["baselines"]["shape_core"]
    coverage = payload["coverage"][best["config"]]
    comparison = best["comparison"]
    discordant = comparison["corrected"] + comparison["regressed"]
    exact_pvalue = float(binomtest(comparison["corrected"], discordant, 0.5).pvalue) if discordant else 1.0
    figure_path = root / "assignment2/research_v3/figures/endpoint_repair_examples.png"
    illustrated = example_figure(summary_path.parent, best["config"], figure_path)
    lines = [
        "# 保留孔洞的端点连接：额外实验",
        "",
        compact_summary(payload).replace("完整宏指标、逐类变化、混淆结构与 G/Q 覆盖率见[端点连接额外实验](endpoint_repair_review.md)。", ""),
        "",
        "## 修复定义与评估条件",
        "",
        "在固定前景提取、等比缩放和质心居中之后，对 >64 的前景骨架寻找度为 1 的端点。端点距离采用归一化 28×28 图像上的欧氏距离；沿骨架向内最多走四步，反向向量作为端点的外延方向。两个端点的外延方向分别与连线方向夹角 ≤60° 时，生成直线补线候选。按距离、方向一致性和坐标顺序确定性排序，每张图最多接两条，各端点至多使用一次，连线内部避开其他骨架节点。",
        "",
        "补线仅增加前景，新增像素的灰度由两个端点线性插值，原有像素保持原值。孔洞采用四连通背景定义，连线完整保留所有原有孔洞像素，包括特征 H 忽略的小孔。第一种规则允许形成新的孔洞，第二种另要求连接前后孔洞总数相等。补线由图像几何决定，所有数字共用同一规则。",
        "",
        "四种几何配置在评分前声明。全部使用训练集原有六折，每折训练 50,000 张、预测 10,000 张，CPT 采用 α=1。原 V2 与当前十二特征候选的基准预测均逐样本复现；额外测试包含原 V2 全特征修复、原 V2 仅 G/Q 修复，以及当前候选全特征修复，共十二组配对比较。官方测试数据继续保持独立。",
        "",
        "融入判据同时要求准确率和三个宏指标上升、每个数字的 Precision/Recall/F1 保持或上升、六个外折准确率保持或上升、重点混淆格错误保持或减少、G/Q 可测覆盖率保持或增加，以及原前景和孔洞保护完整。配对准确率差的近似 95% 区间下界还须大于零。此区间描述固定配置的逐样本变化；候选筛选使用开发外折，泛化结论仍由冻结后的独立评估确认。",
        "",
        "## 当前十二特征候选的总体结果",
        "",
        "| 补线配置 | Accuracy | Macro Precision | Macro Recall | Macro F1 | 准确率变化（百分点） |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 原输入 | {100 * baseline['metrics']['accuracy']:.4f}% | {100 * baseline['metrics']['macro_precision']:.4f}% | {100 * baseline['metrics']['macro_recall']:.4f}% | {100 * baseline['metrics']['macro_f1']:.4f}% | 0.0000 |",
    ]
    for row in payload["results"]:
        if row["model"] == "shape_core_full":
            values = row["metrics"]
            lines.append(f"| {CONFIG_LABELS[row['config']]} | {100 * values['accuracy']:.4f}% | {100 * values['macro_precision']:.4f}% | {100 * values['macro_recall']:.4f}% | {100 * values['macro_f1']:.4f}% | {row['comparison']['metric_delta_pp']['accuracy']:+.4f} |")
    lines += [
        "",
        f"准确率最高的补线配置为 {CONFIG_LABELS[best['config']]}，改正 {comparison['corrected']} 张、回退 {comparison['regressed']} 张，净增加 {comparison['net_corrected']} 张正确预测。相对原输入，配对准确率差的近似 95% 区间为 [{comparison['paired_accuracy_95_interval_pp'][0]:+.4f}, {comparison['paired_accuracy_95_interval_pp'][1]:+.4f}] 个百分点。",
        f"考虑改变正确性的样本数较少，同时采用精确配对检验：在 {discordant} 个正确性发生改变的样本中，改正数为 {comparison['corrected']}，双侧精确 McNemar 检验 p={exact_pvalue:.5f}。两种配对诊断共同用于衡量这次小幅变化的证据强度。",
        "",
        "概率质量作为附加诊断，由每折预测概率计算；Log Loss 与多类别 Brier Score 以更小为优。",
        "",
        "| 输入 | Log Loss | Brier Score |",
        "|---|---:|---:|",
        f"| 原输入 | {baseline['metrics']['log_loss']:.6f} | {baseline['metrics']['brier_score']:.6f} |",
        f"| 准确率最高的补线配置 | {best['metrics']['log_loss']:.6f} | {best['metrics']['brier_score']:.6f} |",
        "",
        "## 修复范围与几何覆盖",
        "",
        "| 配置 | 修改图像 | 连通块减少图像 | 新增孔洞图像 | G 可测数 | Q 可测数 | 孔洞保护违反数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, values in payload["coverage"].items():
        lines.append(f"| {CONFIG_LABELS[tag]} | {values['changed_images']} | {values['components_reduced_images']} | {values['holes_increased_images']} | {values['G_measurable_after']:,} | {values['Q_measurable_after']:,} | {values['topology_violations']} |")
    lines += [
        "",
        f"原输入的 G/Q 可测数分别为 {coverage['G_measurable_before']:,}/{payload['n']:,} 与 {coverage['Q_measurable_before']:,}/{payload['n']:,}。端点补线作用于局部断裂；新增孔洞会改变 H、凹口与局部梯度，同时将部分开放路径转为闭环。G/Q 的测量仍按各自既定的开放路径和方向可靠性定义执行。",
        "",
    ]
    if illustrated:
        lines += ["![端点连接与孔洞保护示例](research_v3/figures/endpoint_repair_examples.png)", ""]
    lines += [
        "## 原 V2 与几何专用修复对照",
        "",
        "| 配置 | 原 V2 全特征修复 Accuracy | 变化（百分点） | 仅 G/Q 修复 Accuracy | 变化（百分点） |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag in payload["configs"]:
        full = next(row for row in payload["results"] if row["config"] == tag and row["model"] == "V2_full")
        geometry = next(row for row in payload["results"] if row["config"] == tag and row["model"] == "V2_geometry_only")
        lines.append(f"| {CONFIG_LABELS[tag]} | {100 * full['metrics']['accuracy']:.4f}% | {full['comparison']['metric_delta_pp']['accuracy']:+.4f} | {100 * geometry['metrics']['accuracy']:.4f}% | {geometry['comparison']['metric_delta_pp']['accuracy']:+.4f} |")
    lines += [
        "",
        f"原 V2 的基准准确率为 {100 * payload['baselines']['V2']['metrics']['accuracy']:.4f}%。几何专用修复保留原有十个特征，仅替换 G/Q 测量；全特征修复同时改变孔洞、端点、截面与墨量等观测。",
        "",
        "## 逐类表现与重点混淆",
        "",
        "下表对应当前候选中准确率最高的补线配置，变化以百分点计。",
        "",
        "| 数字 | Precision 变化 | Recall 变化 | F1 变化 |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison["per_class_delta"]:
        lines.append(f"| {row['label']} | {row['precision_delta_pp']:+.4f} | {row['recall_delta_pp']:+.4f} | {row['f1_delta_pp']:+.4f} |")
    lines += ["", "重点格由原 V2 中折算每 10,000 张错误数 >80 的方向性混淆确定，以下计数均对应当前十二特征候选。", "",
              "| 真实→预测 | 原输入 | 补线后 | 错误数变化 |", "|---|---:|---:|---:|"]
    for cell in comparison["focus_cells"]:
        lines.append(f"| {cell['true']}→{cell['prediction']} | {cell['before']} | {cell['after']} | {cell['delta']:+d} |")
    lines += ["", "| 外折 | 原输入 Accuracy | 补线后 Accuracy |", "|---|---:|---:|"]
    for index, (before, after) in enumerate(zip(baseline["fold_accuracy"], best["fold_accuracy"])):
        lines.append(f"| {index + 1} | {100 * before:.4f}% | {100 * after:.4f}% |")
    labels = {"aggregate": "总体四指标", "per_class": "每个数字表现", "folds": "各外折表现", "focus": "重点混淆格",
              "geometry": "G/Q 可测覆盖", "topology": "原前景与孔洞保护", "paired_uncertainty": "配对差值区间"}
    lines += ["", "## 综合取舍与复现", "", "| 融入判据 | 准确率最高的补线配置 |", "|---|---|"]
    for key, passed in comparison["adoption_checks"].items():
        lines.append(f"| {labels[key]} | {'满足' if passed else '保留为后续优化项'} |")
    lines += [
        "",
        "端点连接为图像修复提供了可解释的局部操作，其分类收益由全局模型、逐类指标与几何覆盖共同衡量。" +
        ("本轮配置满足全部预设判据，采用为主方案的预处理扩展。" if payload["adoption"]["eligible"] else
         "本轮结果支持将该模块保留为额外实验；主方案继续采用原始归一化图像。"),
        "",
        "实现见 [endpoint_repair.py](research_v3/endpoint_repair.py)，实验见 [repair_experiment.py](research_v3/repair_experiment.py)，本文生成器见 [repair_report.py](research_v3/repair_report.py)。预测、特征缓存、拓扑统计与配置保存在本地忽略的 " + str(summary_path.parent.relative_to(root)).replace("\\", "/") + "。本文生成时校验预测哈希并重算总体和逐类指标。",
        "",
    ]
    print("Validated saved endpoint-repair predictions and figure", figure_path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.summary)
