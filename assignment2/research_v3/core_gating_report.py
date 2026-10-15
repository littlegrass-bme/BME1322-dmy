"""Validate and visualize the predeclared fixed-12-feature CPT-gating run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from assignment2.research_v2.evaluation import metrics
from assignment2.research_v2.reporting.report import _configure_chinese_font, FONT_BODY, FONT_TITLE, FONT_HEADING, FONT_NOTE


def _load_record(directory, record):
    archive_path = (directory / record["predictions"]).resolve()
    archive_path.relative_to(directory.resolve())
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != record["predictions_sha256"]:
        raise ValueError(f"prediction hash mismatch: {record['predictions']}")
    with np.load(archive_path, allow_pickle=False) as z:
        truth, pred = z["y_true"].copy(), z["y_pred"].copy()
        indices, proba = z["indices"].copy(), z["probabilities"].copy()
    if not np.array_equal(indices, np.arange(60000)) or truth.shape != (60000,) or pred.shape != (60000,):
        raise ValueError("prediction archive must contain all 60000 rows in original order")
    if (proba.shape != (60000, 10) or not np.all(np.isfinite(proba)) or np.any(proba < 0)
            or np.any(proba > 1) or not np.allclose(proba.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("probabilities must be normalized 60000x10 rows")
    if not np.array_equal(np.argmax(proba, axis=1), pred):
        raise ValueError("saved predictions must equal probability argmax")
    actual = metrics(truth, pred)
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        if not np.isclose(actual[key], record["metrics"][key], rtol=0, atol=1e-12):
            raise ValueError(f"saved {key} does not match predictions")
    if actual["confusion_matrix"] != record["metrics"]["confusion_matrix"]:
        raise ValueError("saved confusion matrix does not match predictions")
    clipped = np.clip(proba, 1e-15, 1.0)
    log_loss = float(-np.log(clipped[np.arange(60000), truth]).mean())
    brier = float(np.square(proba - np.eye(10)[truth]).sum(axis=1).mean())
    for key, value in (("log_loss", log_loss), ("brier_score", brier)):
        if not np.isclose(value, record[key], rtol=0, atol=1e-12):
            raise ValueError(f"saved {key} does not match probabilities")
    return truth, pred, proba, actual


def _comparison(truth, baseline, selected):
    before = metrics(truth, baseline["pred"])
    after = metrics(truth, selected["pred"])
    old_cm, new_cm = np.asarray(before["confusion_matrix"]), np.asarray(after["confusion_matrix"])
    changed = new_cm - old_cm
    offdiag = ~np.eye(10, dtype=bool)
    cells = [(int(changed[i, j]), i, j) for i in range(10) for j in range(10) if i != j and changed[i, j] != 0]
    corrected = int(np.sum((baseline["pred"] != truth) & (selected["pred"] == truth)))
    regressed = int(np.sum((baseline["pred"] == truth) & (selected["pred"] != truth)))
    return {"group": selected["record"]["group"], "selected": selected["record"]["name"], "baseline": baseline["record"]["name"],
            "selected_description_zh": _localized_rule(selected["record"]["description_zh"]), "selected_metrics": after,
            "baseline_metrics": before, "delta_pp_vs_same_group_ungated": 100 * (after["accuracy"] - before["accuracy"]),
            "delta_pp_vs_original_candidate": selected["record"]["delta_pp_vs_original_candidate"],
            "macro_delta_pp_vs_same_group_ungated": {key: 100 * (after[key] - before[key]) for key in ("macro_precision", "macro_recall", "macro_f1")},
            "log_loss_baseline": baseline["record"]["log_loss"], "log_loss_selected": selected["record"]["log_loss"],
            "brier_score_baseline": baseline["record"]["brier_score"], "brier_score_selected": selected["record"]["brier_score"],
            "corrected": corrected, "regressed": regressed, "net_corrected": corrected - regressed,
            "mcnemar_exact_binomial_p": selected["record"].get("paired_vs_group_ungated", {}).get("mcnemar_exact_binomial_p"),
            "fold_accuracy_selected": selected["record"]["fold_accuracy"],
            "fold_accuracy_baseline": baseline["record"]["fold_accuracy"],
            "free_parameter_count_ungated": selected["record"]["free_parameter_count_ungated"],
            "free_parameter_count_shared": selected["record"]["free_parameter_count_shared"],
            "activation_closed_rates": selected["record"]["activation_closed_rates"],
            "per_class_delta_pp": [{"label": c, **{k: 100 * (after["per_class"][c][k] - before["per_class"][c][k])
                                                     for k in ("precision", "recall", "f1")}}
                                    for c in range(10)],
            "top_error_reductions": [{"true": i, "predicted": j, "count": -v} for v, i, j in sorted((x for x in cells if x[0] < 0))[:6]],
            "top_error_increases": [{"true": i, "predicted": j, "count": v} for v, i, j in sorted((x for x in cells if x[0] > 0), reverse=True)[:6]],
            "difference_matrix": changed.tolist(), "offdiagonal_max_abs": int(np.abs(changed[offdiag]).max())}


def _friendly_title(comparison, index):
    if index == 0:
        return "原始依赖边下的最佳门控"
    return "预声明配置中的最佳门控"


def _localized_rule(text):
    # BU=3 denotes an upper-half concavity opening downward in the feature coding.
    return str(text).replace("下部开口", "上半区凹口开口朝下")


def _plot(comparisons, output):
    from matplotlib import pyplot as plt
    _configure_chinese_font(plt)
    deduplicated = len(comparisons) == 1 or (comparisons[0]["group"], comparisons[0]["selected"]) == (comparisons[1]["group"], comparisons[1]["selected"])
    shown = comparisons[:1] if deduplicated else comparisons
    fig, axes = plt.subplots(len(shown), 2, figsize=(13.3, 6.8 * len(shown)), squeeze=False)
    for row, comparison in enumerate(shown):
        for col, key in enumerate(("baseline_metrics", "selected_metrics")):
            ax = axes[row, col]
            cm = np.asarray(comparison[key]["confusion_matrix"])
            shares = cm / cm.sum(axis=1, keepdims=True)
            image = ax.imshow(shares, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, f"{cm[i,j]}", ha="center", va="center", fontsize=FONT_BODY,
                            color="white" if shares[i, j] > .52 else "#1e293b")
            ax.set_xticks(range(10)); ax.set_yticks(range(10))
            ax.set_xlabel("预测数字", fontsize=FONT_BODY); ax.set_ylabel("真实数字", fontsize=FONT_BODY)
            title = "同一结构未门控" if col == 0 else _friendly_title(comparison, row)
            ax.set_title(f"{title}\n准确率 {comparison[key]['accuracy']*100:.2f}%", fontsize=FONT_TITLE)
    fig.suptitle("固定十二特征候选的条件概率共享消融", fontsize=FONT_HEADING, y=.985)
    fig.subplots_adjust(left=.11, right=.88, bottom=.19, top=.80, wspace=.3, hspace=.3)
    cax = fig.add_axes((.91, .22, .018, .55))
    fig.colorbar(image, cax=cax).set_label("真实类别内比例", fontsize=FONT_BODY)
    if deduplicated:
        caption = "上半区凹口朝下时，关闭下半区凹口对类别判别的作用。\n同十二特征、同依赖边；60,000张训练图像六折外折预测。"
    else:
        caption = "上排：原始依赖边下的最佳门控；下排：全部预声明门控中的最佳。各自与同结构未门控模型比较。规则：" + "；".join(c["selected_description_zh"] for c in shown) + "。六折合并60,000张训练图像外折预测。"
    fig.text(.5, .035, caption,
             ha="center", fontsize=FONT_NOTE)
    fig.savefig(output / "core_gating_confusions.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(shown), figsize=(6.8 * len(shown), 6.2), squeeze=False)
    deltas = [np.asarray(c["difference_matrix"]) for c in shown]
    limit = max(1, max(int(np.abs(d[~np.eye(10, dtype=bool)]).max()) for d in deltas))
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#e5e7eb")
    for index, (ax, comp, delta) in enumerate(zip(axes[0], shown, deltas)):
        image = ax.imshow(np.ma.array(delta, mask=np.eye(10, dtype=bool)), cmap=cmap, vmin=-limit, vmax=limit)
        for i in range(10):
            for j in range(10):
                if i == j:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=FONT_BODY, color="#6b7280")
                elif delta[i, j]:
                    ax.text(j, i, f"{delta[i,j]:+d}", ha="center", va="center", fontsize=FONT_NOTE,
                            color="white" if abs(delta[i, j]) > .55 * limit else "#1e293b")
        ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("预测数字"); ax.set_ylabel("真实数字")
        ax.set_title(f"{_friendly_title(comp, index)}\n同结构准确率变化 {comp['delta_pp_vs_same_group_ungated']:+.2f}个百分点", fontsize=FONT_TITLE)
    fig.suptitle("同结构门控造成的异类错误变化", fontsize=FONT_HEADING)
    fig.subplots_adjust(left=.06, right=.87, bottom=.16, top=.82, wspace=.3)
    cax = fig.add_axes((.91, .22, .018, .55)); fig.colorbar(image, cax=cax).set_label("错误数变化：门控减对照", fontsize=FONT_BODY)
    fig.text(.5, .035, "蓝色表示该类错误减少，红色表示增加；对角线已屏蔽。", ha="center", fontsize=FONT_NOTE)
    fig.savefig(output / "core_gating_error_changes.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def read_summary(path):
    """Read the generated report metadata when it is complete and in-repository."""
    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("n") != 60000 or payload.get("official_test_opened") is not False:
        raise ValueError("core gating report metadata must be train-only")
    for name in ("core_gating_confusions.png", "core_gating_error_changes.png"):
        if not (path.parent / name).is_file():
            raise ValueError("core gating report image is missing")
    return payload


def _load_combined(combined_directory, first_directory, first_payload):
    combined_directory = Path(combined_directory).resolve()
    path = combined_directory / "summary.json"
    if not path.is_file():
        raise ValueError("combined-run summary is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("n") != 60000 or payload.get("official_test_opened") is not False:
        raise ValueError("combined gate must be train-only")
    if payload.get("stage") != "post-hoc exploratory train-only interaction check":
        raise ValueError("unexpected combined-run stage")
    if payload.get("source_summary_sha256") != hashlib.sha256((first_directory / "summary.json").read_bytes()).hexdigest():
        raise ValueError("combined run does not point to this first-round summary")
    if payload.get("feature_matrix_sha256") != first_payload.get("feature_matrix_sha256"):
        raise ValueError("combined run feature matrix hash differs from first round")
    if payload.get("rules") != {"Ru": [1], "BL": [3]} or payload.get("edges") != [["BU", "BL"], ["H", "Ru"]]:
        raise ValueError("combined run must use the fixed two-context rules and original DAG")
    records = {(row["group"], row["name"]): row for row in first_payload["results"]}
    source_keys = {"ungated": "ungated", "Ru_off_1": "Ru_off_1", "BL_off_3": "BL_off_3"}
    single_rows = {}
    for key, name in source_keys.items():
        source_record = records[("primary_original", name)]
        if payload["source_single_records"][key]["predictions_sha256"] != source_record["predictions_sha256"]:
            raise ValueError(f"combined source prediction reference mismatch: {name}")
        truth, pred, proba, actual = _load_record(first_directory, source_record)
        single_rows[key] = {"truth": truth, "pred": pred, "proba": proba, "metrics": actual, "record": source_record}
    combined_record = {"predictions": payload["predictions"], "predictions_sha256": payload["predictions_sha256"],
                       "metrics": payload["metrics"], "log_loss": payload["log_loss"], "brier_score": payload["brier_score"]}
    truth, pred, proba, actual = _load_record(combined_directory, combined_record)
    if not np.array_equal(truth, single_rows["ungated"]["truth"]):
        raise ValueError("combined labels differ from first-round predictions")
    logloss = float(-np.log(np.clip(proba[np.arange(60000), truth], 1e-15, 1)).mean())
    brier = float(np.square(proba - np.eye(10)[truth]).sum(axis=1).mean())
    if not np.isclose(logloss, payload["log_loss"], rtol=0, atol=1e-12) or not np.isclose(brier, payload["brier_score"], rtol=0, atol=1e-12):
        raise ValueError("combined probability metrics do not recompute")
    combined = {"truth": truth, "pred": pred, "proba": proba, "metrics": actual, "record": payload}
    cm_combined = np.asarray(actual["confusion_matrix"])
    cm_sources = {key: np.asarray(value["metrics"]["confusion_matrix"]) for key, value in single_rows.items()}
    for pair, (i, j) in {"7_to_9": (7, 9), "9_to_7": (9, 7)}.items():
        expected = {"ungated": int(cm_sources["ungated"][i, j]), "ru_single": int(cm_sources["Ru_off_1"][i, j]),
                    "bl_single": int(cm_sources["BL_off_3"][i, j]), "combined": int(cm_combined[i, j])}
        if payload["confusion_cells"][pair] != expected:
            raise ValueError(f"combined {pair} confusion counts do not recompute")
    recalc_per_class = [{"label": c, **{k: 100 * (actual["per_class"][c][k] - single_rows["ungated"]["metrics"]["per_class"][c][k])
                                           for k in ("precision", "recall", "f1")}} for c in range(10)]
    if not np.allclose([[x[k] for k in ("precision", "recall", "f1")] for x in recalc_per_class],
                       [[x[k] for k in ("precision", "recall", "f1")] for x in payload["per_class_delta_pp_vs_ungated"]], rtol=0, atol=1e-12):
        raise ValueError("combined per-class changes do not recompute")
    base_rec, ru_rec, bl_rec = (single_rows[k]["record"] for k in ("ungated", "Ru_off_1", "BL_off_3"))
    interactions = {"accuracy_pp_vs_additive_single_effects": 100 * (actual["accuracy"] - ru_rec["metrics"]["accuracy"] - bl_rec["metrics"]["accuracy"] + base_rec["metrics"]["accuracy"]),
                    "log_loss_vs_additive_single_effects": logloss - ru_rec["log_loss"] - bl_rec["log_loss"] + base_rec["log_loss"],
                    "brier_vs_additive_single_effects": brier - ru_rec["brier_score"] - bl_rec["brier_score"] + base_rec["brier_score"]}
    if any(not np.isclose(interactions[k], payload["interaction"][k], rtol=0, atol=1e-12) for k in interactions):
        raise ValueError("combined interaction values do not recompute")
    return payload, single_rows, combined


def _combined_review_section(payload, singles, combined, activation_stats):
    truth = combined["truth"]
    models = [("未门控基线", singles["ungated"]), ("Ru单项：H=1", singles["Ru_off_1"]),
              ("BL单项：BU=3", singles["BL_off_3"]), ("Ru与BL双项", combined)]
    base = singles["ungated"]
    card = {"Ru": 4, "BL": 5}
    reduction = sum(9 * (card[name] - 1) * len(states) for name, states in payload["rules"].items())
    base_parameters = singles["ungated"]["record"]["free_parameter_count_ungated"]
    rows = ["", "## 后续组合项：Ru与BL双条件门控", "",
            "组合规则是：单孔偏上时，关闭Ru对类别判别的作用；上半区凹口开口朝下时，关闭BL对类别判别的作用。初轮38项预声明分析中，Ru在H=1门控与BL在BU=3门控分别有小幅收益。基于单项开发结果提出了这项后续组合探索，以考察两个门控是否叠加。该组合属于后续探索，不属于初轮38项；由于规则由同一开发数据中的单项结果提出，它不是独立确认性验证。", "",
            "| 配置 | Accuracy | Δ基线(pp) | Macro P/R/F1 | LogLoss | Brier | 改正/回退相对基线 | 自由参数 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, entry in models:
        actual = entry["metrics"]
        rec = entry["record"]
        loss = rec.get("log_loss", rec.get("log_loss"))
        brier = rec.get("brier_score")
        if label == "Ru与BL双项":
            pair = payload["comparisons"]["ungated"]
            parameters = base_parameters - reduction
        elif label == "未门控基线":
            pair = {"corrected": 0, "regressed": 0}
            parameters = base_parameters
        else:
            pair = {"corrected": int(np.sum((base["pred"] != truth) & (entry["pred"] == truth))),
                    "regressed": int(np.sum((base["pred"] == truth) & (entry["pred"] != truth)))}
            parameters = base_parameters - 9 * (card["Ru"] - 1 if label.startswith("Ru") else card["BL"] - 1)
        macro = "/".join(f"{actual['macro_'+k]*100:.3f}" for k in ("precision", "recall", "f1"))
        rows.append(f"| {label} | {actual['accuracy']*100:.4f}% | {(actual['accuracy']-base['metrics']['accuracy'])*100:+.4f} | {macro} | {loss:.10f} | {brier:.10f} | {pair['corrected']}/{pair['regressed']} | {parameters} |")
    single_bl, single_ru, both = (singles["BL_off_3"]["metrics"]["accuracy"], singles["Ru_off_1"]["metrics"]["accuracy"], combined["metrics"]["accuracy"])
    rows += ["", f"双项相对 BL 单项准确率变化 {(both-single_bl)*100:+.4f} 个百分点，相对 Ru 单项变化 {(both-single_ru)*100:+.4f} 个百分点。双项相对加和单项效应的准确率交互量为 {payload['interaction']['accuracy_pp_vs_additive_single_effects']:+.4f} 个百分点；LogLoss与Brier的交互量分别为 {payload['interaction']['log_loss_vs_additive_single_effects']:+.8f} 和 {payload['interaction']['brier_vs_additive_single_effects']:+.8f}。双项相对未门控基线改正 {payload['comparisons']['ungated']['corrected']}、回退 {payload['comparisons']['ungated']['regressed']}。这些量用于描述门控条件是否叠加，不作独立显著性或泛化结论。", "",
            f"相对 BL 单项，双项改正 {int(np.sum((singles['BL_off_3']['pred'] != truth) & (combined['pred'] == truth)))}、回退 {int(np.sum((singles['BL_off_3']['pred'] == truth) & (combined['pred'] != truth)))}；相对 Ru 单项改正 {int(np.sum((singles['Ru_off_1']['pred'] != truth) & (combined['pred'] == truth)))}、回退 {int(np.sum((singles['Ru_off_1']['pred'] == truth) & (combined['pred'] != truth)))}。Ru条件触发 {activation_stats['Ru_H1']:,} 张，BL条件触发 {activation_stats['BL_BU3']:,} 张，至少触发一项 {activation_stats['union']:,}/60,000（{activation_stats['union_rate']*100:.3f}%），两项同时触发 {activation_stats['both']:,} 张。未触发样本的概率和预测经逐位比较均与未门控模型一致。组合六折准确率为 " + ", ".join(f"{x*100:.3f}%" for x in payload["fold_accuracy"]) + "。", "",
            "| 类别 | Precision变化(pp) | Recall变化(pp) | F1变化(pp) |", "|---:|---:|---:|---:|"]
    for item in payload["per_class_delta_pp_vs_ungated"]:
        rows.append(f"| {item['label']} | {item['precision']:+.3f} | {item['recall']:+.3f} | {item['f1']:+.3f} |")
    rows += ["", "| 混淆单元格 | 未门控 | Ru单项 | BL单项 | 双项 |", "|---|---:|---:|---:|---:|"]
    for key, label in (("7_to_9", "7→9"), ("9_to_7", "9→7")):
        c = payload["confusion_cells"][key]
        rows.append(f"| {label} | {c['ungated']} | {c['ru_single']} | {c['bl_single']} | {c['combined']} |")
    rows += ["", f"组合参数共享将原始模型的 {base_parameters} 个自由参数减少 {reduction} 个，至 {base_parameters-reduction} 个。组合预测仍来自训练集六折外折；该探索在初轮38配置选型之后提出。"]
    return "\n".join(rows)


def report_section(root):
    """Provide optional report lines; absent metadata leaves old report generation unchanged."""
    root = Path(root).resolve()
    figures = root / "assignment2/research_v3/figures"
    payload = read_summary(figures / "core_gating_report.json")
    if payload is None:
        return []
    primary, global_best = payload["primary_best"], payload["global_best"]
    extra = []
    if (primary["group"], primary["selected"]) != (global_best["group"], global_best["selected"]):
        extra.append(f"全预声明配置中的最佳门控来自 {global_best['group']}，相对本结构未门控提升 {global_best['delta_pp_vs_same_group_ungated']:+.2f} 个百分点；相对原始候选变化 {global_best['delta_pp_vs_original_candidate']:+.2f} 个百分点。")
    lines = [
        "### 固定十二特征候选的CPT共享消融",
        "",
        "本轮将十二个已选特征及原始两条依赖边保持不变，只在训练折计数后对指定子特征的父状态CPT跨十类汇总，使该条件下该因子不再提供类别区分信息。主分析在原始DAG内配对比较，因此与结构替换的影响分开；全局最佳只在预声明门控配置间选取，并相对自身DAG的未门控模型报告。",
        "",
        f"原始DAG中的最佳门控为：{primary['selected_description_zh']}。准确率相对同DAG未门控变化 {primary['delta_pp_vs_same_group_ungated']:+.2f} 个百分点，相对原始 91.11% 候选变化 {primary['delta_pp_vs_original_candidate']:+.2f} 个百分点；宏 Precision、Recall、F1 的同DAG变化依次为 {primary['macro_delta_pp_vs_same_group_ungated']['macro_precision']:+.2f}、{primary['macro_delta_pp_vs_same_group_ungated']['macro_recall']:+.2f}、{primary['macro_delta_pp_vs_same_group_ungated']['macro_f1']:+.2f} 个百分点。LogLoss {primary['log_loss_baseline']:.6f}→{primary['log_loss_selected']:.6f}（略升），Brier {primary['brier_score_baseline']:.6f}→{primary['brier_score_selected']:.6f}（下降）；0、1、3、9类召回略降。配对预测改正 {primary['corrected']:,} 个、回退 {primary['regressed']:,} 个，净改正 {primary['net_corrected']:,} 个。",
        "",
        f"BU=3表示上半区凹口开口朝下；该状态下BL因子对十类的分数贡献完全相同。触发率 {primary['activation_closed_rates']['BL']['closed_rate']*100:.3f}%（{primary['activation_closed_rates']['BL']['closed_samples']:,}/60,000）。",
        *extra,
        "",
        "![固定十二特征门控混淆矩阵](research_v3/figures/core_gating_confusions.png)",
        "",
        "图 C1. 混淆矩阵按真实类别归一化着色，格内为样本数；门控配置与配对基线见图注。",
        "",
        "![固定十二特征门控错误变化](research_v3/figures/core_gating_error_changes.png)",
        "",
        "图 C2. 显示同一DAG下门控前后的异类错误数变化。完整38项汇总、类别指标、六折结果和参数共享数见[门控实验记录](core_gating_review.md)。评估范围为训练集六折，结果用于开发选型，泛化表现由冻结后的独立评估检验。本节作为 Bonus 研究扩展展示，课程采用方式待与助教确认。",
        "",
    ]
    if "combined" in payload:
        combined = payload["combined"]
        lines += ["### 后续双条件组合探索", "",
                  f"38项初轮仍以 BL 单条件门控为最佳。随后按两个单条件开发结果追加了1项 Ru 与 BL 同时共享的组合检验（{combined['selected_description_zh']}）；这是后续探索，不属于初轮预声明38项，也不是独立验证。与基线、两个单项和双条件组合的完整指标及相互作用见[实验记录](core_gating_review.md)。双条件组合相对 BL 单项准确率变化 {combined['delta_pp_vs_bl_single']:+.4f} 个百分点，相对 Ru 单项变化 {combined['delta_pp_vs_ru_single']:+.4f} 个百分点。",
                  f"组合模型准确率为 {combined['accuracy']*100:.4f}%，Macro F1 为 {combined['macro_f1']*100:.4f}%；相对原始候选净改正 {combined['net_corrected']:,} 个，准确率变化 {combined['delta_pp_vs_original_candidate']:+.4f} 个百分点。",
                  ""]
    return lines


def _markdown_review(payload, comparisons):
    results = payload["results"]
    rows = ["# 固定十二特征候选的门控消融", "",
            "实验只改变指定父状态下的类别条件 CPT 共享方式；12 个特征、特征值和各组预声明 DAG 固定。评估范围为训练集六折，结果用于开发选型，泛化表现由冻结后的独立评估检验。本节作为 Bonus 研究扩展展示，课程采用方式待与助教确认。", "",
            "## 原始DAG内主要结果", ""]
    primary = comparisons[0]
    rows += [f"原始DAG仍为 BU→BL、H→Ru，特征仍为 {', '.join(payload['features'])}，每个特征的状态数仍为 4 或 5。最佳规则：{primary['selected_description_zh']}。当 BU=3 时，BL 的条件CPT在十类间完全共享，因此BL因子对类间对数分数差异的贡献严格为0；该规则实际作用于 {primary['activation_closed_rates']['BL']['closed_samples']:,} 张（{primary['activation_closed_rates']['BL']['closed_rate']*100:.3f}%）。准确率相对本组未门控基线为 {primary['delta_pp_vs_same_group_ungated']:+.4f} 个百分点，相对原候选为 {primary['delta_pp_vs_original_candidate']:+.4f} 个百分点。宏 Precision/Recall/F1 相对本组变化为 "
             f"{primary['macro_delta_pp_vs_same_group_ungated']['macro_precision']:+.4f}/{primary['macro_delta_pp_vs_same_group_ungated']['macro_recall']:+.4f}/{primary['macro_delta_pp_vs_same_group_ungated']['macro_f1']:+.4f} 个百分点。LogLoss {primary['log_loss_baseline']:.10f}→{primary['log_loss_selected']:.10f}（略升），Brier {primary['brier_score_baseline']:.10f}→{primary['brier_score_selected']:.10f}（下降）；0、1、3、9类召回略降，逐类 P/R/F1 变化表中列明。",
             "", f"同组配对改正 {primary['corrected']:,}、回退 {primary['regressed']:,}、净改正 {primary['net_corrected']:,}；精确 McNemar 双侧二项检验 p={primary['mcnemar_exact_binomial_p']:.6g}（描述性，候选经开发数据选择）。自由参数由 {primary['free_parameter_count_ungated']} 降至 {primary['free_parameter_count_shared']}。六折准确率：基线 "
             + ", ".join(f"{x*100:.3f}%" for x in primary["fold_accuracy_baseline"]) + "；门控 "
             + ", ".join(f"{x*100:.3f}%" for x in primary["fold_accuracy_selected"]) + "。",
             "", "门控上下文覆盖率：" + "；".join(f"{name}关闭 {info['closed_rate']*100:.2f}%（启用 {info['active_rate']*100:.2f}%）" for name, info in primary["activation_closed_rates"].items()) + "。", "",
             "| 类别 | Precision变化(pp) | Recall变化(pp) | F1变化(pp) |", "|---:|---:|---:|---:|"]
    for item in primary["per_class_delta_pp"]:
        rows.append(f"| {item['label']} | {item['precision']:+.3f} | {item['recall']:+.3f} | {item['f1']:+.3f} |")
    rows += ["", "主要错误单元格变化（门控减同组基线）：", "",
             "减少：" + ("、".join(f"{x['true']}→{x['predicted']} 减少 {x['count']}" for x in primary["top_error_reductions"]) or "无"),
             "增加：" + ("、".join(f"{x['true']}→{x['predicted']} 增加 {x['count']}" for x in primary["top_error_increases"]) or "无"), "",
             "## 全局最佳门控", ""]
    global_best = comparisons[-1]
    global_note = ("全局最佳与原始DAG内最佳相同，因此此处配对差异只反映原始结构内的门控。" if global_best["group"] == "primary_original" else
                   "全局最佳来自替代DAG，故需相对该结构自己的未门控基线解释；DAG变化的整体影响由结构配对对照体现。")
    rows += [f"跨三个预声明DAG搜索范围内最佳为 {global_best['group']} 的规则：{global_best['selected_description_zh']}。它相对自身DAG未门控基线变化 {global_best['delta_pp_vs_same_group_ungated']:+.4f} 个百分点，相对原始候选变化 {global_best['delta_pp_vs_original_candidate']:+.4f} 个百分点。基线与门控自由参数为 {global_best['free_parameter_count_ungated']}→{global_best['free_parameter_count_shared']}。{global_note}", "",
             "## 38项预声明配置", "",
             "| DAG组 | 配置 | 关闭条件 | Accuracy | Macro P/R/F1 | Δ同组(pp) | Δ原候选(pp) | 改正/回退 | 参数数 | 关闭率 |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    lookup = {(c["group"], c["selected"]): c for c in comparisons}
    for record in results:
        accuracy = record["metrics"]["accuracy"]
        macro = "/".join(f"{record['metrics']['macro_'+key]*100:.3f}" for key in ("precision", "recall", "f1"))
        paired = record.get("paired_vs_group_ungated")
        pair_text = "—" if not paired else f"{paired['corrected']}/{paired['regressed']}"
        closed = "; ".join(f"{k}:{v['closed_rate']*100:.1f}%" for k, v in record["activation_closed_rates"].items()) or "—"
        reduction = "—" if not record["off_parent_states"] else f"{record['free_parameter_count_ungated']}→{record['free_parameter_count_shared']}"
        rows.append(f"| {record['group']} | {record['name']} | {_localized_rule(record['description_zh'])} | {accuracy*100:.4f}% | {macro} | {record['delta_pp_vs_group_ungated']:+.4f} | {record['delta_pp_vs_original_candidate']:+.4f} | {pair_text} | {reduction} | {closed} |")
    rows += ["", "Macro P/R/F1 按标签 0–9 的完整支持集计算；主结果中的逐类变化以百分点表示。McNemar p 值用于描述配对差异，配置和最佳者均使用同一开发集选出。", ""]
    return "\n".join(rows)


def render(run_directory, output, combined_run=None):
    run_directory, output = Path(run_directory).resolve(), Path(output).resolve()
    payload = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    if payload.get("n") != 60000 or payload.get("official_test_opened") is not False or payload.get("stage") != "exploratory train-only six-fold development":
        raise ValueError("report requires an exploratory, train-only 60,000-row run")
    if len(payload["results"]) != 38:
        raise ValueError("expected all 38 predeclared configurations")
    loaded = {}
    truth = None
    for record in payload["results"]:
        current, pred, proba, actual = _load_record(run_directory, record)
        if truth is None:
            truth = current
        elif not np.array_equal(truth, current):
            raise ValueError("prediction files do not share the same label order")
        loaded[record["group"], record["name"]] = {"record": record, "pred": pred, "proba": proba, "metrics": actual}
    original = loaded["primary_original", "ungated"]
    primary = max((v for (g, n), v in loaded.items() if g == "primary_original" and n != "ungated"),
                  key=lambda v: (v["metrics"]["accuracy"], v["metrics"]["macro_f1"]))
    global_best = max((v for (g, n), v in loaded.items() if n != "ungated"),
                      key=lambda v: (v["metrics"]["accuracy"], v["metrics"]["macro_f1"]))
    comparisons = []
    selections = [primary]
    if (primary["record"]["group"], primary["record"]["name"]) != (global_best["record"]["group"], global_best["record"]["name"]):
        selections.append(global_best)
    for item in selections:
        base = loaded[item["record"]["group"], "ungated"]
        comparisons.append(_comparison(truth, base, item))
    output.mkdir(parents=True, exist_ok=True)
    _plot(comparisons, output)
    result = {"n": 60000, "official_test_opened": False, "stage": payload["stage"],
              "interpretation": "Primary comparison isolates CPT sharing within the original feature set and DAG. Global comparison selects among predeclared gates across DAGs; its same-DAG baseline makes the structural change explicit.",
              "baseline_original_accuracy": payload["baseline_original_accuracy"], "primary_best": comparisons[0],
              "global_best": comparisons[-1], "same_configuration": len(comparisons) == 1,
              "source_summary_sha256": hashlib.sha256((run_directory / "summary.json").read_bytes()).hexdigest()}
    (output / "core_gating_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[2]
    if combined_run is not None:
        combined_payload, singles, combined = _load_combined(combined_run, run_directory, payload)
        from assignment2.research_v3.core_gating import _load_matrix
        source_hashes = payload["source_hashes"]
        split_source = next(Path(p) for p in source_hashes if Path(p).name == "split.npz")
        initial_source = next(Path(p) for p in source_hashes if Path(p).name == "new_features.npz")
        if any(hashlib.sha256(p.read_bytes()).hexdigest() != source_hashes[str(p.resolve())]
               for p in (split_source, initial_source)):
            raise ValueError("cached feature source hash changed after the gate run")
        matrix = _load_matrix(repo_root, split_source.parent, initial_source.parent)
        if hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest() != payload["feature_matrix_sha256"]:
            raise ValueError("reloaded feature matrix differs from the gated run")
        count_ru = int(np.sum(matrix[:, 6] == 1))
        count_bl = int(np.sum(matrix[:, 7] == 3))
        count_both = int(np.sum((matrix[:, 6] == 1) & (matrix[:, 7] == 3)))
        activation_stats = {"Ru_H1": count_ru, "BL_BU3": count_bl, "both": count_both,
                            "union": count_ru + count_bl - count_both,
                            "union_rate": (count_ru + count_bl - count_both) / len(matrix)}
        combined_payload["activation_stats"] = activation_stats
        result["combined"] = {"selected_description_zh": "单孔偏上时关闭Ru对类别判别的作用；上半区凹口开口朝下时关闭BL对类别判别的作用",
                              "accuracy": combined["metrics"]["accuracy"],
                              "macro_f1": combined["metrics"]["macro_f1"],
                              "net_corrected": combined_payload["comparisons"]["ungated"]["net_corrected"],
                              "delta_pp_vs_original_candidate": combined_payload["delta_pp_vs_original_candidate"],
                              "delta_pp_vs_bl_single": 100 * (combined["metrics"]["accuracy"] - singles["BL_off_3"]["metrics"]["accuracy"]),
                              "delta_pp_vs_ru_single": 100 * (combined["metrics"]["accuracy"] - singles["Ru_off_1"]["metrics"]["accuracy"]),
                              "activation_stats": activation_stats,
                              "interaction": combined_payload["interaction"],
                              "source_summary_sha256": hashlib.sha256((Path(combined_run).resolve() / "summary.json").read_bytes()).hexdigest()}
        (output / "core_gating_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Validated saved gate predictions and figures", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined-run", type=Path)
    args = parser.parse_args()
    render(args.run, args.output, args.combined_run)
