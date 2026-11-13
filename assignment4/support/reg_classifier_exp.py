"""辅助分析：把回归模型（Ridge、回归树）当作分类器用。

(a) 用连续预测值直接算 AUC（分数口径）；
(b) 按 0.3 / 0.5 / 0.7 / 1.0 等阈值二值化后算 accuracy / precision / recall / F1；
(c) 绘制 ROC 曲线与阈值敏感性曲线。

所有回归分数都是**折外**预测（每折只用训练折拟合），与 SVM 的折外分数口径一致。
概览行（AUC）用五折折外拼接；阈值行同样基于折外预测，因此是可比的。
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

from .utils import (
    RANDOM_SEED,
    evaluate_classifier_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
    make_pipeline,
)
from . import viz
from .utils import ensure_utf8_stdout

ensure_utf8_stdout()

viz.apply_style()


ASSIGNMENT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ASSIGNMENT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = RANDOM_SEED
THRESHOLDS = [0.3, 0.5, 0.7, 1.0]


def _regression_oof(X, y_reg, cv, model, scale: bool) -> np.ndarray:
    oof = np.zeros(len(y_reg), dtype=float)
    for train_idx, test_idx in cv:
        pipe = make_pipeline(model, scale=scale)
        pipe.fit(X[train_idx], y_reg[train_idx])
        oof[test_idx] = pipe.predict(X[test_idx])
    return oof


def _threshold_table(y_cls: np.ndarray, scores: np.ndarray, thresholds=THRESHOLDS) -> List[Dict[str, float]]:
    rows = []
    for th in thresholds:
        b = (scores >= th).astype(int)
        rows.append({
            "threshold": float(th),
            "accuracy": float(accuracy_score(y_cls, b)),
            "precision": float(precision_score(y_cls, b, zero_division=0)),
            "recall": float(recall_score(y_cls, b, zero_division=0)),
            "f1": float(f1_score(y_cls, b, zero_division=0)),
            "n_pred_positive": int(b.sum()),
        })
    return rows


def run_regression_as_classifier(
    data_dir: str = None,
    ridge_alpha: float = 10.0,
    tree_depth: int = 3,
    svm_linear_C: float = 0.01,
    svm_rbf_C: float = 1.0,
    svm_rbf_gamma: float = 0.01,
) -> Dict[str, object]:
    data_path = find_data_dir(data_dir)
    X, y_cls, y_reg, _ = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    svm_lin = evaluate_classifier_detailed(
        SVC(kernel="linear", C=svm_linear_C), X, y_cls, cv, scale=True)
    svm_rbf = evaluate_classifier_detailed(
        SVC(kernel="rbf", C=svm_rbf_C, gamma=svm_rbf_gamma), X, y_cls, cv, scale=True)

    oof_ridge = _regression_oof(X, y_reg, cv, Ridge(alpha=ridge_alpha), scale=True)
    oof_tree = _regression_oof(
        X, y_reg, cv, DecisionTreeRegressor(max_depth=tree_depth, random_state=SEED), scale=False)

    auc_ridge = float(roc_auc_score(y_cls, oof_ridge))
    auc_tree = float(roc_auc_score(y_cls, oof_tree))

    ridge_stats = _threshold_table(y_cls, oof_ridge)
    tree_stats = _threshold_table(y_cls, oof_tree)

    print("=" * 78)
    print(">>> 讨论题 3：回归模型改造为分类器")
    print("=" * 78)
    print(f"Linear SVM (C={svm_linear_C:g})        : 折均值 AUC={svm_lin['fold_mean']['auc']:.4f} "
          f"Acc={svm_lin['fold_mean']['accuracy']:.4f} F1={svm_lin['fold_mean']['f1_pos']:.4f} "
          f"| OOF AUC={svm_lin['oof']['auc_pooled_scores']:.4f} "
          f"| 硬标签 AUC={svm_lin['oof']['auc_hard_labels']:.4f}")
    print(f"RBF SVM (C={svm_rbf_C:g}, γ={svm_rbf_gamma:g})     : 折均值 AUC={svm_rbf['fold_mean']['auc']:.4f} "
          f"Acc={svm_rbf['fold_mean']['accuracy']:.4f} F1={svm_rbf['fold_mean']['f1_pos']:.4f} "
          f"| OOF AUC={svm_rbf['oof']['auc_pooled_scores']:.4f} "
          f"| 硬标签 AUC={svm_rbf['oof']['auc_hard_labels']:.4f}")
    print(f"Ridge (α={ridge_alpha:g}) 连续分        : OOF AUC={auc_ridge:.4f}")
    print(f"Reg Tree (d={tree_depth}) 连续分        : OOF AUC={auc_tree:.4f}")

    for name, stats in [("Ridge", ridge_stats), ("Regression Tree", tree_stats)]:
        print(f"\n{name} 连续输出在不同二值化阈值下的分类表现（折外预测）:")
        print(f"{'阈值':<8}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'预测阳性数':>12}")
        for r in stats:
            print(f"{r['threshold']:<8.1f}{r['accuracy']:>10.4f}{r['precision']:>11.4f}"
                  f"{r['recall']:>9.4f}{r['f1']:>8.4f}{r['n_pred_positive']:>12d}")

    # 绘图：(a) ROC 曲线比较；(b) Ridge 阈值敏感性
    # 图例中的 AUC 与实际绘制曲线口径一致：都是全表 OOF 拼接后的汇总 AUC。
    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 4.2))

    fpr_lin, tpr_lin, _ = roc_curve(y_cls, svm_lin["oof_scores"])
    fpr_ridge, tpr_ridge, _ = roc_curve(y_cls, oof_ridge)
    fpr_tree, tpr_tree, _ = roc_curve(y_cls, oof_tree)

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=viz.COLOR_REFERENCE, linestyle=":", linewidth=1.2,
            label="随机猜测（AUC=0.5）")
    ax.plot(fpr_lin, tpr_lin, color=viz.COLOR_BASELINE, linewidth=2.0,
            label=f"Linear SVM (C={svm_linear_C:g})（OOF AUC={svm_lin['oof']['auc_pooled_scores']:.3f}）")
    ax.plot(fpr_ridge, tpr_ridge, color=viz.COLOR_TUNED, linestyle="--", linewidth=2.0,
            label=f"Ridge α={ridge_alpha:g} 连续预测值（OOF AUC={auc_ridge:.3f}）")
    ax.plot(fpr_tree, tpr_tree, color=viz.COLOR_NEUTRAL, linestyle="-.", linewidth=1.6,
            label=f"回归树 d={tree_depth} 连续预测值（OOF AUC={auc_tree:.3f}）")
    ax.set_xlabel("假阳性率 1 − Specificity")
    ax.set_ylabel("真阳性率 Sensitivity")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title("回归连续分与专用分类器的 ROC")
    ax.legend(loc="lower right", fontsize=7.8)

    ax = axes[1]
    ths = [s["threshold"] for s in ridge_stats]
    ax.plot(ths, [s["accuracy"] for s in ridge_stats], color=viz.COLOR_BASELINE,
            marker="o", label="Accuracy")
    ax.plot(ths, [s["f1"] for s in ridge_stats], color=viz.COLOR_TUNED,
            marker="s", linestyle="--", label="F1")
    ax.plot(ths, [s["recall"] for s in ridge_stats], color=viz.COLOR_TRAIN,
            marker="^", linestyle="-.", label="Recall（敏感性）")
    ax.plot(ths, [s["precision"] for s in ridge_stats], color=viz.COLOR_POSITIVE,
            marker="v", linestyle=":", label="Precision")
    ax.set_xlabel("二值化截断阈值（对 num 的预测值取 ≥ 阈值判为阳性）")
    ax.set_ylabel("指标得分（↑ 越高越好）")
    ax.set_ylim(0.55, 1.02)
    ax.set_xticks(ths)
    ax.set_title(f"Ridge α={ridge_alpha:g}：阈值升高时查全率下降、查准率上升\n纵轴范围 0.55–1.02")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("回归模型作为分类器（五折折外预测）",
                 fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    save_path = FIG_DIR / "reg_as_classifier.png"
    viz.save(fig, save_path)

    return {
        "data_dir": str(data_path),
        "svm_linear": {"C": svm_linear_C, "fold_mean": svm_lin["fold_mean"], "oof": svm_lin["oof"]},
        "svm_rbf": {"C": svm_rbf_C, "gamma": svm_rbf_gamma,
                    "fold_mean": svm_rbf["fold_mean"], "oof": svm_rbf["oof"]},
        "ridge": {"alpha": ridge_alpha, "auc_oof": auc_ridge,
                  "thresholds": ridge_stats, "oof_scores": oof_ridge},
        "tree": {"max_depth": tree_depth, "auc_oof": auc_tree,
                 "thresholds": tree_stats, "oof_scores": oof_tree},
        "thresholds": THRESHOLDS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="回归模型改造为分类器")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    args = parser.parse_args()
    run_regression_as_classifier(args.data_dir)
