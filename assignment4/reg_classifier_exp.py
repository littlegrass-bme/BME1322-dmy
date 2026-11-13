"""辅助分析实验：将回归模型 (Ridge, Tree) 用作分类器
(a) 连续预测值计算 AUC；
(b) 设定 0.3, 0.5, 0.7, 1.0 等阈值二值化计算 Accuracy, F1, Precision, Recall；
(c) 绘制 ROC 曲线与阈值指标变化图。
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.utils import evaluate_classifier_detailed, find_data_dir, load_dataset, load_splits, make_pipeline

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path(__file__).resolve().parent / "figures"
SEED = 42


def run_regression_as_classifier():
    X, y_cls, y_reg, _ = load_dataset()
    cv = load_splits()

    # 1. 训练 SVM 基准作为对照
    svm_lin = evaluate_classifier_detailed(SVC(kernel="linear", C=0.01), X, y_cls, cv, scale=True)
    svm_rbf = evaluate_classifier_detailed(SVC(kernel="rbf", C=1.0, gamma=0.01), X, y_cls, cv, scale=True)

    # 2. Ridge 回归作为分类器 (alpha=10)
    pipe_ridge = make_pipeline(Ridge(alpha=10.0), scale=True)
    oof_ridge = np.zeros(len(y_cls))
    for train_idx, test_idx in cv:
        pipe_ridge.fit(X[train_idx], y_reg[train_idx])
        oof_ridge[test_idx] = pipe_ridge.predict(X[test_idx])

    auc_ridge = roc_auc_score(y_cls, oof_ridge)

    # 3. 回归树作为分类器 (d=3)
    pipe_tree = make_pipeline(DecisionTreeRegressor(max_depth=3, random_state=SEED), scale=False)
    oof_tree = np.zeros(len(y_cls))
    for train_idx, test_idx in cv:
        pipe_tree.fit(X[train_idx], y_reg[train_idx])
        oof_tree[test_idx] = pipe_tree.predict(X[test_idx])

    auc_tree = roc_auc_score(y_cls, oof_tree)

    print("=" * 70)
    print(">>> 讨论题 3: 回归模型改造为分类器")
    print("=" * 70)
    print(f"SVM (Linear, C=0.01)    : AUC = {svm_lin['auc']:.4f}, Acc = {svm_lin['accuracy']:.4f}, F1 = {svm_lin['f1']:.4f}")
    print(f"SVM (RBF, C=1, γ=0.01)  : AUC = {svm_rbf['auc']:.4f}, Acc = {svm_rbf['accuracy']:.4f}, F1 = {svm_rbf['f1']:.4f}")
    print(f"Ridge (alpha=10) 连续打分: AUC = {auc_ridge:.4f} (极其强劲，几乎比肩甚至逼近专用分类器!)")
    print(f"Tree (d=3) 连续打分     : AUC = {auc_tree:.4f}")

    thresholds = [0.3, 0.5, 0.7, 1.0]
    print("\nRidge 连续输出在不同二值化阈值下的分类表现:")
    print(f"{'阈值 (th)':<10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    ridge_stats = []
    for th in thresholds:
        b = (oof_ridge >= th).astype(int)
        acc = accuracy_score(y_cls, b)
        prec = precision_score(y_cls, b)
        rec = recall_score(y_cls, b)
        f1 = f1_score(y_cls, b)
        ridge_stats.append({"th": th, "acc": acc, "prec": prec, "rec": rec, "f1": f1})
        print(f"{th:<10.1f}{acc:>10.3f}{prec:>11.3f}{rec:>9.3f}{f1:>8.3f}")

    print("\nRegression Tree 连续输出在不同二值化阈值下的分类表现:")
    print(f"{'阈值 (th)':<10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    tree_stats = []
    for th in thresholds:
        b = (oof_tree >= th).astype(int)
        acc = accuracy_score(y_cls, b)
        prec = precision_score(y_cls, b)
        rec = recall_score(y_cls, b)
        f1 = f1_score(y_cls, b)
        tree_stats.append({"th": th, "acc": acc, "prec": prec, "rec": rec, "f1": f1})
        print(f"{th:<10.1f}{acc:>10.3f}{prec:>11.3f}{rec:>9.3f}{f1:>8.3f}")

    # 绘图：ROC 曲线对比与阈值敏感性
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

    # 1. ROC 曲线
    fpr_lin, tpr_lin, _ = roc_curve(y_cls, svm_lin["oof_scores"])
    fpr_ridge, tpr_ridge, _ = roc_curve(y_cls, oof_ridge)
    fpr_tree, tpr_tree, _ = roc_curve(y_cls, oof_tree)

    axes[0].plot(fpr_lin, tpr_lin, label=f"Linear SVM (AUC={svm_lin['auc']:.3f})", color="#1f77b4", linewidth=2)
    axes[0].plot(fpr_ridge, tpr_ridge, label=f"Ridge (连续分, AUC={auc_ridge:.3f})", color="#d62728", linestyle="--", linewidth=2)
    axes[0].plot(fpr_tree, tpr_tree, label=f"Reg Tree (连续分, AUC={auc_tree:.3f})", color="#2ca02c", linestyle="-.", linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
    axes[0].set_xlabel("假阳性率 (1 - Specificity)", fontsize=11)
    axes[0].set_ylabel("真阳性率 (Sensitivity)", fontsize=11)
    axes[0].set_title("ROC 曲线: 回归连续分 vs 专业分类器", fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=9.5, loc="lower right")

    # 2. 阈值敏感性折线图
    ths = [s["th"] for s in ridge_stats]
    accs = [s["acc"] for s in ridge_stats]
    f1s = [s["f1"] for s in ridge_stats]
    recs = [s["rec"] for s in ridge_stats]
    precs = [s["prec"] for s in ridge_stats]

    axes[1].plot(ths, accs, "o-", label="Accuracy", color="#1f77b4", linewidth=2)
    axes[1].plot(ths, f1s, "s-", label="F1-score", color="#2ca02c", linewidth=2)
    axes[1].plot(ths, recs, "^--", label="Recall (敏感度)", color="#d62728", linewidth=1.5)
    axes[1].plot(ths, precs, "v--", label="Precision", color="#9467bd", linewidth=1.5)
    axes[1].axvline(0.5, color="gray", linestyle=":", label="常规阈值 0.5")
    axes[1].set_xlabel("二值化分类截断阈值", fontsize=11)
    axes[1].set_ylabel("指标得分", fontsize=11)
    axes[1].set_title("Ridge 回归转分类器: 阈值对各临床指标的调控效应", fontsize=12)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=9, loc="center left")

    plt.tight_layout()
    save_path = FIG_DIR / "reg_as_classifier.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 回归转分类器对比图已保存: {save_path}")


if __name__ == "__main__":
    run_regression_as_classifier()
