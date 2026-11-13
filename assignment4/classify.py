"""BME1322 Assignment 4: Task A 分类实验
包含 Linear SVM 与 RBF SVM 基线对比、C 扫描、RBF C-gamma 网格扫描、
过拟合分析（训练集 AUC vs 交叉验证 AUC）、混淆矩阵、敏感性与特异性评估及图表绘制。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC

# 引入项目基础路径
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.utils import (
    evaluate_classifier_cv,
    evaluate_classifier_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
)

# 统一中文字体与负号设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_svm_baseline(X: np.ndarray, y: np.ndarray, cv: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, float]]:
    """基线对比：Linear SVM (C=1) 与 RBF SVM (C=1, gamma='scale')。"""
    models = {
        "SVM (linear, C=1)": SVC(kernel="linear", C=1.0),
        "SVM (RBF, C=1, gamma='scale')": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }
    results = {}
    for name, model in models.items():
        res = evaluate_classifier_cv(model, X, y, cv, scale=True)
        results[name] = res
    return results


def run_linear_c_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    c_values: List[float] = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    scale: bool = True,
) -> List[Dict[str, float]]:
    """Linear SVM 的 C 参数扫描，同时记录训练 AUC 与验证 AUC。"""
    records = []
    for c in c_values:
        model = SVC(kernel="linear", C=c)
        det = evaluate_classifier_detailed(model, X, y, cv, scale=scale)
        records.append({
            "C": c,
            "accuracy": det["accuracy"],
            "precision": det["precision"],
            "recall": det["recall"],
            "f1": det["f1"],
            "auc": det["auc"],
            "train_auc": det["train_auc"],
            "sensitivity": det["sensitivity"],
            "specificity": det["specificity"],
        })
    return records


def run_rbf_grid_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    c_values: List[float] = [0.1, 1.0, 10.0, 100.0],
    gamma_values: List[object] = ["scale", 0.01, 0.1, 1.0, 10.0],
    scale: bool = True,
) -> Dict[str, object]:
    """RBF SVM 的 C 与 gamma 二维网格扫描。"""
    grid_auc = np.zeros((len(c_values), len(gamma_values)))
    grid_train_auc = np.zeros((len(c_values), len(gamma_values)))
    grid_f1 = np.zeros((len(c_values), len(gamma_values)))
    all_details = []

    for i, c in enumerate(c_values):
        for j, g in enumerate(gamma_values):
            model = SVC(kernel="rbf", C=c, gamma=g)
            det = evaluate_classifier_detailed(model, X, y, cv, scale=scale)
            grid_auc[i, j] = det["auc"]
            grid_train_auc[i, j] = det["train_auc"]
            grid_f1[i, j] = det["f1"]
            all_details.append({
                "C": c,
                "gamma": str(g),
                "auc": det["auc"],
                "train_auc": det["train_auc"],
                "accuracy": det["accuracy"],
                "f1": det["f1"],
                "sensitivity": det["sensitivity"],
                "specificity": det["specificity"],
            })

    return {
        "c_values": c_values,
        "gamma_values": [str(g) for g in gamma_values],
        "grid_auc": grid_auc,
        "grid_train_auc": grid_train_auc,
        "grid_f1": grid_f1,
        "details": all_details,
    }


def plot_rbf_heatmap(rbf_results: Dict[str, object], save_path: Path):
    """绘制 RBF 核 C-gamma 交叉验证 AUC 热力图（纯 matplotlib 实现）。"""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    data = rbf_results["grid_auc"]
    c_labels = [f"C={c}" for c in rbf_results["c_values"]]
    g_labels = [f"γ={g}" for g in rbf_results["gamma_values"]]

    im = ax.imshow(data, cmap="YlGnBu", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("5折交叉验证 AUC", fontsize=11)

    ax.set_xticks(np.arange(len(g_labels)))
    ax.set_yticks(np.arange(len(c_labels)))
    ax.set_xticklabels(g_labels, fontsize=11)
    ax.set_yticklabels(c_labels, fontsize=11)

    # 标注数值
    for i in range(len(c_labels)):
        for j in range(len(g_labels)):
            val = data[i, j]
            color = "white" if val > (data.max() + data.min()) / 2 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    ax.set_title("RBF SVM: C 与 γ 参数扫描 AUC 热力图", fontsize=14, pad=12)
    ax.set_xlabel("核函数宽度参数 γ (gamma)", fontsize=12)
    ax.set_ylabel("惩罚系数 C", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] RBF 热力图已保存: {save_path}")


def plot_gamma_overfit(rbf_results: Dict[str, object], save_path: Path):
    """验证讲义第12章Slide 15：固定 C=10 时，增大 gamma 导致训练 AUC 冲向 1.0 而验证 AUC 崩塌。"""
    plt.figure(figsize=(8, 5), dpi=300)
    # 取 C=10 所在行 (第2行)
    c_idx = rbf_results["c_values"].index(10.0)
    gamma_labels = rbf_results["gamma_values"]
    train_aucs = rbf_results["grid_train_auc"][c_idx]
    val_aucs = rbf_results["grid_auc"][c_idx]

    x = np.arange(len(gamma_labels))
    plt.plot(x, train_aucs, "o--", color="#d62728", linewidth=2, label="训练集 AUC (Train AUC)")
    plt.plot(x, val_aucs, "s-", color="#1f77b4", linewidth=2, label="5折验证集 AUC (CV AUC)")

    plt.xticks(x, [f"γ={g}" for g in gamma_labels], fontsize=11)
    plt.ylim(0.55, 1.05)
    plt.xlabel("核函数参数 γ (gamma)", fontsize=12)
    plt.ylabel("ROC-AUC 指标", fontsize=12)
    plt.title("RBF SVM (C=10): γ 增大引发严重过拟合与最近邻退化", fontsize=13, pad=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=11, loc="center left")

    # 标注过拟合间隙
    gap = train_aucs[-1] - val_aucs[-1]
    plt.annotate(
        f"泛化间距: {gap:.3f}\n(训练集全对, 边界碎裂)",
        xy=(x[-1], val_aucs[-1]),
        xytext=(x[-1] - 1.2, val_aucs[-1] - 0.12),
        arrowprops=dict(facecolor="black", arrowstyle="->", lw=1.5),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ffeedd", ec="#cc8800"),
    )
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] γ 过拟合验证曲线已保存: {save_path}")


def plot_confusion_matrices(cm_linear: List[List[int]], cm_rbf: List[List[int]], save_path: Path):
    """绘制最优 Linear SVM 与 RBF SVM 的混淆矩阵对比（纯 matplotlib 实现）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)
    labels = ["阴性(0)", "阳性(1)"]

    for ax, cm_data, title in zip(
        axes,
        [np.array(cm_linear), np.array(cm_rbf)],
        ["最优 Linear SVM (C=0.1)", "最优 RBF SVM (C=10, γ=0.01)"]
    ):
        im = ax.imshow(cm_data, cmap="Blues", interpolation="nearest")
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel("预测标签", fontsize=11)
        ax.set_ylabel("真实标签", fontsize=11)

        # 标注文本
        max_val = cm_data.max()
        for i in range(2):
            for j in range(2):
                val = cm_data[i, j]
                color = "white" if val > max_val / 2 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=14, fontweight="bold")

    plt.suptitle("全样本袋外混淆矩阵对比 (5折累加)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 混淆矩阵图已保存: {save_path}")


def run_all_classification(data_dir: str = None) -> Dict[str, object]:
    """完整执行分类线全部实验并产出结果字典与图表。"""
    data_path = find_data_dir(data_dir)
    X, y_cls, _, _ = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    print("\n" + "=" * 75)
    print(">>> 启动 Task A: 分类实验 (Linear SVM vs RBF SVM)")
    print("=" * 75)

    # 1. 基准测试 (C=1)
    base_res = run_svm_baseline(X, y_cls, cv)
    print("\n--- 1. 默认设置基线对比 (C=1) ---")
    for name, m in base_res.items():
        print(f"{name:<30}: Acc={m['accuracy']:.3f}, F1={m['f1']:.3f}, AUC={m['auc']:.3f}")

    # 2. Linear SVM C 扫描
    print("\n--- 2. Linear SVM C 扫描 ---")
    c_list = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    linear_scan = run_linear_c_scan(X, y_cls, cv, c_list, scale=True)
    for r in linear_scan:
        print(f"C={r['C']:<7}: Acc={r['accuracy']:.3f}, F1={r['f1']:.3f}, "
              f"AUC={r['auc']:.3f}, Train AUC={r['train_auc']:.3f}, Sens={r['sensitivity']:.3f}, Spec={r['specificity']:.3f}")

    # 寻找最优 Linear SVM (以 AUC 为主，兼顾 F1)
    best_linear = max(linear_scan, key=lambda x: (x["auc"], x["f1"]))
    print(f"[+] 最优 Linear SVM: C={best_linear['C']}, AUC={best_linear['auc']:.3f}, F1={best_linear['f1']:.3f}")

    # 3. RBF SVM C 与 gamma 扫描
    print("\n--- 3. RBF SVM C 与 gamma 网格扫描 ---")
    c_grid = [0.1, 1.0, 10.0, 100.0]
    g_grid = ["scale", 0.01, 0.1, 1.0, 10.0]
    rbf_grid = run_rbf_grid_scan(X, y_cls, cv, c_grid, g_grid, scale=True)
    best_rbf = max(rbf_grid["details"], key=lambda x: (x["auc"], x["f1"]))
    print(f"[+] 最优 RBF SVM: C={best_rbf['C']}, gamma={best_rbf['gamma']}, AUC={best_rbf['auc']:.3f}, F1={best_rbf['f1']:.3f}")

    # 4. 图表生成
    heatmap_path = FIG_DIR / "cls_rbf_heatmap.png"
    plot_rbf_heatmap(rbf_grid, heatmap_path)

    overfit_path = FIG_DIR / "cls_svm_gamma_overfit.png"
    plot_gamma_overfit(rbf_grid, overfit_path)

    # 5. 详细模型对比与混淆矩阵
    best_lin_model = SVC(kernel="linear", C=best_linear["C"])
    best_lin_det = evaluate_classifier_detailed(best_lin_model, X, y_cls, cv, scale=True)

    g_val = best_rbf["gamma"]
    if g_val != "scale":
        g_val = float(g_val)
    best_rbf_model = SVC(kernel="rbf", C=best_rbf["C"], gamma=g_val)
    best_rbf_det = evaluate_classifier_detailed(best_rbf_model, X, y_cls, cv, scale=True)

    cm_path = FIG_DIR / "cls_confusion_matrices.png"
    plot_confusion_matrices(best_lin_det["confusion_matrix"], best_rbf_det["confusion_matrix"], cm_path)

    summary = {
        "baseline_linear": base_res["SVM (linear, C=1)"],
        "baseline_rbf": base_res["SVM (RBF, C=1, gamma='scale')"],
        "best_linear": best_lin_det,
        "best_rbf": best_rbf_det,
        "linear_scan": linear_scan,
        "rbf_grid": rbf_grid,
        "majority_accuracy": float(max(y_cls.mean(), 1 - y_cls.mean())),
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task A: Classification Experiments")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to assignment4-data directory")
    args = parser.parse_args()
    run_all_classification(args.data_dir)
