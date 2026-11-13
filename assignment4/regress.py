"""BME1322 Assignment 4: Task B 回归实验
包含 Decision Tree Regressor 深度扫描、代价复杂度后剪枝 (ccp_alpha)、
决策树可视化与前两层分裂临床解释、Ridge 正则化扫描与 13 维系数轨迹分析、
R2 与 MAE 指标冲突机制分析及图表生成。
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, plot_tree

# 引入项目基础路径
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.utils import (
    evaluate_regressor_cv,
    evaluate_regressor_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
    make_pipeline,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def run_tree_depth_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    depths: List[Optional[int]] = [1, 2, 3, 4, 5, 6, 8, 10, None],
) -> List[Dict[str, object]]:
    """回归树预剪枝：max_depth 扫描（树模型不进行标准化）。"""
    records = []
    for d in depths:
        model = DecisionTreeRegressor(max_depth=d, random_state=SEED)
        det = evaluate_regressor_detailed(model, X, y, cv, scale=False)

        # 统计平均叶节点数与实际最大深度
        leaf_counts = []
        actual_depths = []
        for train_idx, _ in cv:
            pipe = make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=SEED), scale=False)
            pipe.fit(X[train_idx], y[train_idx])
            tree_obj = pipe.named_steps["model"]
            leaf_counts.append(tree_obj.get_n_leaves())
            actual_depths.append(tree_obj.get_depth())

        records.append({
            "max_depth": "None" if d is None else str(d),
            "max_depth_val": d,
            "r2": det["r2"],
            "mae": det["mae"],
            "rmse": det["rmse"],
            "train_r2": det["train_r2"],
            "mean_leaves": float(np.mean(leaf_counts)),
            "actual_depth": float(np.mean(actual_depths)),
            "oof_preds": det["oof_preds"],
        })
    return records


def run_tree_ccp_postpruning(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    """基于 cost_complexity_pruning_path 的代价复杂度后剪枝实验。"""
    # 先在全表获取候选 ccp_alpha 序列
    pipe_full = make_pipeline(DecisionTreeRegressor(random_state=SEED), scale=False)
    # 中位数填补
    X_imputed = pipe_full.named_steps["impute"].fit_transform(X)
    tree_full = DecisionTreeRegressor(random_state=SEED)
    path = tree_full.cost_complexity_pruning_path(X_imputed, y)
    ccp_alphas = path.ccp_alphas

    # 均匀采样 10 个代表性 alpha
    sample_alphas = np.unique(np.quantile(ccp_alphas[ccp_alphas >= 0], np.linspace(0, 0.95, 10)))

    records = []
    for alpha in sample_alphas:
        model = DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED)
        det = evaluate_regressor_detailed(model, X, y, cv, scale=False)
        leaves = []
        depths = []
        for train_idx, _ in cv:
            pipe = make_pipeline(DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED), scale=False)
            pipe.fit(X[train_idx], y[train_idx])
            tree_obj = pipe.named_steps["model"]
            leaves.append(tree_obj.get_n_leaves())
            depths.append(tree_obj.get_depth())

        records.append({
            "ccp_alpha": float(alpha),
            "r2": det["r2"],
            "mae": det["mae"],
            "rmse": det["rmse"],
            "train_r2": det["train_r2"],
            "mean_leaves": float(np.mean(leaves)),
            "actual_depth": float(np.mean(depths)),
        })

    best_record = max(records, key=lambda x: x["r2"])
    return {
        "all_records": records,
        "best_record": best_record,
        "best_alpha": best_record["ccp_alpha"],
    }


def run_ridge_alpha_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    alphas: List[float] = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    scale: bool = True,
) -> Dict[str, object]:
    """Ridge 回归 alpha 正则化扫描及回归系数轨迹提取。"""
    records = []
    pipe_prep = make_pipeline(LinearRegression(), scale=scale)
    # 获取全表标准化填补后的 X
    X_prep = pipe_prep.named_steps["scale"].fit_transform(pipe_prep.named_steps["impute"].fit_transform(X))

    coef_matrix = np.zeros((len(alphas), X.shape[1]))

    for i, a in enumerate(alphas):
        model = Ridge(alpha=a)
        det = evaluate_regressor_detailed(model, X, y, cv, scale=scale)
        # 在全表拟合以观察特征系数大小
        ridge_full = Ridge(alpha=a)
        ridge_full.fit(X_prep, y)
        coef_matrix[i, :] = ridge_full.coef_

        records.append({
            "alpha": a,
            "r2": det["r2"],
            "mae": det["mae"],
            "rmse": det["rmse"],
            "train_r2": det["train_r2"],
            "coefs": ridge_full.coef_.tolist(),
        })

    # 同时对比 Lasso 在相同 alpha 序列下的稀疏性表现 (Slide 27/28)
    lasso_zeros = []
    for a in alphas:
        lasso = Lasso(alpha=a, max_iter=5000)
        lasso.fit(X_prep, y)
        lasso_zeros.append(int(np.sum(lasso.coef_ == 0.0)))

    best_record = max(records, key=lambda x: x["r2"])
    return {
        "records": records,
        "best_record": best_record,
        "coef_matrix": coef_matrix,
        "alphas": alphas,
        "lasso_zeros": lasso_zeros,
    }


def plot_tree_depth_scan(tree_scan: List[Dict[str, object]], save_path: Path):
    """绘制回归树深度扫描曲线：R2、MAE 与叶节点数。"""
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

    depth_labels = [r["max_depth"] for r in tree_scan]
    r2_scores = [r["r2"] for r in tree_scan]
    train_r2_scores = [r["train_r2"] for r in tree_scan]
    mae_scores = [r["mae"] for r in tree_scan]
    leaves = [r["mean_leaves"] for r in tree_scan]
    x = np.arange(len(depth_labels))

    color = "#1f77b4"
    ax1.set_xlabel("最大树深 (max_depth)", fontsize=12)
    ax1.set_ylabel("R² 指标", color=color, fontsize=12)
    line1 = ax1.plot(x, r2_scores, "o-", color=color, linewidth=2, label="验证集 R² (CV R²)")
    line2 = ax1.plot(x, train_r2_scores, "s--", color="#2ca02c", linewidth=1.5, label="训练集 R² (Train R²)")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(depth_labels, fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.set_ylabel("平均叶节点数 / MAE", color=color2, fontsize=12)
    line3 = ax2.plot(x, mae_scores, "^-.", color="#ff7f0e", linewidth=2, label="验证集 MAE")
    line4 = ax2.plot(x, np.array(leaves) / 10.0, "x:", color=color2, linewidth=1.5, label="平均叶节点数 (/10)")
    ax2.tick_params(axis="y", labelcolor=color2)

    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center left", fontsize=10)

    plt.title("回归树复杂度控制：深度扫描与方差爆炸现象", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 回归树深度曲线已保存: {save_path}")


def plot_tree_structure(X: np.ndarray, y: np.ndarray, feature_names: List[str], save_path: Path):
    """绘制剪枝后的回归树结构图并展示前两层分裂决策。"""
    pipe = make_pipeline(DecisionTreeRegressor(max_depth=3, random_state=SEED), scale=False)
    X_imputed = pipe.named_steps["impute"].fit_transform(X)
    tree_model = DecisionTreeRegressor(max_depth=3, random_state=SEED)
    tree_model.fit(X_imputed, y)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=300)
    plot_tree(
        tree_model,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        precision=2,
        fontsize=10,
        ax=ax,
    )
    plt.title("剪枝回归树结构图 (max_depth=3)：前两层关键分裂特征与临床决策路径", fontsize=14, pad=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 回归树结构图已保存: {save_path}")


def plot_ridge_coefficients(ridge_res: Dict[str, object], feature_names: List[str], save_path: Path):
    """绘制 Ridge 岭迹图（13 个特征回归系数随 alpha 衰减曲线）。"""
    alphas = ridge_res["alphas"]
    coef_matrix = ridge_res["coef_matrix"]

    plt.figure(figsize=(10, 6), dpi=300)
    for j in range(coef_matrix.shape[1]):
        plt.plot(alphas, coef_matrix[:, j], "o-", label=feature_names[j], linewidth=1.8)

    plt.xscale("log")
    plt.axhline(0, color="gray", linestyle="--", alpha=0.7)
    plt.xlabel("正则化惩罚强度 α (对数刻度)", fontsize=12)
    plt.ylabel("标准化回归系数 β", fontsize=12)
    plt.title("岭回归特征系数轨迹图 (Ridge Trace): L2 惩罚下的连续平滑收缩", fontsize=14, pad=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=10, borderaxespad=0)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 岭回归系数轨迹图已保存: {save_path}")


def plot_metric_conflict_analysis(tree_scan: List[Dict[str, object]], y_true: np.ndarray, save_path: Path):
    """深度剖析 R2 与 MAE 的排序逆序：深入分析残差分布与极端离群点。"""
    # 提取 d=3 与 d=5 的袋外预测
    pred_d3 = None
    pred_d5 = None
    for r in tree_scan:
        if r["max_depth"] == "3":
            pred_d3 = r["oof_preds"]
        elif r["max_depth"] == "5":
            pred_d5 = r["oof_preds"]

    err_d3 = np.abs(y_true - pred_d3)
    err_d5 = np.abs(y_true - pred_d5)
    sq_err_d3 = (y_true - pred_d3) ** 2
    sq_err_d5 = (y_true - pred_d5) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # 1. 累计误差贡献对比
    large_mask_d3 = err_d3 > 1.0
    large_mask_d5 = err_d5 > 1.0

    cats = ["全部样本 (n=303)", "大误差样本 (|e|>1)"]
    mae_contrib_d3 = [err_d3.sum(), err_d3[large_mask_d3].sum()]
    se_contrib_d3 = [sq_err_d3.sum(), sq_err_d3[large_mask_d3].sum()]

    # 占比统计
    p_large_d3 = large_mask_d3.mean() * 100
    p_se_d3 = (sq_err_d3[large_mask_d3].sum() / sq_err_d3.sum()) * 100
    p_mae_d3 = (err_d3[large_mask_d3].sum() / err_d3.sum()) * 100

    p_large_d5 = large_mask_d5.mean() * 100
    p_se_d5 = (sq_err_d5[large_mask_d5].sum() / sq_err_d5.sum()) * 100
    p_mae_d5 = (err_d5[large_mask_d5].sum() / err_d5.sum()) * 100

    x = np.arange(2)
    w = 0.35
    axes[0].bar(x - w/2, [100, p_mae_d3], width=w, label="绝对误差占比 (MAE)", color="#1f77b4", alpha=0.85)
    axes[0].bar(x + w/2, [100, p_se_d3], width=w, label="平方误差占比 (MSE)", color="#d62728", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"全样本 (100%)\nn=303", f"大误差样本\n|e|>1 (约{p_large_d3:.1f}%)"], fontsize=11)
    axes[0].set_ylabel("贡献百分比 (%)", fontsize=11)
    axes[0].set_title(f"d=3 误差集中度: {p_large_d3:.0f}% 样本贡献 {p_se_d3:.0f}% 平方误差", fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.5, axis="y")
    axes[0].legend(fontsize=10)

    # 2. 样本残差散点直方图
    diff_se = sq_err_d5 - sq_err_d3  # 正值表示 d=5 在该样本的平方误差更大
    axes[1].hist(diff_se, bins=30, color="#2ca02c", edgecolor="black", alpha=0.75)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("样本平方误差差值 (e²_d5 - e²_d3)", fontsize=11)
    axes[1].set_ylabel("样本频数", fontsize=11)
    axes[1].set_title("深度增加 (d=5 vs d=3) 的极端残差分布", fontsize=12)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 找出最大离群点
    max_idx = np.argmax(np.abs(y_true - pred_d5))
    max_err = np.abs(y_true[max_idx] - pred_d5[max_idx])
    axes[1].annotate(
        f"最大离群点: 真实={y_true[max_idx]:.0f}, 预测={pred_d5[max_idx]:.2f}\n单一误差贡献大量 MSE 惩罚",
        xy=(diff_se[max_idx], 5),
        xytext=(diff_se[max_idx] - 6, 25),
        arrowprops=dict(facecolor="black", arrowstyle="->", lw=1.5),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ffffcc", ec="#cccc00"),
    )

    plt.suptitle("R² 与 MAE 评价冲突机制：平方惩罚对深层树离群预测的敏感性放大", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[图表生成] 指标冲突剖析图已保存: {save_path}")


def run_all_regression(data_dir: str = None) -> Dict[str, object]:
    """完整执行回归线全部实验并产出结果字典与图表。"""
    data_path = find_data_dir(data_dir)
    X, _, y_reg, feature_names = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    print("\n" + "=" * 75)
    print(">>> 启动 Task B: 回归实验 (Decision Tree Regressor vs Ridge Regression)")
    print("=" * 75)

    # 1. 均值基线
    mean_val = y_reg.mean()
    base_mae = np.abs(y_reg - mean_val).mean()
    base_rmse = y_reg.std(ddof=0)
    print(f"[参考] 训练集均值预测: R2=0.000, MAE={base_mae:.3f}, RMSE={base_rmse:.3f}")

    # 2. 回归树深度扫描 (预剪枝)
    print("\n--- 1. 回归树 max_depth 深度扫描 ---")
    tree_scan = run_tree_depth_scan(X, y_reg, cv)
    print(f"{'max_depth':<10}{'R2':>8}{'MAE':>8}{'RMSE':>8}{'Train R2':>10}{'叶节点数':>10}{'实际树深':>10}")
    for r in tree_scan:
        print(f"{r['max_depth']:<10}{r['r2']:>8.3f}{r['mae']:>8.3f}{r['rmse']:>8.3f}"
              f"{r['train_r2']:>10.3f}{r['mean_leaves']:>10.1f}{r['actual_depth']:>10.1f}")

    best_tree_r2 = max(tree_scan, key=lambda x: x["r2"])
    best_tree_mae = min(tree_scan, key=lambda x: x["mae"])
    print(f"[+] 最优 R2 回归树: max_depth={best_tree_r2['max_depth']}, R2={best_tree_r2['r2']:.3f}, MAE={best_tree_r2['mae']:.3f}")
    print(f"[+] 最优 MAE 回归树: max_depth={best_tree_mae['max_depth']}, R2={best_tree_mae['r2']:.3f}, MAE={best_tree_mae['mae']:.3f}")

    # 3. 回归树代价复杂度后剪枝 (ccp_alpha)
    print("\n--- 2. 回归树 ccp_alpha 代价复杂度后剪枝 ---")
    ccp_res = run_tree_ccp_postpruning(X, y_reg, cv)
    best_ccp = ccp_res["best_record"]
    print(f"[+] 最优后剪枝树: ccp_alpha={best_ccp['ccp_alpha']:.4f}, R2={best_ccp['r2']:.3f}, "
          f"MAE={best_ccp['mae']:.3f}, 平均叶数={best_ccp['mean_leaves']:.1f}, 树深={best_ccp['actual_depth']:.1f}")

    # 4. Ridge 回归 alpha 正则化扫描
    print("\n--- 3. 岭回归 Ridge alpha 扫描 ---")
    alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    ridge_res = run_ridge_alpha_scan(X, y_reg, cv, alphas=alphas, scale=True)
    print(f"{'alpha':<10}{'R2':>8}{'MAE':>8}{'RMSE':>8}{'Train R2':>10}{'Lasso零系数数':>14}")
    for r, z in zip(ridge_res["records"], ridge_res["lasso_zeros"]):
        print(f"{r['alpha']:<10}{r['r2']:>8.3f}{r['mae']:>8.3f}{r['rmse']:>8.3f}{r['train_r2']:>10.3f}{z:>14d}/13")

    best_ridge = ridge_res["best_record"]
    print(f"[+] 最优岭回归: alpha={best_ridge['alpha']}, R2={best_ridge['r2']:.3f}, MAE={best_ridge['mae']:.3f}")

    # 5. 图表绘制
    plot_tree_depth_scan(tree_scan, FIG_DIR / "reg_tree_depth_scan.png")
    plot_tree_structure(X, y_reg, feature_names, FIG_DIR / "reg_tree_structure.png")
    plot_ridge_coefficients(ridge_res, feature_names, FIG_DIR / "reg_ridge_coefficients.png")
    plot_metric_conflict_analysis(tree_scan, y_reg, FIG_DIR / "reg_metric_conflict.png")

    summary = {
        "naive_baseline": {"r2": 0.0, "mae": float(base_mae), "rmse": float(base_rmse)},
        "tree_scan": tree_scan,
        "best_tree_r2": best_tree_r2,
        "best_tree_mae": best_tree_mae,
        "ccp_pruning": ccp_res,
        "ridge_scan": ridge_res,
        "feature_names": feature_names,
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task B: Regression Experiments")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to assignment4-data directory")
    args = parser.parse_args()
    run_all_regression(args.data_dir)
