"""BME1322 Assignment 4: Task B 回归实验。

包含：
1. 回归树 max_depth 预剪枝扫描（1 → None），含平均叶节点数与实际树深；
2. **无泄漏**的代价复杂度后剪枝（``cost_complexity_pruning_path``）：
   - 候选 α 只在**该折训练集**上生成；
   - 用训练折内部的嵌套交叉验证选 α；
   - 选中的 α 在该折外测试集上评估，得到独立的泛化估计；
   - 另附"全数据重拟合树"仅用于结构解释，不作为性能证据；
3. Ridge 的 α 扫描与 13 维系数（含 α→0 与选定 α 的完整系数）；
4. R² 与 MAE 排序逆序的残差证据；
5. 回归朴素参考线（训练折均值）与官方脚本打印口径的对照。

口径约定：``*_fold_mean`` 为五折折均值，``*_oof`` 为全表袋外汇总。
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor, plot_tree

from assignment4.utils import (
    RANDOM_SEED,
    evaluate_regressor_cv,
    evaluate_regressor_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
    make_pipeline,
    naive_regression_reference,
)
from assignment4 import viz
from assignment4.utils import ensure_utf8_stdout

ensure_utf8_stdout()

viz.apply_style()

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = RANDOM_SEED

TREE_DEPTHS: List[Optional[int]] = [1, 2, 3, 4, 5, 6, 8, 10, None]
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
# 候选 α 的"分位位置"（相对于该折训练集上剪枝路径的 α 范围）。
# 位置本身只依赖训练折，因此跨折不引入测试折信息。
CCP_QUANTILES = [0.0, 0.10, 0.25, 0.40, 0.55, 0.70, 0.80, 0.85, 0.90, 0.94, 0.97, 0.99]
INNER_FOLDS = 5


# --------------------------------------------------------------------------
# 回归树：预剪枝
# --------------------------------------------------------------------------
def run_tree_depth_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    depths: List[Optional[int]] = TREE_DEPTHS,
) -> List[Dict[str, object]]:
    """回归树 max_depth 预剪枝扫描（树模型不做标准化）。"""
    records = []
    for d in depths:
        model = DecisionTreeRegressor(max_depth=d, random_state=SEED)
        det = evaluate_regressor_detailed(model, X, y, cv, scale=False)

        leaf_counts, actual_depths, min_leaf_sizes = [], [], []
        for train_idx, _ in cv:
            pipe = make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=SEED), scale=False)
            pipe.fit(X[train_idx], y[train_idx])
            tree_obj = pipe.named_steps["model"]
            leaf_counts.append(tree_obj.get_n_leaves())
            actual_depths.append(tree_obj.get_depth())
            leaf_id = tree_obj.apply(X[train_idx])
            counts = np.bincount(leaf_id)
            counts = counts[counts > 0]
            min_leaf_sizes.append(int(counts.min()) if counts.size else 0)

        fm = det["fold_mean"]
        records.append({
            "max_depth": "None" if d is None else str(d),
            "max_depth_val": d,
            "r2_fold_mean": fm["r2"],
            "mae_fold_mean": fm["mae"],
            "rmse_fold_mean": fm["rmse"],
            "train_r2_fold_mean": fm["train_r2"],
            "r2_fold_std": det["fold_std"]["r2"],
            "oof": det["oof"],
            "mean_leaves": float(np.mean(leaf_counts)),
            "actual_depth": float(np.mean(actual_depths)),
            "min_leaf_size_mean": float(np.mean(min_leaf_sizes)),
            "oof_preds": det["oof_preds"],
            "per_fold": det["per_fold"],
        })
    return records


# --------------------------------------------------------------------------
# 回归树：后剪枝（无泄漏）
# --------------------------------------------------------------------------
def _pruning_path_alphas(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """在**给定训练集**上计算代价复杂度剪枝路径的候选 α（去重、升序）。"""
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train)
    full_tree = DecisionTreeRegressor(random_state=SEED).fit(X_imp, y_train)
    path = full_tree.cost_complexity_pruning_path(X_imp, y_train)
    alphas = np.unique(path.ccp_alphas[path.ccp_alphas >= 0])
    return np.sort(alphas)


def _fit_tree_with_alpha(X_train: np.ndarray, y_train: np.ndarray, alpha: float) -> Tuple[DecisionTreeRegressor, SimpleImputer]:
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train)
    tree = DecisionTreeRegressor(ccp_alpha=float(alpha), random_state=SEED).fit(X_imp, y_train)
    return tree, imputer


def _inner_cv_select_alpha(
    X_train: np.ndarray,
    y_train: np.ndarray,
    quantiles: List[float],
    inner_folds: int = INNER_FOLDS,
) -> Dict[str, object]:
    """在训练集**内部**做交叉验证选 α：候选 α 来自内层训练子集，绝不见外层测试折。"""
    inner = KFold(n_splits=inner_folds, shuffle=True, random_state=SEED)
    splits = list(inner.split(X_train))

    per_inner_candidates = []
    for inner_tr, _ in splits:
        alphas = _pruning_path_alphas(X_train[inner_tr], y_train[inner_tr])
        per_inner_candidates.append(np.quantile(alphas, quantiles))

    scores = np.full((inner_folds, len(quantiles)), np.nan)
    for k, (inner_tr, inner_va) in enumerate(splits):
        for j, alpha in enumerate(per_inner_candidates[k]):
            tree, imputer = _fit_tree_with_alpha(X_train[inner_tr], y_train[inner_tr], alpha)
            pred = tree.predict(imputer.transform(X_train[inner_va]))
            scores[k, j] = r2_score(y_train[inner_va], pred)

    mean_scores = np.nanmean(scores, axis=0)
    best_j = int(np.nanargmax(mean_scores))
    return {
        "quantiles": quantiles,
        "inner_mean_r2": mean_scores.tolist(),
        "best_quantile": float(quantiles[best_j]),
        "best_inner_r2": float(mean_scores[best_j]),
    }


def _inner_cv_select_depth(
    X_train: np.ndarray,
    y_train: np.ndarray,
    depths: List[Optional[int]],
    inner_folds: int = INNER_FOLDS,
) -> Dict[str, object]:
    """在训练集内部用嵌套交叉验证选 max_depth（与后剪枝的选参方式对称）。"""
    inner = KFold(n_splits=inner_folds, shuffle=True, random_state=SEED)
    splits = list(inner.split(X_train))
    scores = np.full((inner_folds, len(depths)), np.nan)

    for k, (inner_tr, inner_va) in enumerate(splits):
        imputer = SimpleImputer(strategy="median").fit(X_train[inner_tr])
        Xi_tr = imputer.transform(X_train[inner_tr])
        Xi_va = imputer.transform(X_train[inner_va])
        for j, d in enumerate(depths):
            tree = DecisionTreeRegressor(max_depth=d, random_state=SEED).fit(Xi_tr, y_train[inner_tr])
            scores[k, j] = r2_score(y_train[inner_va], tree.predict(Xi_va))

    mean_scores = np.nanmean(scores, axis=0)
    best_j = int(np.nanargmax(mean_scores))
    return {
        "depths": ["None" if d is None else str(d) for d in depths],
        "inner_mean_r2": mean_scores.tolist(),
        "best_depth": "None" if depths[best_j] is None else str(depths[best_j]),
        "best_inner_r2": float(mean_scores[best_j]),
    }


def run_nested_tree_comparison(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    depths: List[Optional[int]] = TREE_DEPTHS,
    quantiles: List[float] = CCP_QUANTILES,
) -> Dict[str, object]:
    """用**完全对称**的嵌套流程比较预剪枝与后剪枝。

    两种手段都在每个外层训练折内部选各自的复杂度参数，再在同一外层测试折上评估。
    这样"哪种更有效"才是同一口径下的比较，而不是拿"扫描出的最优折均值"
    去比另一个"嵌套估计"。
    """
    records = []
    for k, (train_idx, test_idx) in enumerate(cv):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        depth_sel = _inner_cv_select_depth(X_tr, y_tr, depths, INNER_FOLDS)
        alpha_sel = _inner_cv_select_alpha(X_tr, y_tr, quantiles, INNER_FOLDS)

        d = None if depth_sel["best_depth"] == "None" else int(depth_sel["best_depth"])
        imp_pre = SimpleImputer(strategy="median").fit(X_tr)
        pre_tree = DecisionTreeRegressor(max_depth=d, random_state=SEED).fit(
            imp_pre.transform(X_tr), y_tr)
        pred_pre = pre_tree.predict(imp_pre.transform(X_te))

        alphas = _pruning_path_alphas(X_tr, y_tr)
        alpha = float(np.quantile(alphas, alpha_sel["best_quantile"]))
        post_tree, imp_post = _fit_tree_with_alpha(X_tr, y_tr, alpha)
        pred_post = post_tree.predict(imp_post.transform(X_te))

        records.append({
            "fold": int(k),
            "prepruning": {
                "selected_depth": depth_sel["best_depth"],
                "leaves": int(pre_tree.get_n_leaves()),
                "depth": int(pre_tree.get_depth()),
                "test_r2": float(r2_score(y_te, pred_pre)),
                "test_mae": float(mean_absolute_error(y_te, pred_pre)),
            },
            "postpruning": {
                "selected_quantile": alpha_sel["best_quantile"],
                "selected_alpha": alpha,
                "leaves": int(post_tree.get_n_leaves()),
                "depth": int(post_tree.get_depth()),
                "test_r2": float(r2_score(y_te, pred_post)),
                "test_mae": float(mean_absolute_error(y_te, pred_post)),
            },
        })

    summary = {}
    for tag in ["prepruning", "postpruning"]:
        summary[tag] = {
            key: float(np.mean([r[tag][key] for r in records]))
            for key in ["test_r2", "test_mae", "leaves", "depth"]
        }
    summary["r2_difference_post_minus_pre"] = (
        summary["postpruning"]["test_r2"] - summary["prepruning"]["test_r2"])
    summary["selected_depths"] = [r["prepruning"]["selected_depth"] for r in records]
    summary["selected_quantiles"] = [r["postpruning"]["selected_quantile"] for r in records]
    return {"per_fold": records, "summary": summary}


def run_tree_ccp_postpruning(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    quantiles: List[float] = CCP_QUANTILES,
) -> Dict[str, object]:
    """无泄漏的后剪枝实验。

    对每个外层折：
    1. 只用该折训练集生成候选 α 路径（``cost_complexity_pruning_path``）；
    2. 在该折训练集内部用嵌套交叉验证选分位位置与对应 α；
    3. 用选中的 α 重拟合训练折，在外层测试折上评估（独立泛化估计）；
    4. 同时记录同一折上"不剪枝"的测试表现，构成剪枝前后的成对对照。

    返回结构：
    - ``per_fold``：每折的候选表、选中 α、剪枝前后测试指标；
    - ``curve``：按分位位置平均的测试 R²（跨折），用于画"剪枝强度 vs R²"；
    - ``summary``：选中 α 的分布与剪枝前后的折均值对比。
    """
    per_fold = []
    curve_r2 = np.full((len(cv), len(quantiles)), np.nan)
    curve_leaves = np.full((len(cv), len(quantiles)), np.nan)
    curve_depth = np.full((len(cv), len(quantiles)), np.nan)
    curve_alpha = np.full((len(cv), len(quantiles)), np.nan)

    for k, (train_idx, test_idx) in enumerate(cv):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        # 1. 训练折上的候选 α
        alphas = _pruning_path_alphas(X_tr, y_tr)
        cand_alphas = np.quantile(alphas, quantiles)

        # 2. 训练折内部选 α
        selection = _inner_cv_select_alpha(X_tr, y_tr, quantiles)

        # 3. 剪枝前（α=0，全生长）与剪枝后的成对对照
        unpruned_tree, unpruned_imp = _fit_tree_with_alpha(X_tr, y_tr, 0.0)
        pred_unpruned = unpruned_tree.predict(unpruned_imp.transform(X_te))

        best_alpha = float(np.quantile(alphas, selection["best_quantile"]))
        pruned_tree, pruned_imp = _fit_tree_with_alpha(X_tr, y_tr, best_alpha)
        pred_pruned = pruned_tree.predict(pruned_imp.transform(X_te))

        # 4. 记录该折每个候选 α 的测试表现（用于曲线，不用于选参）
        cand_records = []
        for j, alpha in enumerate(cand_alphas):
            tree_j, imp_j = _fit_tree_with_alpha(X_tr, y_tr, alpha)
            pred_j = tree_j.predict(imp_j.transform(X_te))
            r2_j = float(r2_score(y_te, pred_j))
            cand_records.append({
                "quantile": float(quantiles[j]),
                "alpha": float(alpha),
                "mean_leaves": int(tree_j.get_n_leaves()),
                "depth": int(tree_j.get_depth()),
                "test_r2": r2_j,
                "test_mae": float(mean_absolute_error(y_te, pred_j)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred_j))),
            })
            curve_r2[k, j] = r2_j
            curve_leaves[k, j] = tree_j.get_n_leaves()
            curve_depth[k, j] = tree_j.get_depth()
            curve_alpha[k, j] = alpha

        per_fold.append({
            "fold": int(k),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_candidate_alphas": int(len(alphas)),
            "alpha_range": [float(alphas.min()), float(alphas.max())],
            "selection": selection,
            "selected_quantile": selection["best_quantile"],
            "selected_alpha": best_alpha,
            "unpruned": {
                "alpha": 0.0,
                "mean_leaves": int(unpruned_tree.get_n_leaves()),
                "depth": int(unpruned_tree.get_depth()),
                "train_r2": float(r2_score(y_tr, unpruned_tree.predict(unpruned_imp.transform(X_tr)))),
                "test_r2": float(r2_score(y_te, pred_unpruned)),
                "test_mae": float(mean_absolute_error(y_te, pred_unpruned)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred_unpruned))),
            },
            "pruned": {
                "alpha": best_alpha,
                "mean_leaves": int(pruned_tree.get_n_leaves()),
                "depth": int(pruned_tree.get_depth()),
                "train_r2": float(r2_score(y_tr, pruned_tree.predict(pruned_imp.transform(X_tr)))),
                "test_r2": float(r2_score(y_te, pred_pruned)),
                "test_mae": float(mean_absolute_error(y_te, pred_pruned)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred_pruned))),
            },
            "candidates": cand_records,
        })

        # 用最优分位位置在全训练折上重拟合，供解释性树图使用（跨折汇总）
        per_fold[-1]["selected_tree_train_r2"] = per_fold[-1]["pruned"]["train_r2"]

    mean_curve = np.nanmean(curve_r2, axis=0)
    best_global_j = int(np.nanargmax(mean_curve))
    selected_alphas = [f["selected_alpha"] for f in per_fold]

    summary = {
        "quantiles": quantiles,
        "curve_quantile": quantiles,
        "curve_mean_test_r2": mean_curve.tolist(),
        "curve_mean_leaves": np.nanmean(curve_leaves, axis=0).tolist(),
        "curve_mean_depth": np.nanmean(curve_depth, axis=0).tolist(),
        "curve_mean_alpha": np.nanmean(curve_alpha, axis=0).tolist(),
        "descriptive_curve_peak_quantile": float(quantiles[best_global_j]),
        "descriptive_curve_peak_mean_test_r2": float(mean_curve[best_global_j]),
        "selected_alpha_median": float(np.median(selected_alphas)),
        "selected_alpha_min": float(np.min(selected_alphas)),
        "selected_alpha_max": float(np.max(selected_alphas)),
        "selected_quantile_mode": float(
            max(set(f["selected_quantile"] for f in per_fold),
                key=[f["selected_quantile"] for f in per_fold].count)),
    }
    for tag in ["unpruned", "pruned"]:
        summary[f"{tag}_fold_mean"] = {
            key: float(np.mean([f[tag][key] for f in per_fold]))
            for key in ["test_r2", "test_mae", "test_rmse", "train_r2", "mean_leaves", "depth"]
        }

    return {"per_fold": per_fold, "summary": summary}


def select_alpha_for_interpretation(
    X: np.ndarray,
    y: np.ndarray,
    quantile: float,
) -> Dict[str, object]:
    """仅用于结构解释的全数据后剪枝树。

    在全数据剪枝路径上取 ``quantile`` 分位 α 并重拟合。
    这棵树只用于看图与解释分裂，其训练 R² **不是**泛化性能。

    调用方（``run_all_regression``）传入的 ``quantile`` 是**逐折内层选中分位的中位数**，
    即"训练折内部选出的复杂度规模"，不含任何测试折信息。
    它**不是** ``descriptive_curve_peak_quantile``（后者是跨外层测试折平均的曲线峰值，仅描述性）。
    """
    alphas = _pruning_path_alphas(X, y)
    alpha = float(np.quantile(alphas, quantile))
    tree, imputer = _fit_tree_with_alpha(X, y, alpha)
    X_imp = imputer.transform(X)
    return {
        "alpha": alpha,
        "quantile": quantile,
        "tree": tree,
        "imputer": imputer,
        "leaves": int(tree.get_n_leaves()),
        "depth": int(tree.get_depth()),
        "train_r2": float(r2_score(y, tree.predict(X_imp))),
        "train_mae": float(mean_absolute_error(y, tree.predict(X_imp))),
        "n_candidate_alphas": int(len(alphas)),
        "alpha_range": [float(alphas.min()), float(alphas.max())],
    }


# --------------------------------------------------------------------------
# Ridge
# --------------------------------------------------------------------------
def run_ridge_alpha_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    alphas: List[float] = RIDGE_ALPHAS,
    scale: bool = True,
) -> Dict[str, object]:
    """Ridge α 扫描 + 13 维系数轨迹（含 α→0 的 OLS 参照）。"""
    records = []
    coef_matrix = np.zeros((len(alphas), X.shape[1]))

    # α→0 参照：全数据 OLS（同一无泄漏预处理链，仅作系数对照，不作性能证据）
    ref_pipe = make_pipeline(LinearRegression(), scale=scale)
    X_ref = ref_pipe.named_steps["impute"].fit_transform(X)
    if scale:
        X_ref = ref_pipe.named_steps["scale"].fit_transform(X_ref)
    else:
        X_ref = X_ref
    ols = LinearRegression().fit(X_ref, y)
    ols_coefs = ols.coef_.astype(float).tolist()

    for i, a in enumerate(alphas):
        det = evaluate_regressor_detailed(Ridge(alpha=a), X, y, cv, scale=scale)
        ridge_full = Ridge(alpha=a).fit(X_ref, y)
        coef_matrix[i, :] = ridge_full.coef_
        fm = det["fold_mean"]
        records.append({
            "alpha": float(a),
            "r2_fold_mean": fm["r2"],
            "mae_fold_mean": fm["mae"],
            "rmse_fold_mean": fm["rmse"],
            "train_r2_fold_mean": fm["train_r2"],
            "r2_fold_std": det["fold_std"]["r2"],
            "oof": det["oof"],
            "coefs": ridge_full.coef_.astype(float).tolist(),
            "intercept": float(ridge_full.intercept_),
            "n_zero_coefs": int(np.sum(np.abs(ridge_full.coef_) < 1e-12)),
        })

    lasso_zeros = []
    for a in alphas:
        lasso = Lasso(alpha=a, max_iter=100000).fit(X_ref, y)
        lasso_zeros.append({
            "alpha": float(a),
            "n_zero_coefs": int(np.sum(lasso.coef_ == 0.0)),
            "r2_in_sample": float(r2_score(y, lasso.predict(X_ref))),
        })

    best = max(records, key=lambda r: r["r2_fold_mean"])
    return {
        "alphas": [float(a) for a in alphas],
        "records": records,
        "coef_matrix": coef_matrix,
        "ols_coefs": ols_coefs,
        "ols_intercept": float(ols.intercept_),
        "lasso_zeros": lasso_zeros,
        "best_record": best,
    }


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 绘图（统一走 viz.py 的样式与色彩语义）
# --------------------------------------------------------------------------
def plot_tree_depth_scan(tree_scan: List[Dict[str, object]], save_path: Path,
                         best_r2_depth: str = "3", best_mae_depth: str = "4"):
    """回归树深度扫描：拆成两幅协调子图，避免把 R²/MAE/叶节点数混在双轴上。

    (a) 训练与验证 R² 随树深变化，标出最优验证 R² 的深度与不限制深度时的位置；
    (b) 平均叶节点数与验证 MAE，仍是两个量纲，因此分左右两个独立面板而不是共轴。
    """
    depth_labels = [r["max_depth"] for r in tree_scan]
    x = np.arange(len(depth_labels))

    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 3.6))

    ax = axes[0]
    ax.plot(x, [r["r2_fold_mean"] for r in tree_scan],
            color=viz.COLOR_VALID, marker="o", label="五折折均值 R²（验证）")
    ax.plot(x, [r["train_r2_fold_mean"] for r in tree_scan],
            color=viz.COLOR_TRAIN, linestyle="--", marker="^", label="训练集 R²")
    ax.axhline(0, color=viz.COLOR_REFERENCE, linestyle=":", linewidth=1.2,
               label="均值参考线 R²=0")
    ax.set_xlabel("最大树深 max_depth")
    ax.set_ylabel(viz.axis_label("R²", "r2"))
    ax.set_xticks(x)
    ax.set_xticklabels(depth_labels, rotation=45, ha="right")
    ax.set_title(f"验证 R² 在 d={best_r2_depth} 达峰，之后持续回落")
    ax.legend(loc="upper right")

    idx_r2 = depth_labels.index(best_r2_depth)
    viz.annotate_best(ax, x[idx_r2], tree_scan[idx_r2]["r2_fold_mean"],
                      f"最优 R²\nd={best_r2_depth}", offset=(0, 16))

    ax = axes[1]
    ax.plot(x, [r["mean_leaves"] for r in tree_scan],
            color=viz.COLOR_TUNED, marker="s", linestyle="--",
            label="平均叶节点数（左轴）")
    ax.set_xlabel("最大树深 max_depth")
    ax.set_ylabel("平均叶节点数（个，左轴）", color=viz.COLOR_TUNED)
    ax.tick_params(axis="y", labelcolor=viz.COLOR_TUNED)
    ax.set_xticks(x)
    ax.set_xticklabels(depth_labels, rotation=45, ha="right")
    ax.set_title("叶节点数近似指数增长（两轴含义不同）")
    ax.legend(loc="upper left")

    # 右轴画 MAE：刻度用中性灰并在图例中显式声明"右轴"，避免读数错轴
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, [r["mae_fold_mean"] for r in tree_scan],
             color=viz.COLOR_NEUTRAL, marker="^", label="五折折均值 MAE（右轴）")
    ax2.set_ylabel(viz.axis_label("MAE（右轴）", "mae"), color=viz.COLOR_NEUTRAL)
    ax2.tick_params(axis="y", labelcolor=viz.COLOR_NEUTRAL)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    idx_mae = depth_labels.index(best_mae_depth)
    viz.annotate_best(ax2, x[idx_mae], tree_scan[idx_mae]["mae_fold_mean"],
                      f"最优 MAE\nd={best_mae_depth}", offset=(10, 14),
                      color=viz.COLOR_NEUTRAL)

    fig.suptitle("回归树预剪枝：最大树深扫描与复杂度控制",
                 fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    viz.save(fig, save_path)


def plot_ccp_curve(ccp_res: Dict[str, object], save_path: Path, preprune_r2: float = None):
    """后剪枝强度 vs 泛化性能。每个点都是折均值；选参在训练折内部完成。"""
    s = ccp_res["summary"]
    x = np.array(s["curve_quantile"], dtype=float)
    y = np.array(s["curve_mean_test_r2"], dtype=float)
    leaves = np.array(s["curve_mean_leaves"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 3.4))

    ax = axes[0]
    ax.plot(x, y, color=viz.COLOR_VALID, marker="o", label="五折折均值测试 R²")
    if preprune_r2 is not None:
        ax.axhline(preprune_r2, color=viz.COLOR_REFERENCE, linestyle=":", linewidth=1.3,
                   label=f"预剪枝 d=3 折均值 R²={preprune_r2:.3f}")
    peak = float(s["descriptive_curve_peak_quantile"])
    peak_r2 = float(s["descriptive_curve_peak_mean_test_r2"])
    # 该峰值是"跨外层测试折平均"的描述性曲线最高点，含测试折信息，
    # 不是选参结果，也不能当作后剪枝的性能结论。
    viz.annotate_best(ax, peak, peak_r2,
                      f"描述性曲线峰值\n分位 {peak:.2f}（不作性能结论）", offset=(0, 18))
    ax.set_xlabel("剪枝强度：训练折剪枝路径 α 的分位位置")
    ax.set_ylabel(viz.axis_label("测试 R²", "r2"))
    ax.set_title("后剪枝强度与泛化性能")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    ax.plot(x, leaves, color=viz.COLOR_TUNED, marker="s", linestyle="--", label="平均叶节点数")
    ax.set_xlabel("剪枝强度：训练折剪枝路径 α 的分位位置")
    ax.set_ylabel("平均叶节点数（个）")
    ax.set_title("剪枝强度与树规模")
    ax.legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.set_xticks(np.round(np.arange(0, 1.01, 0.2), 1))

    fig.suptitle("代价复杂度后剪枝：候选 α 只在训练折内生成，外层测试折未参与选参",
                 fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    viz.save(fig, save_path)


def plot_postpruned_tree(interp: Dict[str, object], feature_names: List[str], save_path: Path):
    """真正的后剪枝树结构图（全数据重拟合，仅用于结构解释）。"""
    tree = interp["tree"]
    n_leaves = int(interp["leaves"])
    fig_w = min(10.0, max(6.8, 1.4 * n_leaves))
    fig, ax = plt.subplots(figsize=(fig_w, 6.6))
    plot_tree(tree, feature_names=feature_names, filled=True, rounded=True,
              precision=2, fontsize=10, ax=ax,
              impurity=True, node_ids=False, proportion=False)
    ax.set_title(
        f"后剪枝回归树（ccp_alpha={interp['alpha']:.4f}，叶节点 {n_leaves} 个，树深 {interp['depth']}）\n"
        f"全数据重拟合，仅展示分裂结构；训练 R²={interp['train_r2']:.3f} 不是泛化性能",
        fontsize=viz.TITLE_FONT_SIZE)
    ax.grid(False)
    viz.save(fig, save_path, "后剪枝")


def plot_prepruned_tree(
    X: np.ndarray, y: np.ndarray, feature_names: List[str], save_path: Path, depth: int = 3
):
    """预剪枝（max_depth=depth）树结构图。与后剪枝图是两个不同模型。"""
    imputer = SimpleImputer(strategy="median").fit(X)
    tree = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(imputer.transform(X), y)
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    plot_tree(tree, feature_names=feature_names, filled=True, rounded=True,
              precision=2, fontsize=10, ax=ax,
              impurity=True, node_ids=False, proportion=False)
    ax.set_title(
        f"预剪枝回归树（max_depth={depth}，叶节点 {tree.get_n_leaves()} 个）\n"
        f"全数据重拟合，仅展示分裂结构；与后剪枝图不是同一个模型",
        fontsize=viz.TITLE_FONT_SIZE)
    ax.grid(False)
    viz.save(fig, save_path, "预剪枝")


def plot_ridge_coefficients(ridge_res: Dict[str, object], feature_names: List[str], save_path: Path):
    """Ridge 系数：岭迹图 + 选定 α 下的排序条形图。

    岭迹图不按排名给 13 条线分配连续色图（那会把离散排名伪装成数值距离，
    且相邻色相难分辨）；改为高亮 |β| 前 5 的特征、其余统一浅灰，
    并在线端直接标注特征名，省掉 13 项图例。
    """
    alphas = ridge_res["alphas"]
    coef_matrix = np.asarray(ridge_res["coef_matrix"])
    best_alpha = ridge_res["best_record"]["alpha"]
    best_idx = int(np.argmin([abs(a - best_alpha) for a in alphas]))
    coef_best = coef_matrix[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 4.6),
                             gridspec_kw={"width_ratios": [1.12, 1]})

    ax = axes[0]
    order = np.argsort(-np.abs(coef_best))
    top_n = 5
    highlight = [viz.COLOR_BASELINE, viz.COLOR_TUNED, viz.COLOR_POSITIVE,
                 viz.COLOR_TRAIN, viz.COLOR_NEUTRAL]
    label_items = []
    for rank, j in enumerate(order):
        if rank < top_n:
            ax.plot(alphas, coef_matrix[:, j], marker="o", markersize=3.0,
                    linewidth=1.8, color=highlight[rank], zorder=3)
            label_items.append((coef_matrix[-1, j], feature_names[j],
                                highlight[rank], "bold", "normal"))
        else:
            ax.plot(alphas, coef_matrix[:, j], linewidth=1.0,
                    color="#c2c2c2", zorder=2)
    label_items.append((0.0, "其余 8 个特征", "#7a7a7a", "normal", "italic"))

    # 按末端真实 y 值从大到小排序，自适应分散纵向坐标，彻底避免标签重叠
    label_items.sort(key=lambda item: item[0], reverse=True)
    min_dist = 0.026
    adj_y = [item[0] for item in label_items]
    for i in range(1, len(adj_y)):
        if adj_y[i - 1] - adj_y[i] < min_dist:
            adj_y[i] = adj_y[i - 1] - min_dist

    for (orig_y, name, color, weight, style), y_pos in zip(label_items, adj_y):
        has_shift = abs(orig_y - y_pos) > 0.006
        ax.annotate(name, xy=(alphas[-1], orig_y),
                    xytext=(alphas[-1] * 1.08, y_pos),
                    textcoords="data",
                    fontsize=8, color=color, va="center",
                    fontweight=weight, fontstyle=style,
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=0.6, alpha=0.6) if has_shift else None)

    ax.axhline(0, color=viz.COLOR_REFERENCE, linestyle="--", linewidth=1.0)
    ax.axvline(best_alpha, color=viz.COLOR_TUNED, linestyle=":", linewidth=1.4)
    ax.annotate(f"选定 α={best_alpha:g}", xy=(best_alpha, ax.get_ylim()[1] * 0.92),
                xytext=(4, 0), textcoords="offset points", fontsize=8,
                color=viz.COLOR_TUNED, rotation=90, va="top")
    ax.set_xscale("log")
    ax.set_xlim(alphas[0] * 0.7, alphas[-1] * 3.2)
    ax.set_xlabel("正则化强度 α（对数刻度）")
    ax.set_ylabel("标准化回归系数 β")
    ax.set_title("岭迹：系数随 α 平滑收缩，无一归零")

    ax = axes[1]
    ordered = np.argsort(coef_best)
    vals = coef_best[ordered]
    names = [feature_names[j] for j in ordered]
    bar_colors = [viz.COLOR_POSITIVE if v >= 0 else viz.COLOR_NEGATIVE for v in vals]
    ax.barh(np.arange(len(vals)), vals, color=bar_colors, height=0.68)
    ax.set_yticks(np.arange(len(vals)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color=viz.COLOR_NEUTRAL, linewidth=1.0)
    ax.set_xlabel(f"标准化回归系数 β（α={best_alpha:g}）")
    ax.set_title(f"选中 α={best_alpha:g} 时的 13 个系数")
    span = max(abs(vals).max(), 1e-9)
    for i, v in enumerate(vals):
        ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), i, f"{v:.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
    ax.set_xlim(min(vals) - span * 0.28, max(vals) + span * 0.26)

    fig.suptitle("Ridge 回归：系数收缩轨迹与选定参数权重",
                 fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    viz.save(fig, save_path)


def plot_metric_conflict(
    tree_scan: List[Dict[str, object]],
    y_true: np.ndarray,
    save_path: Path,
    shallow: str = "3",
    deep: str = "4",
):
    """R² 与 MAE 排序逆序的误差结构证据。

    比较深度由调用方显式传入（旧版写死 3 与 5，与正文讨论的 3 与 4 不符）。
    """
    mapping = {r["max_depth"]: r for r in tree_scan}
    if shallow not in mapping or deep not in mapping:
        raise KeyError(f"深度 {shallow}/{deep} 不在扫描结果中")
    row_s, row_d = mapping[shallow], mapping[deep]
    pred_s, pred_d = row_s["oof_preds"], row_d["oof_preds"]

    err_s = np.abs(y_true - pred_s)
    sq_s = (y_true - pred_s) ** 2
    sq_d = (y_true - pred_d) ** 2

    large = err_s > 1.0
    p_large = large.mean() * 100
    p_se = sq_s[large].sum() / sq_s.sum() * 100
    p_mae = err_s[large].sum() / err_s.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 3.8))

    # (a) 大误差样本对两种误差总量的贡献占比
    ax = axes[0]
    cats = ["全部样本", f"|e|>1 的样本\n({large.sum()} 个, {p_large:.1f}%)"]
    x = np.arange(2)
    w = 0.36
    ax.bar(x - w / 2, [100, p_mae], width=w, color=viz.COLOR_BASELINE,
           label="占绝对误差总量（MAE）")
    ax.bar(x + w / 2, [100, p_se], width=w, color=viz.COLOR_TRAIN,
           label="占平方误差总量（R² 所用）")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("贡献占比（%）")
    ax.set_ylim(0, 112)
    ax.set_title(f"max_depth={shallow}：少数大误差样本主导平方误差")
    ax.legend(loc="upper left")
    for xi, (a, b) in enumerate(zip([100, p_mae], [100, p_se])):
        ax.text(xi - w / 2, a + 2, f"{a:.0f}%", ha="center", fontsize=8)
        ax.text(xi + w / 2, b + 2, f"{b:.0f}%", ha="center", fontsize=8)

    # (b) 深度加深后逐样本平方误差的变化
    ax = axes[1]
    diff = sq_d - sq_s
    bins = np.linspace(np.percentile(diff, 0.5), np.percentile(diff, 99.5), 28)
    ax.hist(diff, bins=bins, color=viz.COLOR_NEUTRAL, alpha=0.8, edgecolor="white",
            linewidth=0.5)
    ax.axvline(0, color=viz.COLOR_NEGATIVE, linestyle="--", linewidth=1.3,
               label="零点：误差无变化")
    ax.set_xlabel(f"逐样本平方误差变化 e²(d={deep}) − e²(d={shallow})")
    ax.set_ylabel("样本数（个）")
    ax.set_title(f"d={shallow}→{deep}：多数改善，少数急剧恶化")
    ax.legend(loc="upper left")

    idx_max = int(np.argmax(err_s))
    ax.annotate(
        f"最大误差样本 #{idx_max}\n真实 num={y_true[idx_max]:.0f}，"
        f"d={shallow} 预测 {pred_s[idx_max]:.2f}，d={deep} 预测 {pred_d[idx_max]:.2f}",
        xy=(diff[idx_max], 1.2),
        xytext=(-4, 34), textcoords="offset points",
        fontsize=8, ha="right",
        arrowprops=dict(arrowstyle="->", lw=0.9, color=viz.COLOR_NEUTRAL),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=viz.COLOR_REFERENCE, lw=0.7),
    )

    fig.suptitle(
        f"R² 与 MAE 排序逆序的误差结构证据：R² 分别为 {row_s['r2_fold_mean']:.3f} vs "
        f"{row_d['r2_fold_mean']:.3f}，MAE 分别为 {row_s['mae_fold_mean']:.3f} vs "
        f"{row_d['mae_fold_mean']:.3f}",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    viz.save(fig, save_path)
# 主流程
# --------------------------------------------------------------------------
def run_all_regression(data_dir: str = None) -> Dict[str, object]:
    """执行回归线全部实验，返回结果字典并生成图表。"""
    data_path = find_data_dir(data_dir)
    X, _, y_reg, feature_names = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    print("\n" + "=" * 78)
    print(">>> Task B: 回归实验（回归树 vs Ridge）")
    print(f"    数据: {data_path}  n={len(y_reg)}  特征={X.shape[1]}")
    print("=" * 78)

    # 0. 朴素参考线（两种口径都报）
    naive = naive_regression_reference(X, y_reg, cv)
    print("\n--- 0. 朴素参考线 ---")
    print(f"  官方脚本打印口径（全表均值）: R²=0.000 MAE={naive['full_table_mean']['mae']:.4f} "
          f"RMSE={naive['full_table_mean']['rmse']:.4f}")
    print(f"  训练折均值 DummyRegressor（折均值）: R²={naive['r2']:.4f} MAE={naive['mae']:.4f} "
          f"RMSE={naive['rmse']:.4f}")
    print(f"  训练折均值 DummyRegressor（OOF 汇总）: R²={naive['oof']['r2']:.4f} "
          f"MAE={naive['oof']['mae']:.4f} RMSE={naive['oof']['rmse']:.4f}")

    # 1. 预剪枝深度扫描
    print("\n--- 1. 回归树 max_depth 预剪枝扫描 ---")
    tree_scan = run_tree_depth_scan(X, y_reg, cv)
    print(f"{'max_depth':<11}{'R2':>8}{'MAE':>8}{'RMSE':>8}{'TrainR2':>9}"
          f"{'叶节点':>8}{'树深':>7}{'最小叶样本':>10}")
    for r in tree_scan:
        print(f"{r['max_depth']:<11}{r['r2_fold_mean']:>8.4f}{r['mae_fold_mean']:>8.4f}"
              f"{r['rmse_fold_mean']:>8.4f}{r['train_r2_fold_mean']:>9.4f}"
              f"{r['mean_leaves']:>8.1f}{r['actual_depth']:>7.1f}{r['min_leaf_size_mean']:>10.1f}")
    best_r2 = max(tree_scan, key=lambda r: r["r2_fold_mean"])
    best_mae = min(tree_scan, key=lambda r: r["mae_fold_mean"])
    print(f"[+] 最优 R² 深度: {best_r2['max_depth']} (R²={best_r2['r2_fold_mean']:.4f}, "
          f"MAE={best_r2['mae_fold_mean']:.4f})")
    print(f"[+] 最优 MAE 深度: {best_mae['max_depth']} (R²={best_mae['r2_fold_mean']:.4f}, "
          f"MAE={best_mae['mae_fold_mean']:.4f})")

    # 2. 无泄漏后剪枝
    print("\n--- 2. 回归树代价复杂度后剪枝（无泄漏：候选 α 仅在训练折内生成）---")
    ccp_res = run_tree_ccp_postpruning(X, y_reg, cv)
    s = ccp_res["summary"]
    print(f"{'分位':<8}{'平均α':>12}{'平均叶数':>10}{'平均树深':>10}{'测试R2':>10}")
    for q, a, lf, dp, r2 in zip(s["curve_quantile"], s["curve_mean_alpha"],
                                s["curve_mean_leaves"], s["curve_mean_depth"],
                                s["curve_mean_test_r2"]):
        print(f"{q:<8.2f}{a:>12.4f}{lf:>10.1f}{dp:>10.1f}{r2:>10.4f}")
    print(f"[+] 逐折内层选中的分位: {[f['selected_quantile'] for f in ccp_res['per_fold']]}")
    print(f"[+] 选中 α 中位数={s['selected_alpha_median']:.4f} "
          f"范围=[{s['selected_alpha_min']:.4f}, {s['selected_alpha_max']:.4f}]")
    print(f"[+] 剪枝前（α=0，全生长）折均值: R²={s['unpruned_fold_mean']['test_r2']:.4f} "
          f"MAE={s['unpruned_fold_mean']['test_mae']:.4f} "
          f"叶数={s['unpruned_fold_mean']['mean_leaves']:.1f} "
          f"树深={s['unpruned_fold_mean']['depth']:.1f}")
    print(f"[+] 剪枝后折均值: R²={s['pruned_fold_mean']['test_r2']:.4f} "
          f"MAE={s['pruned_fold_mean']['test_mae']:.4f} "
          f"叶数={s['pruned_fold_mean']['mean_leaves']:.1f} "
          f"树深={s['pruned_fold_mean']['depth']:.1f}")

    # 2b. 对称嵌套比较：预剪枝 vs 后剪枝
    print("\n--- 2b. 预剪枝 vs 后剪枝（完全对称的嵌套选参）---")
    nested_cmp = run_nested_tree_comparison(X, y_reg, cv)
    nc = nested_cmp["summary"]
    print(f"  预剪枝（内层选 max_depth）: R²={nc['prepruning']['test_r2']:.4f} "
          f"MAE={nc['prepruning']['test_mae']:.4f} 叶数={nc['prepruning']['leaves']:.1f} "
          f"树深={nc['prepruning']['depth']:.1f} 逐折选中深度={nc['selected_depths']}")
    print(f"  后剪枝（内层选 ccp_alpha）: R²={nc['postpruning']['test_r2']:.4f} "
          f"MAE={nc['postpruning']['test_mae']:.4f} 叶数={nc['postpruning']['leaves']:.1f} "
          f"树深={nc['postpruning']['depth']:.1f} 逐折选中分位={nc['selected_quantiles']}")
    print(f"  R² 差值（后剪枝 − 预剪枝）= {nc['r2_difference_post_minus_pre']:+.4f}")

    # 3. 解释性后剪枝树：分位取逐折内层选中分位的中位数，
    #    使图上的树与实际"嵌套选出的模型规模"一致，而不是用测试折曲线挑最好看的点。
    interp_quantile = float(np.median([f["selected_quantile"] for f in ccp_res["per_fold"]]))
    interp = select_alpha_for_interpretation(X, y_reg, interp_quantile)
    print(f"\n[解释性树] 全数据剪枝路径 α∈[{interp['alpha_range'][0]:.4f}, "
          f"{interp['alpha_range'][1]:.4f}]，共 {interp['n_candidate_alphas']} 个候选；"
          f"分位取逐折内层选中分位的中位数 {interp_quantile:.2f} → α={interp['alpha']:.4f}，"
          f"叶 {interp['leaves']} 个，深 {interp['depth']}，训练 R²={interp['train_r2']:.4f}"
          f"（训练集内表现，非泛化性能）")

    # 4. Ridge
    print("\n--- 3. Ridge α 扫描 ---")
    ridge_res = run_ridge_alpha_scan(X, y_reg, cv)
    print(f"{'α':<10}{'R2':>8}{'MAE':>8}{'RMSE':>8}{'TrainR2':>9}{'Ridge零系数':>12}{'Lasso零系数':>12}")
    for r, lz in zip(ridge_res["records"], ridge_res["lasso_zeros"]):
        print(f"{r['alpha']:<10}{r['r2_fold_mean']:>8.4f}{r['mae_fold_mean']:>8.4f}"
              f"{r['rmse_fold_mean']:>8.4f}{r['train_r2_fold_mean']:>9.4f}"
              f"{r['n_zero_coefs']:>12d}{lz['n_zero_coefs']:>12d}")
    best_ridge = ridge_res["best_record"]
    print(f"[+] 最优 Ridge（按折均值 R²）: α={best_ridge['alpha']} "
          f"R²={best_ridge['r2_fold_mean']:.4f} MAE={best_ridge['mae_fold_mean']:.4f}")
    print("\n[13 特征系数] α→0（全数据 OLS） vs 选定 α：" )
    selected_alpha = best_ridge["alpha"]
    selected_coefs = best_ridge["coefs"]
    print(f"{'特征':<10}{'OLS(α→0)':>12}{f'Ridge(α={selected_alpha:g})':>20}{'相对收缩':>12}")
    for name, c0, c1 in zip(feature_names, ridge_res["ols_coefs"], selected_coefs):
        ratio = (abs(c1) / abs(c0)) if abs(c0) > 1e-12 else float("nan")
        print(f"{name:<10}{c0:>12.4f}{c1:>20.4f}{ratio:>12.3f}")

    # 5. 图表
    shallow = best_r2["max_depth"]
    deep = best_mae["max_depth"]
    plot_tree_depth_scan(tree_scan, FIG_DIR / "reg_tree_depth_scan.png",
                         best_r2_depth=shallow, best_mae_depth=deep)
    plot_ccp_curve(ccp_res, FIG_DIR / "reg_ccp_curve.png",
                   preprune_r2=best_r2["r2_fold_mean"])
    plot_postpruned_tree(interp, feature_names, FIG_DIR / "reg_tree_structure.png")
    plot_prepruned_tree(X, y_reg, feature_names, FIG_DIR / "reg_tree_prepruned_d3.png", depth=3)
    plot_ridge_coefficients(ridge_res, feature_names, FIG_DIR / "reg_ridge_coefficients.png")
    plot_metric_conflict(tree_scan, y_reg, FIG_DIR / "reg_metric_conflict.png",
                         shallow=shallow, deep=deep)

    summary = {
        "data_dir": str(data_path),
        "n_samples": int(len(y_reg)),
        "naive_reference": naive,
        "tree_scan": tree_scan,
        "best_tree_r2": {k: v for k, v in best_r2.items() if k != "oof_preds"},
        "best_tree_mae": {k: v for k, v in best_mae.items() if k != "oof_preds"},
        "ccp_pruning": ccp_res,
        "nested_tree_comparison": nested_cmp,
        "ccp_interpretation_tree": {
            k: v for k, v in interp.items() if k not in ("tree", "imputer")
        },
        "ridge_scan": {
            "alphas": ridge_res["alphas"],
            "records": ridge_res["records"],
            "ols_coefs": ridge_res["ols_coefs"],
            "ols_intercept": ridge_res["ols_intercept"],
            "lasso_zeros": ridge_res["lasso_zeros"],
            "best_record": best_ridge,
        },
        "feature_names": feature_names,
        "metric_conflict_depths": {"shallow": shallow, "deep": deep},
        "run_metadata": {"random_seed": SEED, "cv": "splits.json 固定五折", "inner_folds": INNER_FOLDS},
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task B: 回归实验")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    args = parser.parse_args()
    run_all_regression(args.data_dir)
