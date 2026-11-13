"""BME1322 Assignment 4: 四项消融与对照实验。

1. 特征消融：移除 ca 与 thal 对分类与回归模型的影响；
2. 预处理消融：标准化 vs 不标准化，含最优 C 漂移与**逐折收敛诊断**；
3. 划分稳定性：10 次随机 80/20 单次划分 vs 固定五折。
   每次划分只在训练集上拟合中位数填补器，再作用于测试集（无折外填补）；
4. 模型容量消融：Ridge + 二次多项式特征扩增。

关于收敛（重要）：SVM 在未标准化数据上条件数极差，若给 ``max_iter`` 设上限，
求解器可能提前终止。旧版用 ``max_iter=20000`` 并屏蔽 ``ConvergenceWarning``，
把大量未收敛结果当成正常指标，进而得出了"不标准化时 C 越大越差"的错误敏感性结论。
本版两个对照臂使用**相同**的迭代预算（``max_iter=-1``，即不设上限），
并逐折记录 ``n_iter``、``fit_status`` 与是否触发收敛警告；任何未收敛组合都会被标记。
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

from assignment4.utils import (
    RANDOM_SEED,
    evaluate_classifier_cv,
    evaluate_classifier_detailed,
    evaluate_regressor_cv,
    evaluate_regressor_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
    make_pipeline,
)
from assignment4 import viz
from assignment4.utils import ensure_utf8_stdout

ensure_utf8_stdout()

viz.apply_style()


FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED = RANDOM_SEED

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
SPLIT_SEEDS = list(range(10))
CAPACITY_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


# --------------------------------------------------------------------------
# 消融 1：特征消融
# --------------------------------------------------------------------------
def run_ablation_features(data_dir: str = None) -> Dict[str, object]:
    """移除 ca 与 thal 后重跑分类与回归。"""
    path = find_data_dir(data_dir)
    cv = load_splits(str(path))

    X_full, y_cls, y_reg, full_features = load_dataset(str(path))
    X_sub, _, _, sub_features = load_dataset(str(path), drop_features=["ca", "thal"])

    models_cls = {
        "Linear SVM (C=1)": (SVC(kernel="linear", C=1.0), True),
        "RBF SVM (C=1)": (SVC(kernel="rbf", C=1.0), True),
    }
    models_reg = {
        "Ridge (alpha=1)": (Ridge(alpha=1.0), True),
        "Regression Tree (d=3)": (DecisionTreeRegressor(max_depth=3, random_state=SEED), False),
    }

    cls_res = {}
    for name, (model, scale) in models_cls.items():
        full = evaluate_classifier_cv(model, X_full, y_cls, cv, scale=scale)
        sub = evaluate_classifier_cv(model, X_sub, y_cls, cv, scale=scale)
        cls_res[name] = {
            "full_auc": full["auc"], "sub_auc": sub["auc"],
            "delta_auc": sub["auc"] - full["auc"],
            "full_f1": full["f1"], "sub_f1": sub["f1"],
            "delta_f1": sub["f1"] - full["f1"],
            "full_accuracy": full["accuracy"], "sub_accuracy": sub["accuracy"],
        }

    reg_res = {}
    for name, (model, scale) in models_reg.items():
        full = evaluate_regressor_cv(model, X_full, y_reg, cv, scale=scale)
        sub = evaluate_regressor_cv(model, X_sub, y_reg, cv, scale=scale)
        reg_res[name] = {
            "full_r2": full["r2"], "sub_r2": sub["r2"],
            "delta_r2": sub["r2"] - full["r2"],
            "full_mae": full["mae"], "sub_mae": sub["mae"],
            "delta_mae": sub["mae"] - full["mae"],
            "full_rmse": full["rmse"], "sub_rmse": sub["rmse"],
        }

    # 剔除后树的根节点特征，用于解释变化方向
    from sklearn.tree import DecisionTreeRegressor as DTR

    root_features = {}
    for tag, Xd, names in [("full", X_full, full_features), ("sub", X_sub, sub_features)]:
        imp = SimpleImputer(strategy="median").fit(Xd)
        t = DTR(max_depth=1, random_state=SEED).fit(imp.transform(Xd), y_reg)
        idx = int(t.tree_.feature[0])
        root_features[tag] = {
            "feature": names[idx] if idx >= 0 else "leaf",
            "threshold": float(t.tree_.threshold[0]),
        }

    return {
        "cls": cls_res,
        "reg": reg_res,
        "n_features_full": int(X_full.shape[1]),
        "n_features_sub": int(X_sub.shape[1]),
        "sub_features": sub_features,
        "root_split": root_features,
    }


# --------------------------------------------------------------------------
# 消融 2：标准化对照（含收敛诊断）
# --------------------------------------------------------------------------
def _scan_linear(X, y_cls, cv, c_values, scale: bool, max_iter: int):
    records = []
    for c in c_values:
        det = evaluate_classifier_detailed(
            SVC(kernel="linear", C=c, max_iter=max_iter), X, y_cls, cv, scale=scale)
        fm = det["fold_mean"]
        records.append({
            "C": float(c),
            "auc_fold_mean": fm["auc"],
            "f1_fold_mean": fm["f1_pos"],
            "accuracy_fold_mean": fm["accuracy"],
            "n_iter": [f["n_iter"] for f in det["per_fold"]],
            "converged": [bool(f["converged"]) for f in det["per_fold"]],
            "failed_folds": det["failed_folds"],
            "all_converged": det["all_converged"],
            "max_iter_setting": max_iter,
        })
    return records


def run_ablation_scaling(data_dir: str = None) -> Dict[str, object]:
    """标准化 vs 不标准化：Linear SVM 的 C 扫描 + RBF / 树 / Ridge 对照。

    两个对照臂都使用 ``max_iter=-1``（不设上限），保证可比。
    另外单独复现旧版 ``max_iter=20000`` 的截断结果，用来说明旧结论的来源。
    """
    path = find_data_dir(data_dir)
    X, y_cls, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    scaled = _scan_linear(X, y_cls, cv, C_VALUES, scale=True, max_iter=-1)
    unscaled = _scan_linear(X, y_cls, cv, C_VALUES, scale=False, max_iter=-1)
    legacy_capped = _scan_linear(X, y_cls, cv, C_VALUES, scale=False, max_iter=20000)

    best_scaled = max(scaled, key=lambda r: r["auc_fold_mean"])
    best_unscaled = max(unscaled, key=lambda r: r["auc_fold_mean"])

    rbf_scale = evaluate_classifier_detailed(SVC(kernel="rbf", C=1.0), X, y_cls, cv, scale=True)
    rbf_noscale = evaluate_classifier_detailed(
        SVC(kernel="rbf", C=1.0, max_iter=-1), X, y_cls, cv, scale=False)

    tree_scale = evaluate_regressor_detailed(
        DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=True)
    tree_noscale = evaluate_regressor_detailed(
        DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=False)
    ridge_scale = evaluate_regressor_detailed(Ridge(alpha=1.0), X, y_reg, cv, scale=True)
    ridge_noscale = evaluate_regressor_detailed(Ridge(alpha=1.0), X, y_reg, cv, scale=False)

    # 条件数证据
    cond_full = float(np.linalg.cond(np.nan_to_num(X, nan=float(np.nanmedian(X)))))
    Xs = StandardScaler().fit_transform(np.nan_to_num(X, nan=float(np.nanmedian(X))))
    cond_scaled = float(np.linalg.cond(Xs))

    return {
        "c_values": C_VALUES,
        "scaled_linear": scaled,
        "unscaled_linear": unscaled,
        "legacy_capped_unscaled": legacy_capped,
        "best_scaled": best_scaled,
        "best_unscaled": best_unscaled,
        "c_drift": bool(abs(best_scaled["C"] - best_unscaled["C"]) > 1e-12),
        "rbf_scale": rbf_scale,
        "rbf_noscale": rbf_noscale,
        "tree_scale": tree_scale,
        "tree_noscale": tree_noscale,
        "ridge_scale": ridge_scale,
        "ridge_noscale": ridge_noscale,
        "condition_number_unscaled": cond_full,
        "condition_number_scaled": cond_scaled,
        "max_iter_used": -1,
    }


# --------------------------------------------------------------------------
# 消融 3：划分稳定性（无折外填补）
# --------------------------------------------------------------------------
def run_ablation_split_stability(
    data_dir: str = None,
    seeds: List[int] = SPLIT_SEEDS,
    legacy_full_impute: bool = True,
) -> Dict[str, object]:
    """10 次随机 80/20 划分 vs 固定五折。

    每次划分后**只在训练集**上拟合中位数填补器，再作用于测试集（Pipeline）。
    为核对修复前后的数值变化，另跑一遍旧版（全表先填补再划分）作为对照，
    该对照仅用于量化泄漏影响，不作为结果使用。
    """
    path = find_data_dir(data_dir)
    X, _, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    tree_cv = evaluate_regressor_cv(
        DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=False)

    r2_list, mae_list, train_r2_list, n_train, n_test = [], [], [], [], []
    for s in seeds:
        idx = np.arange(len(y_reg))
        tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=s, shuffle=True)
        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", DecisionTreeRegressor(max_depth=3, random_state=SEED)),
        ])
        pipe.fit(X[tr_idx], y_reg[tr_idx])
        pred = pipe.predict(X[te_idx])
        r2_list.append(float(r2_score(y_reg[te_idx], pred)))
        mae_list.append(float(mean_absolute_error(y_reg[te_idx], pred)))
        train_r2_list.append(float(r2_score(y_reg[tr_idx], pipe.predict(X[tr_idx]))))
        n_train.append(int(len(tr_idx)))
        n_test.append(int(len(te_idx)))

    result = {
        "seeds": [int(s) for s in seeds],
        "split_r2": r2_list,
        "split_mae": mae_list,
        "split_train_r2": train_r2_list,
        "n_train": n_train,
        "n_test": n_test,
        "min_r2": float(np.min(r2_list)),
        "max_r2": float(np.max(r2_list)),
        "mean_r2": float(np.mean(r2_list)),
        "std_r2": float(np.std(r2_list, ddof=0)),
        "median_r2": float(np.median(r2_list)),
        "range_r2": float(np.max(r2_list) - np.min(r2_list)),
        "cv_r2": float(tree_cv["r2"]),
        "cv_mae": float(tree_cv["mae"]),
        "imputation": "每次划分内，训练集中位数填补 → 应用于测试集",
    }

    if legacy_full_impute:
        X_imp = SimpleImputer(strategy="median").fit_transform(X)
        legacy = []
        for s in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_imp, y_reg, test_size=0.2, random_state=s, shuffle=True)
            m = DecisionTreeRegressor(max_depth=3, random_state=SEED).fit(X_tr, y_tr)
            legacy.append(float(r2_score(y_te, m.predict(X_te))))
        result["legacy_full_table_impute"] = {
            "split_r2": legacy,
            "min_r2": float(np.min(legacy)),
            "max_r2": float(np.max(legacy)),
            "mean_r2": float(np.mean(legacy)),
            "std_r2": float(np.std(legacy, ddof=0)),
            "max_abs_diff_vs_fixed": float(np.max(np.abs(np.asarray(legacy) - np.asarray(r2_list)))),
            "identical": bool(np.allclose(legacy, r2_list, atol=0, rtol=0)),
        }
    return result


# --------------------------------------------------------------------------
# 消融 4：模型容量
# --------------------------------------------------------------------------
def run_ablation_capacity(data_dir: str = None) -> Dict[str, object]:
    """Ridge + 二次多项式特征（13 → 104 维）。"""
    path = find_data_dir(data_dir)
    X, _, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    records = []
    for a in CAPACITY_ALPHAS:
        orig = evaluate_regressor_detailed(Ridge(alpha=a), X, y_reg, cv, scale=True)
        poly_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=a)),
        ])
        poly_det = evaluate_regressor_detailed(poly_pipe, X, y_reg, cv, scale=False)
        records.append({
            "alpha": float(a),
            "r2_orig": orig["fold_mean"]["r2"],
            "mae_orig": orig["fold_mean"]["mae"],
            "r2_poly": poly_det["fold_mean"]["r2"],
            "mae_poly": poly_det["fold_mean"]["mae"],
            "train_r2_poly": poly_det["fold_mean"]["train_r2"],
            "delta_r2": poly_det["fold_mean"]["r2"] - orig["fold_mean"]["r2"],
        })

    poly_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    poly_pipe.fit(X, y_reg)
    n_poly_features = int(poly_pipe.named_steps["poly"].n_output_features_)

    best_poly = max(records, key=lambda r: r["r2_poly"])
    return {
        "alphas": CAPACITY_ALPHAS,
        "records": records,
        "n_poly_features": n_poly_features,
        "best_poly": best_poly,
        "best_orig": max(records, key=lambda r: r["r2_orig"]),
    }


# --------------------------------------------------------------------------
# 绘图（统一走 viz.py 的样式与色彩语义）
# --------------------------------------------------------------------------
def _save(fig, path: Path, msg: str):
    viz.save(fig, path, msg)


def plot_feature_ablation(feat_res: Dict[str, object], save_path: Path):
    """特征消融：分类 AUC 与回归 R² 分两个面板，避免混用量纲。

    分类与回归指标的数值含义不同，放在同一纵轴会误导读者，
    因此拆成 (a) 分类 AUC 与 (b) 回归 R² 两个独立面板。
    """
    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 4.0),
                             sharey=False)

    cls_names = ["Linear SVM\n(C=1)", "RBF SVM\n(C=1)"]
    cls_keys = ["Linear SVM (C=1)", "RBF SVM (C=1)"]
    reg_names = ["Ridge\n(α=1)", "回归树\n(d=3)"]
    reg_keys = ["Ridge (alpha=1)", "Regression Tree (d=3)"]

    ax = axes[0]
    full = [feat_res["cls"][k]["full_auc"] for k in cls_keys]
    sub = [feat_res["cls"][k]["sub_auc"] for k in cls_keys]
    x = np.arange(len(cls_names))
    w = 0.34
    ax.bar(x - w / 2, full, width=w, color=viz.COLOR_BASELINE, label="全特征（含 ca, thal）")
    ax.bar(x + w / 2, sub, width=w, color=viz.COLOR_TUNED, label="剔除 ca, thal")
    for i in range(len(cls_names)):
        d = sub[i] - full[i]
        ax.text(x[i] - w / 2, full[i] + 0.012, f"{full[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, sub[i] + 0.012, f"{sub[i]:.3f}", ha="center", fontsize=8)
        higher_y = max(full[i], sub[i]) + 0.052
        ax.text(x[i], higher_y, f"Δ={d:+.3f}",
                ha="center", fontsize=8.5, color=viz.COLOR_NEGATIVE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#d0d0d0",
                          linewidth=0.6, alpha=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(cls_names)
    ax.set_ylabel(viz.axis_label("AUC", "auc"))
    ax.set_ylim(0, 1.08)
    n_down = sum(1 for d in (sub[i] - full[i] for i in range(len(cls_names))) if d < 0)
    ax.set_title(f"分类：{n_down}/{len(cls_names)} 个模型的 AUC 下降")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]
    full_r = [feat_res["reg"][k]["full_r2"] for k in reg_keys]
    sub_r = [feat_res["reg"][k]["sub_r2"] for k in reg_keys]
    x = np.arange(len(reg_names))
    ax.bar(x - w / 2, full_r, width=w, color=viz.COLOR_BASELINE, label="全特征（含 ca, thal）")
    ax.bar(x + w / 2, sub_r, width=w, color=viz.COLOR_TUNED, label="剔除 ca, thal")
    for i in range(len(reg_names)):
        d = sub_r[i] - full_r[i]
        ax.text(x[i] - w / 2, full_r[i] + 0.012, f"{full_r[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, sub_r[i] + 0.012, f"{sub_r[i]:.3f}", ha="center", fontsize=8)
        color = viz.COLOR_POSITIVE if d > 0 else viz.COLOR_NEGATIVE
        higher_y = max(full_r[i], sub_r[i]) + 0.052
        ax.text(x[i], higher_y, f"Δ={d:+.3f}",
                ha="center", fontsize=8.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#d0d0d0",
                          linewidth=0.6, alpha=0.9))
    ax.axhline(0, color=viz.COLOR_NEUTRAL, linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_names)
    ax.set_ylabel(viz.axis_label("R²", "r2"))
    ax.set_ylim(0, 0.78)
    ridge_delta = feat_res["reg"]["Ridge (alpha=1)"]["delta_r2"]
    tree_delta = feat_res["reg"]["Regression Tree (d=3)"]["delta_r2"]
    ax.set_title(f"回归：Ridge {ridge_delta:+.3f}，回归树 {tree_delta:+.3f}")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("特征消融：剔除确诊期特征 ca 与 thal 对分类与回归的影响",
                 fontsize=viz.TITLE_FONT_SIZE)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    _save(fig, save_path, "特征消融")


def plot_split_stability(split_res: Dict[str, object], save_path: Path):
    """10 次 80/20 单次划分的 R² 分布 vs 固定五折参考线。

    每个点代表一次真实划分（show the dots），不把 10 次划分当成独立实验重复。
    """
    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 3.9))
    r2s = np.asarray(split_res["split_r2"], dtype=float)
    seeds = split_res["seeds"]

    jitter = (np.arange(len(r2s)) % 5 - 2) * 0.012
    ax.scatter(np.full(len(r2s), 1.0) + jitter, r2s, s=46, color=viz.COLOR_TUNED,
               edgecolor="white", linewidth=0.6, zorder=3,
               label=f"{len(r2s)} 次随机 80/20 划分（seed 0–{len(r2s)-1}）")

    bp = ax.boxplot([r2s], positions=[1.0], widths=0.34, patch_artist=True,
                    showfliers=False, zorder=2)
    for patch in bp["boxes"]:
        patch.set(facecolor=viz.COLOR_TUNED, alpha=0.16, edgecolor=viz.COLOR_TUNED)
    for key in ("medians",):
        for line in bp[key]:
            line.set(color=viz.COLOR_TUNED, linewidth=1.6)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set(color=viz.COLOR_NEUTRAL, linewidth=1.0)

    ax.axhline(split_res["cv_r2"], color=viz.COLOR_VALID, linestyle="--", linewidth=1.8,
               label=f"固定五折折均值 R² = {split_res['cv_r2']:.3f}")
    ax.axhline(split_res["mean_r2"], color=viz.COLOR_REFERENCE, linestyle=":", linewidth=1.3,
               label=f"10 次划分均值 = {split_res['mean_r2']:.3f}")

    for i, (r, s) in enumerate(zip(r2s, seeds)):
        if r == r2s.min() or r == r2s.max():
            ax.annotate(f"seed {s}\n{r:.3f}", (1.0 + jitter[i], r),
                        xytext=(16, 0 if r == r2s.max() else -4),
                        textcoords="offset points", fontsize=8,
                        color=viz.COLOR_NEGATIVE if r < 0 else viz.COLOR_NEUTRAL,
                        va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.7, color=viz.COLOR_REFERENCE))

    ax.set_xticks([1.0])
    ax.set_xticklabels(["回归树 (max_depth=3)"])
    ax.set_xlim(0.55, 1.45)
    ax.set_ylabel(viz.axis_label("单次划分测试集 R²", "r2"))
    ax.set_title(
        f"单次划分的不稳定性（每次划分内独立拟合中位数填补）\n"
        f"R² 极差 {split_res['range_r2']:.3f}，标准差 {split_res['std_r2']:.3f}",
        fontsize=viz.TITLE_FONT_SIZE)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, save_path, "划分稳定性")


def plot_capacity_ablation(cap_res: Dict[str, object], save_path: Path):
    """Ridge 原始 13 维 vs 二次多项式扩增特征。"""
    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 4.0))
    alphas = cap_res["alphas"]

    ax.plot(alphas, [r["r2_orig"] for r in cap_res["records"]],
            color=viz.COLOR_BASELINE, marker="o", label="原始 13 维线性特征")
    ax.plot(alphas, [r["r2_poly"] for r in cap_res["records"]],
            color=viz.COLOR_TUNED, marker="s", linestyle="--",
            label=f"二次多项式 {cap_res['n_poly_features']} 维特征")

    ax.set_xscale("log")
    ax.set_xlabel("正则化强度 α（对数刻度）")
    ax.set_ylabel(viz.axis_label("五折折均值 R²", "r2"))
    ax.set_title(
        "模型容量消融：二次特征需极强正则化才追平线性模型",
        fontsize=viz.TITLE_FONT_SIZE)

    best_poly = cap_res["best_poly"]
    ax.annotate(
        f"α={best_poly['alpha']:g}: {best_poly['r2_poly']:.3f}\n（弱正则化下严重过拟合）",
        xy=(best_poly["alpha"], best_poly["r2_poly"]),
        xytext=(10, -34), textcoords="offset points", fontsize=8,
        color=viz.COLOR_TUNED,
        arrowprops=dict(arrowstyle="->", lw=0.8, color=viz.COLOR_TUNED))

    ax.legend(loc="lower right")
    _save(fig, save_path, "容量消融")
# --------------------------------------------------------------------------
def run_all_ablations(data_dir: str = None) -> Dict[str, object]:
    """运行四项消融实验并输出汇总。"""
    print("\n" + "=" * 78)
    print(">>> 四项消融与对照实验")
    print("=" * 78)

    print("\n--- 1. 特征消融（移除 ca, thal）---")
    feat_res = run_ablation_features(data_dir)
    print(f"{'模型':<26}{'全特征':>10}{'去 ca/thal':>12}{'Δ':>10}  口径")
    for name, r in feat_res["cls"].items():
        print(f"{name:<26}{r['full_auc']:>10.4f}{r['sub_auc']:>12.4f}{r['delta_auc']:>+10.4f}  AUC")
    for name, r in feat_res["reg"].items():
        print(f"{name:<26}{r['full_r2']:>10.4f}{r['sub_r2']:>12.4f}{r['delta_r2']:>+10.4f}  R²")
    print(f"  根节点分裂特征: 全特征={feat_res['root_split']['full']['feature']} "
          f"→ 剔除后={feat_res['root_split']['sub']['feature']}")

    print("\n--- 2. 预处理标准化消融（两臂均 max_iter=-1，逐折检查收敛）---")
    scale_res = run_ablation_scaling(data_dir)
    print(f"{'C':<8}{'标准化AUC':>12}{'标准化F1':>10}{'未收敛':>8}"
          f"{'不标准化AUC':>14}{'不标准化F1':>12}{'未收敛':>8}{'未收敛折':>12}")
    for s, u in zip(scale_res["scaled_linear"], scale_res["unscaled_linear"]):
        print(f"{s['C']:<8}{s['auc_fold_mean']:>12.4f}{s['f1_fold_mean']:>10.4f}"
              f"{len(s['failed_folds']):>8}{u['auc_fold_mean']:>14.4f}{u['f1_fold_mean']:>12.4f}"
              f"{len(u['failed_folds']):>8}{str(u['failed_folds']):>12}")
    print(f"  最优 C：标准化={scale_res['best_scaled']['C']:g} "
          f"(AUC={scale_res['best_scaled']['auc_fold_mean']:.4f}) | "
          f"不标准化={scale_res['best_unscaled']['C']:g} "
          f"(AUC={scale_res['best_unscaled']['auc_fold_mean']:.4f}) | "
          f"C 漂移={scale_res['c_drift']}")
    print(f"  RBF SVM (C=1)：标准化 AUC={scale_res['rbf_scale']['fold_mean']['auc']:.4f} "
          f"vs 不标准化 AUC={scale_res['rbf_noscale']['fold_mean']['auc']:.4f}")
    print(f"  回归树 (d=3)：标准化 R²={scale_res['tree_scale']['fold_mean']['r2']:.4f} "
          f"vs 不标准化 R²={scale_res['tree_noscale']['fold_mean']['r2']:.4f}")
    print(f"  Ridge (α=1)：标准化 R²={scale_res['ridge_scale']['fold_mean']['r2']:.4f} "
          f"vs 不标准化 R²={scale_res['ridge_noscale']['fold_mean']['r2']:.4f}")
    print("  旧版对照（不标准化, max_iter=20000 截断）：")
    for r in scale_res["legacy_capped_unscaled"]:
        print(f"    C={r['C']:<7} AUC={r['auc_fold_mean']:.4f} 未收敛折={r['failed_folds']}")

    print("\n--- 3. 划分稳定性（10 次 80/20，折内填补 vs 固定五折）---")
    split_res = run_ablation_split_stability(data_dir)
    print(f"  10 次 R²: {[round(v, 4) for v in split_res['split_r2']]}")
    print(f"  最小={split_res['min_r2']:.4f} 最大={split_res['max_r2']:.4f} "
          f"均值={split_res['mean_r2']:.4f} 标准差={split_res['std_r2']:.4f}")
    print(f"  固定五折 R²={split_res['cv_r2']:.4f} MAE={split_res['cv_mae']:.4f}")
    if "legacy_full_table_impute" in split_res:
        lg = split_res["legacy_full_table_impute"]
        print(f"  旧版（全表先填补）R²: 均值={lg['mean_r2']:.4f} 标准差={lg['std_r2']:.4f} "
              f"与修复版最大绝对差={lg['max_abs_diff_vs_fixed']:.6f} 完全相同={lg['identical']}")

    print("\n--- 4. 模型容量消融（Ridge + 二次多项式）---")
    cap_res = run_ablation_capacity(data_dir)
    print(f"{'α':<10}{'原始13维 R²':>16}{'多项式' + str(cap_res['n_poly_features']) + '维 R²':>18}"
          f"{'Δ':>10}{'多项式训练R²':>14}")
    for r in cap_res["records"]:
        print(f"{r['alpha']:<10}{r['r2_orig']:>16.4f}{r['r2_poly']:>18.4f}"
              f"{r['delta_r2']:>+10.4f}{r['train_r2_poly']:>14.4f}")

    plot_feature_ablation(feat_res, FIG_DIR / "ablation_feature.png")
    plot_split_stability(split_res, FIG_DIR / "ablation_split_stability.png")
    plot_capacity_ablation(cap_res, FIG_DIR / "ablation_capacity.png")

    return {
        "feat_res": feat_res,
        "scale_res": {
            k: v for k, v in scale_res.items()
            if k not in ("rbf_scale", "rbf_noscale", "tree_scale", "tree_noscale",
                         "ridge_scale", "ridge_noscale")
        },
        "scale_res_details": {
            "rbf_scale_fold_mean": scale_res["rbf_scale"]["fold_mean"],
            "rbf_scale_oof": scale_res["rbf_scale"]["oof"],
            "rbf_noscale_fold_mean": scale_res["rbf_noscale"]["fold_mean"],
            "rbf_noscale_oof": scale_res["rbf_noscale"]["oof"],
            "rbf_noscale_per_fold": scale_res["rbf_noscale"]["per_fold"],
            "tree_scale_fold_mean": scale_res["tree_scale"]["fold_mean"],
            "tree_noscale_fold_mean": scale_res["tree_noscale"]["fold_mean"],
            "ridge_scale_fold_mean": scale_res["ridge_scale"]["fold_mean"],
            "ridge_noscale_fold_mean": scale_res["ridge_noscale"]["fold_mean"],
            "ridge_noscale_per_fold": scale_res["ridge_noscale"]["per_fold"],
        },
        "split_res": split_res,
        "cap_res": cap_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="四项消融与对照实验")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    args = parser.parse_args()
    run_all_ablations(args.data_dir)
