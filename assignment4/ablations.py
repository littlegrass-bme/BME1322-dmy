"""BME1322 Assignment 4: 四项消融与对照实验
1. 特征消融：移除 ca 与 thal 对分类与回归模型的影响对比及临床伦理思考；
2. 预处理消融：标准化 vs 不标准化对照、最优 C 漂移与距离/树模型机理解析；
3. 数据划分稳定性：10 个随机种子 80/20 单次划分 vs 固定 5 折交叉验证方差分析；
4. 模型容量消融：Ridge 二次多项式特征扩增与强正则化容量变化对比。
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# 引入项目基础路径
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.utils import (
    evaluate_classifier_cv,
    evaluate_regressor_cv,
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


def run_ablation_features(data_dir: str = None) -> Dict[str, object]:
    """消融实验 1：特征消融（移除 ca 和 thal）。"""
    path = find_data_dir(data_dir)
    cv = load_splits(str(path))

    # 全特征数据
    X_full, y_cls, y_reg, _ = load_dataset(str(path))
    # 移除 ca 和 thal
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
        res_full = evaluate_classifier_cv(model, X_full, y_cls, cv, scale=scale)
        res_sub = evaluate_classifier_cv(model, X_sub, y_cls, cv, scale=scale)
        cls_res[name] = {
            "full_auc": res_full["auc"],
            "sub_auc": res_sub["auc"],
            "delta_auc": res_sub["auc"] - res_full["auc"],
            "full_f1": res_full["f1"],
            "sub_f1": res_sub["f1"],
            "delta_f1": res_sub["f1"] - res_full["f1"],
        }

    reg_res = {}
    for name, (model, scale) in models_reg.items():
        res_full = evaluate_regressor_cv(model, X_full, y_reg, cv, scale=scale)
        res_sub = evaluate_regressor_cv(model, X_sub, y_reg, cv, scale=scale)
        reg_res[name] = {
            "full_r2": res_full["r2"],
            "sub_r2": res_sub["r2"],
            "delta_r2": res_sub["r2"] - res_full["r2"],
            "full_mae": res_full["mae"],
            "sub_mae": res_sub["mae"],
            "delta_mae": res_sub["mae"] - res_full["mae"],
        }

    return {"cls": cls_res, "reg": reg_res}


def run_ablation_scaling(data_dir: str = None) -> Dict[str, object]:
    """消融实验 2：预处理消融（标准化 vs 不标准化对照及 C 漂移）。"""
    path = find_data_dir(data_dir)
    X, y_cls, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    c_vals = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    scaled_linear = []
    unscaled_linear = []

    for c in c_vals:
        m_s = SVC(kernel="linear", C=c)
        r_scale = evaluate_classifier_cv(m_s, X, y_cls, cv, scale=True)
        m_u = SVC(kernel="linear", C=c, max_iter=20000)
        r_noscale = evaluate_classifier_cv(m_u, X, y_cls, cv, scale=False)
        scaled_linear.append({"C": c, "auc": r_scale["auc"], "f1": r_scale["f1"]})
        unscaled_linear.append({"C": c, "auc": r_noscale["auc"], "f1": r_noscale["f1"]})

    # RBF SVM 对比
    rbf_scale = evaluate_classifier_cv(SVC(kernel="rbf", C=1.0), X, y_cls, cv, scale=True)
    rbf_noscale = evaluate_classifier_cv(SVC(kernel="rbf", C=1.0, max_iter=20000), X, y_cls, cv, scale=False)

    # 树模型与岭回归对比
    tree_scale = evaluate_regressor_cv(DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=True)
    tree_noscale = evaluate_regressor_cv(DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=False)

    ridge_scale = evaluate_regressor_cv(Ridge(alpha=1.0), X, y_reg, cv, scale=True)
    ridge_noscale = evaluate_regressor_cv(Ridge(alpha=1.0), X, y_reg, cv, scale=False)

    return {
        "c_vals": c_vals,
        "scaled_linear": scaled_linear,
        "unscaled_linear": unscaled_linear,
        "rbf_scale": rbf_scale,
        "rbf_noscale": rbf_noscale,
        "tree_scale": tree_scale,
        "tree_noscale": tree_noscale,
        "ridge_scale": ridge_scale,
        "ridge_noscale": ridge_noscale,
    }


def run_ablation_split_stability(data_dir: str = None, seeds: List[int] = list(range(10))) -> Dict[str, object]:
    """消融实验 3：数据划分稳定性（10 次随机 80/20 划分 vs 5折交叉验证）。"""
    path = find_data_dir(data_dir)
    X, _, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    # 固定 5 折表现
    tree_cv = evaluate_regressor_cv(DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y_reg, cv, scale=False)
    cv_r2 = tree_cv["r2"]

    # 10 次 80/20 划分
    pipe_impute = make_pipeline(DecisionTreeRegressor(max_depth=3, random_state=SEED), scale=False)
    # 获取填补后的 X
    X_imputed = pipe_impute.named_steps["impute"].fit_transform(X)

    r2_list = []
    for s in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X_imputed, y_reg, test_size=0.2, random_state=s, shuffle=True
        )
        model = DecisionTreeRegressor(max_depth=3, random_state=SEED)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2_list.append(float(r2_score(y_test, preds)))

    return {
        "seeds": seeds,
        "split_r2s": r2_list,
        "min_r2": float(np.min(r2_list)),
        "max_r2": float(np.max(r2_list)),
        "mean_r2": float(np.mean(r2_list)),
        "std_r2": float(np.std(r2_list)),
        "cv_r2": float(cv_r2),
    }


def run_ablation_capacity(data_dir: str = None) -> Dict[str, object]:
    """消融实验 4：模型容量对照（Ridge + 二次多项式特征扩增）。"""
    path = find_data_dir(data_dir)
    X, _, y_reg, _ = load_dataset(str(path))
    cv = load_splits(str(path))

    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    records = []

    for a in alphas:
        # 1. 原始 13 维特征 Ridge
        pipe_linear = make_pipeline(Ridge(alpha=a), scale=True)
        r2_orig = evaluate_regressor_cv(Ridge(alpha=a), X, y_reg, cv, scale=True)["r2"]

        # 2. 二次多项式特征 (104维) + Ridge
        poly_pipe = Pipeline([
            ("impute", pipe_linear.named_steps["impute"]),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=a)),
        ])

        # 在 5 折上评估多项式 Ridge
        r2_folds = []
        for train_idx, test_idx in cv:
            poly_pipe.fit(X[train_idx], y_reg[train_idx])
            preds = poly_pipe.predict(X[test_idx])
            r2_folds.append(r2_score(y_reg[test_idx], preds))

        r2_poly = float(np.mean(r2_folds))
        records.append({
            "alpha": a,
            "r2_orig": r2_orig,
            "r2_poly": r2_poly,
            "delta": r2_poly - r2_orig,
        })

    return {"alphas": alphas, "records": records}


def plot_ablations_all(
    feat_res: Dict[str, object],
    scale_res: Dict[str, object],
    split_res: Dict[str, object],
    cap_res: Dict[str, object],
):
    """绘制四项消融实验的汇总对比图表。"""
    # 1. 特征消融柱状图
    plt.figure(figsize=(8, 4.5), dpi=300)
    labels = ["Linear SVM (AUC)", "RBF SVM (AUC)", "Ridge Reg (R²)", "Reg Tree (R²)"]
    full_vals = [
        feat_res["cls"]["Linear SVM (C=1)"]["full_auc"],
        feat_res["cls"]["RBF SVM (C=1)"]["full_auc"],
        feat_res["reg"]["Ridge (alpha=1)"]["full_r2"],
        feat_res["reg"]["Regression Tree (d=3)"]["full_r2"],
    ]
    sub_vals = [
        feat_res["cls"]["Linear SVM (C=1)"]["sub_auc"],
        feat_res["cls"]["RBF SVM (C=1)"]["sub_auc"],
        feat_res["reg"]["Ridge (alpha=1)"]["sub_r2"],
        feat_res["reg"]["Regression Tree (d=3)"]["sub_r2"],
    ]

    x = np.arange(len(labels))
    w = 0.35
    plt.bar(x - w/2, full_vals, width=w, label="保留全特征 (含 ca, thal)", color="#1f77b4")
    plt.bar(x + w/2, sub_vals, width=w, label="剔除确诊特征 (去 ca, thal)", color="#ff7f0e")
    plt.xticks(x, labels, fontsize=10)
    plt.ylabel("评估指标得分", fontsize=11)
    plt.title("特征消融: 剔除有创/确诊特征 (ca, thal) 对各模型的影响对照", fontsize=12, pad=12)
    plt.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.legend(fontsize=10)

    # 标注数值与差异
    for i in range(len(labels)):
        d = sub_vals[i] - full_vals[i]
        plt.text(x[i] + w/2, sub_vals[i] + 0.02, f"Δ={d:+.3f}", ha="center", fontsize=9, fontweight="bold")

    plt.ylim(0, 1.05)
    plt.tight_layout()
    p1 = FIG_DIR / "ablation_feature.png"
    plt.savefig(p1)
    plt.close()
    print(f"[图表生成] 特征消融图已保存: {p1}")

    # 2. 划分稳定性散点箱线图
    plt.figure(figsize=(7, 4.5), dpi=300)
    r2s = split_res["split_r2s"]
    plt.boxplot(r2s, positions=[1], widths=0.4, patch_artist=True,
                boxprops=dict(facecolor="#cce5ff", color="#1f77b4"),
                medianprops=dict(color="red", linewidth=2))
    plt.scatter([1] * len(r2s), r2s, color="#d62728", s=40, zorder=3, label="10次 80/20 单次划分 R²")
    plt.axhline(split_res["cv_r2"], color="#2ca02c", linestyle="--", linewidth=2,
                label=f"固定5折交叉验证 R² ({split_res['cv_r2']:.3f})")

    plt.xticks([1], ["回归树 (d=3)"], fontsize=11)
    plt.ylabel("测试集 R²", fontsize=11)
    plt.title(f"单次随机划分的不稳定性分析\n(极值极差: {split_res['min_r2']:.3f} ~ {split_res['max_r2']:.3f}, 标准差={split_res['std_r2']:.3f})",
              fontsize=12, pad=12)
    plt.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    p2 = FIG_DIR / "ablation_split_stability.png"
    plt.savefig(p2)
    plt.close()
    print(f"[图表生成] 划分稳定性图已保存: {p2}")

    # 3. 模型容量消融曲线
    plt.figure(figsize=(8, 4.5), dpi=300)
    alphas = cap_res["alphas"]
    orig_r2 = [r["r2_orig"] for r in cap_res["records"]]
    poly_r2 = [r["r2_poly"] for r in cap_res["records"]]

    plt.plot(alphas, orig_r2, "o-", color="#1f77b4", linewidth=2, label="原始线性特征 (13维)")
    plt.plot(alphas, poly_r2, "s--", color="#d62728", linewidth=2, label="二次多项式扩展特征 (104维)")
    plt.xscale("log")
    plt.xlabel("正则化系数 α (对数刻度)", fontsize=11)
    plt.ylabel("5折交叉验证 R²", fontsize=11)
    plt.title("模型容量消融：Ridge 在特征维度剧增下的过拟合与正则化效应", fontsize=12, pad=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    p3 = FIG_DIR / "ablation_capacity.png"
    plt.savefig(p3)
    plt.close()
    print(f"[图表生成] 模型容量消融图已保存: {p3}")


def run_all_ablations(data_dir: str = None) -> Dict[str, object]:
    """运行四项消融实验并输出控制台汇总。"""
    print("\n" + "=" * 75)
    print(">>> 启动四项消融与对照实验 (Ablation Experiments)")
    print("=" * 75)

    # 1. 特征消融
    print("\n--- 1. 特征消融实验 (移除 ca 和 thal) ---")
    feat_res = run_ablation_features(data_dir)
    print(f"{'模型':<25}{'全特征指标':>15}{'去有创指标':>15}{'指标变化 Δ':>15}")
    for name, r in feat_res["cls"].items():
        print(f"{name:<25}{r['full_auc']:>15.3f}{r['sub_auc']:>15.3f}{r['delta_auc']:>+15.3f} (AUC)")
    for name, r in feat_res["reg"].items():
        print(f"{name:<25}{r['full_r2']:>15.3f}{r['sub_r2']:>15.3f}{r['delta_r2']:>+15.3f} (R2)")

    # 2. 预处理消融
    print("\n--- 2. 预处理标准化消融实验 ---")
    scale_res = run_ablation_scaling(data_dir)
    print("Linear SVM C 漂移对比 (标准化 vs 不标准化):")
    print(f"{'C':<8}{'标准化 AUC':>12}{'标准化 F1':>12}{'不标准化 AUC':>15}{'不标准化 F1':>15}")
    for s, u in zip(scale_res["scaled_linear"], scale_res["unscaled_linear"]):
        print(f"{s['C']:<8}{s['auc']:>12.3f}{s['f1']:>12.3f}{u['auc']:>15.3f}{u['f1']:>15.3f}")

    print(f"RBF SVM (C=1): 标准化 AUC={scale_res['rbf_scale']['auc']:.3f} vs 不标准化 AUC={scale_res['rbf_noscale']['auc']:.3f} (崩溃退化!)")
    print(f"回归树 (d=3): 标准化 R2={scale_res['tree_scale']['r2']:.3f} vs 不标准化 R2={scale_res['tree_noscale']['r2']:.3f} (严格不变!)")
    print(f"岭回归 (alpha=1): 标准化 R2={scale_res['ridge_scale']['r2']:.3f} vs 不标准化 R2={scale_res['ridge_noscale']['r2']:.3f}")

    # 3. 划分稳定性
    print("\n--- 3. 数据划分稳定性对比 (10次 80/20 划分 vs 5折交叉验证) ---")
    split_res = run_ablation_split_stability(data_dir)
    print(f"10次随机 80/20 划分 R2 极值: 最小值={split_res['min_r2']:.3f}, 最大值={split_res['max_r2']:.3f}")
    print(f"10次随机 80/20 划分 R2 统计: 均值={split_res['mean_r2']:.3f}, 标准差={split_res['std_r2']:.3f}")
    print(f"固定 5 折交叉验证 R2: {split_res['cv_r2']:.3f}")

    # 4. 模型容量消融
    print("\n--- 4. 模型容量消融 (Ridge + PolynomialFeatures(2)) ---")
    cap_res = run_ablation_capacity(data_dir)
    print(f"{'alpha':<10}{'原始特征 R2 (13维)':>20}{'多项式特征 R2 (104维)':>22}{'差异 Δ':>12}")
    for r in cap_res["records"]:
        print(f"{r['alpha']:<10}{r['r2_orig']:>20.3f}{r['r2_poly']:>22.3f}{r['delta']:>+12.3f}")

    # 绘制图表
    plot_ablations_all(feat_res, scale_res, split_res, cap_res)

    return {
        "feat_res": feat_res,
        "scale_res": scale_res,
        "split_res": split_res,
        "cap_res": cap_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Experiments")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to assignment4-data directory")
    args = parser.parse_args()
    run_all_ablations(args.data_dir)
