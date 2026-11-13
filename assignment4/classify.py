"""BME1322 Assignment 4: Task A 分类实验。

包含：
1. Linear SVM / RBF SVM 基线对比（C=1）；
2. Linear SVM 的 C 扫描（含训练 AUC 与五折 AUC、收敛诊断）；
3. RBF SVM 的 C×γ 二维网格扫描与热力图；
4. γ 增大导致训练-验证 AUC 分离的实证曲线；
5. 最优模型混淆矩阵、逐类 precision/recall/F1、敏感性/特异性；
6. 硬标签 AUC 与连续分数 AUC 的口径对照；
7. 同一五折上"选参再报告"的乐观偏差，用嵌套五折给出诚实估计。

口径约定：所有 `*_fold_mean` 为五折折均值，`*_oof` 为全表折外汇总，
两者不可混写（见 utils.py 顶部说明）。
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

from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from assignment4.support.utils import (
    RANDOM_SEED,
    evaluate_classifier_detailed,
    find_data_dir,
    load_dataset,
    load_splits,
    make_pipeline,
    naive_classification_reference,
)
from assignment4.support import viz
from assignment4.support.utils import ensure_utf8_stdout

ensure_utf8_stdout()

viz.apply_style()

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LINEAR_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
RBF_C_VALUES = [0.1, 1.0, 10.0, 100.0]
RBF_GAMMA_VALUES = ["scale", 0.01, 0.1, 1.0, 10.0]


# --------------------------------------------------------------------------
# 扫描
# --------------------------------------------------------------------------
def run_svm_baseline(
    X: np.ndarray, y: np.ndarray, cv: List[Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, Dict[str, object]]:
    """基线对比：Linear SVM (C=1) 与 RBF SVM (C=1, gamma='scale')。"""
    models = {
        "SVM (linear, C=1)": SVC(kernel="linear", C=1.0),
        "SVM (RBF, C=1, gamma='scale')": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }
    return {name: evaluate_classifier_detailed(model, X, y, cv, scale=True) for name, model in models.items()}


def run_linear_c_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    c_values: List[float] = LINEAR_C_VALUES,
    scale: bool = True,
) -> List[Dict[str, object]]:
    """Linear SVM 的 C 扫描：折均值指标 + 训练 AUC + 收敛诊断。"""
    records = []
    for c in c_values:
        det = evaluate_classifier_detailed(SVC(kernel="linear", C=c), X, y, cv, scale=scale)
        fm = det["fold_mean"]
        records.append({
            "C": float(c),
            "accuracy_fold_mean": fm["accuracy"],
            "precision_pos_fold_mean": fm["precision_pos"],
            "recall_pos_fold_mean": fm["recall_pos"],
            "f1_pos_fold_mean": fm["f1_pos"],
            "precision_neg_fold_mean": fm["precision_neg"],
            "f1_neg_fold_mean": fm["f1_neg"],
            "auc_fold_mean": fm["auc"],
            "train_auc_fold_mean": fm["train_auc"],
            "auc_gap": fm["train_auc"] - fm["auc"],
            "sensitivity_fold_mean": fm["sensitivity"],
            "specificity_fold_mean": fm["specificity"],
            "oof": det["oof"],
            "all_converged": det["all_converged"],
            "failed_folds": det["failed_folds"],
            "n_iter": [f["n_iter"] for f in det["per_fold"]],
        })
    return records


def run_rbf_grid_scan(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    c_values: List[float] = RBF_C_VALUES,
    gamma_values: List[object] = RBF_GAMMA_VALUES,
    scale: bool = True,
) -> Dict[str, object]:
    """RBF SVM 的 C 与 γ 二维网格扫描（指标均为五折折均值）。"""
    grid_auc = np.zeros((len(c_values), len(gamma_values)))
    grid_train_auc = np.zeros((len(c_values), len(gamma_values)))
    grid_acc = np.zeros((len(c_values), len(gamma_values)))
    grid_f1 = np.zeros((len(c_values), len(gamma_values)))
    details: List[Dict[str, object]] = []

    for i, c in enumerate(c_values):
        for j, g in enumerate(gamma_values):
            det = evaluate_classifier_detailed(SVC(kernel="rbf", C=c, gamma=g), X, y, cv, scale=scale)
            fm = det["fold_mean"]
            grid_auc[i, j] = fm["auc"]
            grid_train_auc[i, j] = fm["train_auc"]
            grid_acc[i, j] = fm["accuracy"]
            grid_f1[i, j] = fm["f1_pos"]
            details.append({
                "C": float(c),
                "gamma": str(g),
                "auc_fold_mean": fm["auc"],
                "train_auc_fold_mean": fm["train_auc"],
                "auc_gap": fm["train_auc"] - fm["auc"],
                "accuracy_fold_mean": fm["accuracy"],
                "f1_fold_mean": fm["f1_pos"],
                "precision_pos_fold_mean": fm["precision_pos"],
                "recall_pos_fold_mean": fm["recall_pos"],
                "sensitivity_fold_mean": fm["sensitivity"],
                "specificity_fold_mean": fm["specificity"],
                "roof_oof_auc": det["oof"]["auc_pooled_scores"],
                "all_converged": det["all_converged"],
            })

    best = max(details, key=lambda d: (d["auc_fold_mean"], d["f1_fold_mean"]))
    return {
        "c_values": [float(c) for c in c_values],
        "gamma_values": [str(g) for g in gamma_values],
        "grid_auc": grid_auc,
        "grid_train_auc": grid_train_auc,
        "grid_accuracy": grid_acc,
        "grid_f1": grid_f1,
        "details": details,
        "best": best,
    }


def run_nested_selection(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    grid: List[Tuple[str, Dict[str, object]]],
    inner_folds: int = 5,
) -> Dict[str, object]:
    """嵌套交叉验证：评估"在同一五折上选参"这一**流程**的无偏性能。

    外层仍是课程固定五折；对每个外层训练折，用内层 StratifiedKFold 选参，
    再在外层测试折上评估。用于量化 4.2/4.3 中"选参后报告的折均值"的乐观偏差。
    """
    outer_scores: List[Dict[str, float]] = []
    picked: List[str] = []
    for train_idx, test_idx in cv:
        X_tr, y_tr = X[train_idx], y[train_idx]
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=RANDOM_SEED)
        best_name, best_auc = None, -np.inf
        for name, params in grid:
            aucs = []
            for inner_tr, inner_va in inner.split(X_tr, y_tr):
                pipe = make_pipeline(SVC(**params), scale=True)
                pipe.fit(X_tr[inner_tr], y_tr[inner_tr])
                score = pipe.decision_function(X_tr[inner_va])
                from sklearn.metrics import roc_auc_score

                aucs.append(roc_auc_score(y_tr[inner_va], score))
            mean_auc = float(np.mean(aucs))
            if mean_auc > best_auc:
                best_auc, best_name = mean_auc, name
        picked.append(best_name)
        params = dict(grid)[best_name]
        pipe = make_pipeline(SVC(**params), scale=True)
        pipe.fit(X_tr, y_tr)
        from sklearn.metrics import accuracy_score, roc_auc_score

        score = pipe.decision_function(X[test_idx])
        pred = pipe.predict(X[test_idx])
        outer_scores.append({
            "auc": float(roc_auc_score(y[test_idx], score)),
            "accuracy": float(accuracy_score(y[test_idx], pred)),
        })
    return {
        "inner_folds": inner_folds,
        "picked_per_outer_fold": picked,
        "auc_fold_mean": float(np.mean([s["auc"] for s in outer_scores])),
        "auc_fold_std": float(np.std([s["auc"] for s in outer_scores], ddof=0)),
        "accuracy_fold_mean": float(np.mean([s["accuracy"] for s in outer_scores])),
        "outer_scores": outer_scores,
    }


def extract_linear_svm_weights(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    C: float = 0.01,
    n_resamples: int = 5,
) -> Dict[str, object]:
    """从训练好的 Linear SVM 中真正提取特征权重（coef_）。

    单次全数据拟合的权重只作描述；为显示稳定性，另在 `n_resamples` 个
    随机 80/20 子样本上重拟合，报告每个特征权重的均值与标准差。
    这些权重属于标准化空间，符号与相对大小可比，但不是因果效应。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median").fit(X)
    scaler = StandardScaler().fit(imputer.transform(X))
    X_prep = scaler.transform(imputer.transform(X))

    full = SVC(kernel="linear", C=C).fit(X_prep, y)
    coef_full = np.asarray(full.coef_).ravel().astype(float)

    boots = []
    for seed in range(n_resamples):
        idx = np.arange(len(y))
        tr, _ = train_test_split(idx, test_size=0.2, random_state=RANDOM_SEED + seed,
                                 stratify=y)
        m = SVC(kernel="linear", C=C).fit(X_prep[tr], y[tr])
        boots.append(np.asarray(m.coef_).ravel())
    boots = np.vstack(boots)

    order = np.argsort(-np.abs(coef_full))
    ranking = [
        {
            "rank": int(r + 1),
            "feature": feature_names[int(i)],
            "coef_full_data": float(coef_full[int(i)]),
            "coef_bootstrap_mean": float(boots[:, int(i)].mean()),
            "coef_bootstrap_std": float(boots[:, int(i)].std(ddof=0)),
        }
        for r, i in enumerate(order)
    ]
    return {
        "C": float(C),
        "n_resamples": int(n_resamples),
        "intercept": float(np.asarray(full.intercept_).ravel()[0]),
        "n_support_vectors": int(full.support_vectors_.shape[0]),
        "ranking": ranking,
        "note": "权重位于标准化特征空间；全数据拟合仅作描述，bootstrap 用于看稳定性",
    }


# --------------------------------------------------------------------------
# 绘图（统一走 viz.py 的样式与色彩语义）
# --------------------------------------------------------------------------
def plot_rbf_heatmap(rbf_results: Dict[str, object], save_path: Path,
                     baseline_cfg: Tuple[float, str] = (1.0, "scale")):
    """RBF 核 C-γ 五折折均值 AUC 热力图。

    γ='scale' 是 sklearn 按特征方差自动计算的设置，**不是**一个具体数值，
    因此放在单独的"自动"列并加分隔线与文字说明，不混进数值轴。
    """
    c_values = rbf_results["c_values"]
    gammas = rbf_results["gamma_values"]
    data = np.asarray(rbf_results["grid_auc"], dtype=float)

    numeric_idx = [j for j, g in enumerate(gammas) if g != "scale"]
    scale_idx = [j for j, g in enumerate(gammas) if g == "scale"]
    col_order = scale_idx + numeric_idx
    data_ordered = data[:, col_order]
    labels = [("γ=scale\n(自动)" if gammas[j] == "scale" else f"γ={gammas[j]}")
              for j in col_order]

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE + 0.6, 4.4))
    cmap = plt.get_cmap(viz.CMAP_SEQUENTIAL)
    vmin = float(np.min(data))
    vmax = float(np.max(data))
    im = ax.imshow(data_ordered, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(viz.axis_label("五折折均值 AUC", "auc"), fontsize=viz.LABEL_FONT_SIZE)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(c_values)))
    ax.set_xticklabels(labels, fontsize=viz.TICK_FONT_SIZE)
    ax.set_yticklabels([f"C={c:g}" for c in c_values], fontsize=viz.TICK_FONT_SIZE)
    ax.set_xlabel("RBF 核宽度参数 γ")
    ax.set_ylabel("惩罚系数 C")
    ax.grid(False)

    # 在"自动"列与数值列之间画分隔线
    if scale_idx:
        ax.axvline(0.5, color="white", linewidth=2.0)

    best = rbf_results["best"]
    best_col = col_order.index(gammas.index(best["gamma"]))
    best_row = c_values.index(best["C"])
    # 最优单元格底色通常明亮，橙色文字对比度不足；改用深色粗框 + 黑字白底衬
    ax.add_patch(plt.Rectangle((best_col - 0.5, best_row - 0.5), 1, 1,
                               fill=False, edgecolor="#111111", linewidth=2.6))
    ax.text(best_col, best_row - 0.40, "最优", ha="center", va="bottom",
            fontsize=8.5, color="#111111", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#111111",
                      linewidth=0.7, alpha=0.95))

    try:
        b_col = col_order.index(gammas.index(baseline_cfg[1]))
        b_row = c_values.index(baseline_cfg[0])
        ax.add_patch(plt.Rectangle((b_col - 0.5, b_row - 0.5), 1, 1,
                                   fill=False, edgecolor="black", linewidth=1.8,
                                   linestyle="--"))
        ax.text(b_col, b_row + 0.30, "官方基线", ha="center", va="top",
                fontsize=8.5, color="black", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    except ValueError:
        pass

    for i in range(data_ordered.shape[0]):
        for j in range(data_ordered.shape[1]):
            val = data_ordered[i, j]
            color = "white" if val < (vmin + vmax) / 2 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color=color, fontsize=8.2)

    span = vmax - vmin
    ax.set_title(
        "RBF SVM：C 与 γ 网格（五折折均值 AUC）\n"
        f"全网格 AUC 极差 {span:.3f}；γ=scale 为自动计算值，单列并以白线分隔",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)


def plot_gamma_overfit(rbf_results: Dict[str, object], save_path: Path, fixed_c: float = 10.0):
    """固定 C，展示 γ 增大时训练 AUC 与五折验证 AUC 的分离。

    横轴用**真实 γ 数值的对数刻度**。γ='scale' 不是数值（该数据集上约 1/13≈0.077），
    自动计算值不参与数值轴，改为最右侧一个独立的"自动"刻度并用竖直虚线隔开。
    纵轴不截断（0–1.05），避免放大微小差异。
    """
    c_idx = rbf_results["c_values"].index(fixed_c)
    gammas = rbf_results["gamma_values"]
    train_aucs = np.asarray(rbf_results["grid_train_auc"], dtype=float)[c_idx]
    val_aucs = np.asarray(rbf_results["grid_auc"], dtype=float)[c_idx]

    numeric = [(j, float(g)) for j, g in enumerate(gammas) if g != "scale"]
    numeric.sort(key=lambda t: t[1])
    scale_idx = [j for j, g in enumerate(gammas) if g == "scale"]

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 4.2))

    gx = np.array([g for _, g in numeric], dtype=float)
    jn = [j for j, _ in numeric]
    tr_n = train_aucs[jn]
    va_n = val_aucs[jn]

    ax.plot(gx, tr_n, color=viz.COLOR_TRAIN, linestyle="--", marker="^",
            label="训练集 AUC")
    ax.plot(gx, va_n, color=viz.COLOR_VALID, linestyle="-", marker="o",
            label="五折折均值 AUC")
    ax.fill_between(gx, va_n, tr_n, color=viz.COLOR_TRAIN, alpha=0.10,
                    linewidth=0, label="训练−验证差距")

    ax.set_xscale("log")
    ax.set_xlim(gx.min() * 0.55, gx.max() * 2.6)
    ax.set_ylim(0.60, 1.06)
    base_ticks = list(gx)
    ax.set_xticks(base_ticks)
    ax.set_xticklabels([f"{g:g}" for g in gx], fontsize=viz.TICK_FONT_SIZE)
    ax.set_xlabel("RBF 核宽度参数 γ（对数刻度）")
    ax.set_ylabel(viz.axis_label("ROC-AUC", "auc"))

    # γ='scale' 单独放在最右侧，用竖直虚线隔开，不参与数值轴
    if scale_idx:
        sx = gx.max() * 1.9
        j_s = scale_idx[0]
        ax.axvline(sx / 1.38, color=viz.COLOR_REFERENCE, linestyle=":", linewidth=1.1)
        ax.scatter([sx], [train_aucs[j_s]], marker="^", s=34, color=viz.COLOR_TRAIN)
        ax.scatter([sx], [val_aucs[j_s]], marker="o", s=34, color=viz.COLOR_VALID)
        ax.annotate("γ=scale\n(自动值)", xy=(sx, val_aucs[j_s]),
                    xytext=(0, -30), textcoords="offset points",
                    ha="center", fontsize=7.8, color=viz.COLOR_REFERENCE)

    ax.legend(loc="lower left", fontsize=8)

    gap = float(train_aucs[-1] - val_aucs[-1])
    viz.annotate_best(
        ax, gx[-1], va_n[-1],
        f"γ=10：训练 {train_aucs[-1]:.3f}\n验证 {val_aucs[-1]:.3f}\n差距 {gap:.3f}",
        offset=(-52, 30), color=viz.COLOR_TRAIN)

    ax.set_title(
        f"RBF SVM（C={fixed_c:g}）：γ 增大时训练与验证 AUC 的变化\n"
        f"纵轴范围 {0.60:.2f}–{1.06:.2f}，未从 0 起",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)


def plot_confusion_matrices(
    cm_linear: List[List[int]],
    cm_rbf: List[List[int]],
    label_linear: str,
    label_rbf: str,
    save_path: Path,
    metrics_linear: Dict[str, float] = None,
    metrics_rbf: Dict[str, float] = None,
):
    """最优 Linear SVM 与最优 RBF SVM 的 OOF 混淆矩阵对比。

    两个子图共用同一色标范围，保证视觉可比；四格标注 TN/FP/FN/TP 的真实数量，
    并在标题中给出该模型的准确率/敏感性/特异性，标题参数由调用方传入真实配置。
    """
    cms = [np.asarray(cm_linear, dtype=int), np.asarray(cm_rbf, dtype=int)]
    vmax = int(max(cm.max() for cm in cms))

    fig, axes = plt.subplots(1, 2, figsize=(viz.FIG_WIDTH_DOUBLE, 4.0))
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    axis_labels = ["实际阴性 (num=0)", "实际阳性 (num>0)"]
    tick_labels = ["预测阴", "预测阳"]

    for idx, (ax, cm, title, metrics) in enumerate(zip(
        axes, cms,
        [f"最优 Linear SVM\n{label_linear}", f"最优 RBF SVM\n{label_rbf}"],
        [metrics_linear or {}, metrics_rbf or {}],
    )):
        im = ax.imshow(cm, cmap=plt.get_cmap("Blues"), vmin=0, vmax=vmax)
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(tick_labels, fontsize=viz.TICK_FONT_SIZE)
        ax.set_yticklabels(axis_labels, fontsize=viz.TICK_FONT_SIZE)
        ax.set_xlabel("预测标签")
        ax.set_title(title, fontsize=viz.TITLE_FONT_SIZE)

        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = val / cm.sum() * 100
                color = "white" if val > vmax * 0.55 else "black"
                ax.text(j, i, f"{cell_names[i][j]}\n{val}\n({pct:.1f}%)",
                        ha="center", va="center", color=color, fontsize=9)

        if metrics:
            ax.set_xlabel(
                f"预测标签  |  Acc={metrics.get('accuracy', float('nan')):.3f}, "
                f"Sens={metrics.get('sensitivity', float('nan')):.3f}, "
                f"Spec={metrics.get('specificity', float('nan')):.3f}",
                fontsize=8.5)

    cbar = fig.colorbar(im, ax=axes, pad=0.02)
    cbar.set_label("样本数（两图共用同一色标）", fontsize=viz.LABEL_FONT_SIZE)
    fig.suptitle("全样本折外（OOF）预测混淆矩阵：五折测试集拼接后一次计算",
                 fontsize=viz.TITLE_FONT_SIZE + 1)
    viz.panel_label(axes[0], "(a)")
    viz.panel_label(axes[1], "(b)")
    viz.save(fig, save_path)
def run_all_classification(data_dir: str = None) -> Dict[str, object]:
    """执行分类线全部实验，返回结果字典并生成图表。"""
    data_path = find_data_dir(data_dir)
    X, y_cls, _, _ = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    print("\n" + "=" * 78)
    print(">>> Task A: 分类实验（Linear SVM vs RBF SVM）")
    print(f"    数据: {data_path}  n={len(y_cls)}  特征={X.shape[1]}  正例比例={y_cls.mean():.4f}")
    print("=" * 78)

    # 1. 基线对比
    base_res = run_svm_baseline(X, y_cls, cv)
    print("\n--- 1. 基线对比 (C=1) ---")
    for name, det in base_res.items():
        fm, oof = det["fold_mean"], det["oof"]
        print(f"{name:<32} Acc(折均)={fm['accuracy']:.4f} F1={fm['f1_pos']:.4f} "
              f"AUC(折均)={fm['auc']:.4f} 训练AUC={fm['train_auc']:.4f} "
              f"硬标签AUC={oof['auc_hard_labels']:.4f} 连续分数AUC(OOF)={oof['auc_pooled_scores']:.4f}")

    # 2. Linear SVM C 扫描
    print("\n--- 2. Linear SVM C 扫描 ---")
    linear_scan = run_linear_c_scan(X, y_cls, cv)
    print(f"{'C':<8}{'Acc':>8}{'Prec+':>8}{'Rec+':>8}{'F1+':>8}{'F1-':>8}"
          f"{'AUC':>8}{'TrainAUC':>10}{'间距':>8}{'未收敛折':>10}")
    for r in linear_scan:
        print(f"{r['C']:<8}{r['accuracy_fold_mean']:>8.4f}{r['precision_pos_fold_mean']:>8.4f}"
              f"{r['recall_pos_fold_mean']:>8.4f}{r['f1_pos_fold_mean']:>8.4f}"
              f"{r['f1_neg_fold_mean']:>8.4f}{r['auc_fold_mean']:>8.4f}"
              f"{r['train_auc_fold_mean']:>10.4f}{r['auc_gap']:>8.4f}"
              f"{len(r['failed_folds']):>10}")
    best_linear = max(linear_scan, key=lambda r: (r["auc_fold_mean"], r["f1_pos_fold_mean"]))
    print(f"[+] 最优 Linear SVM（按折均值 AUC 选）: C={best_linear['C']}, "
          f"AUC={best_linear['auc_fold_mean']:.4f}, F1={best_linear['f1_pos_fold_mean']:.4f}")

    # 3. RBF 网格
    print("\n--- 3. RBF SVM C×γ 网格扫描 ---")
    rbf_grid = run_rbf_grid_scan(X, y_cls, cv)
    best_rbf = rbf_grid["best"]
    print(f"[+] 最优 RBF SVM（按折均值 AUC 选）: C={best_rbf['C']}, γ={best_rbf['gamma']}, "
          f"AUC={best_rbf['auc_fold_mean']:.4f}, F1={best_rbf['f1_fold_mean']:.4f}")

    # 4. 选参乐观偏差（嵌套五折）
    print("\n--- 4. 选参流程的嵌套五折估计（同一五折选参的偏差量化）---")
    lin_grid = [(f"C={c}", {"kernel": "linear", "C": c}) for c in LINEAR_C_VALUES]
    nested_linear = run_nested_selection(X, y_cls, cv, lin_grid)
    rbf_grid_list = []
    for c in RBF_C_VALUES:
        for g in RBF_GAMMA_VALUES:
            rbf_grid_list.append((f"C={c},gamma={g}", {"kernel": "rbf", "C": c, "gamma": g}))
    nested_rbf = run_nested_selection(X, y_cls, cv, rbf_grid_list)
    print(f"  Linear：同一五折选参 AUC={best_linear['auc_fold_mean']:.4f} → "
          f"嵌套五折 AUC={nested_linear['auc_fold_mean']:.4f} "
          f"(乐观偏差 {best_linear['auc_fold_mean'] - nested_linear['auc_fold_mean']:+.4f})")
    print(f"          内层逐折选中: {nested_linear['picked_per_outer_fold']}")
    print(f"  RBF   ：同一五折选参 AUC={best_rbf['auc_fold_mean']:.4f} → "
          f"嵌套五折 AUC={nested_rbf['auc_fold_mean']:.4f} "
          f"(乐观偏差 {best_rbf['auc_fold_mean'] - nested_rbf['auc_fold_mean']:+.4f})")
    print(f"          内层逐折选中: {nested_rbf['picked_per_outer_fold']}")

    # 5. 图表
    plot_rbf_heatmap(rbf_grid, FIG_DIR / "cls_rbf_heatmap.png")
    plot_gamma_overfit(rbf_grid, FIG_DIR / "cls_svm_gamma_overfit.png", fixed_c=10.0)

    # 6. 最优模型详细指标与混淆矩阵
    best_lin_det = evaluate_classifier_detailed(
        SVC(kernel="linear", C=best_linear["C"]), X, y_cls, cv, scale=True)
    g_val = best_rbf["gamma"]
    best_rbf_det = evaluate_classifier_detailed(
        SVC(kernel="rbf", C=best_rbf["C"], gamma=g_val if g_val == "scale" else float(g_val)),
        X, y_cls, cv, scale=True)

    lin_label = f"C={best_linear['C']:g}"
    rbf_label = f"C={best_rbf['C']:g}, γ={best_rbf['gamma']}"
    plot_confusion_matrices(
        best_lin_det["oof"]["confusion_matrix"], best_rbf_det["oof"]["confusion_matrix"],
        lin_label, rbf_label, FIG_DIR / "cls_confusion_matrices.png",
        metrics_linear=best_lin_det["oof"], metrics_rbf=best_rbf_det["oof"])

    print("\n--- 5. 最优模型逐类指标（OOF 汇总 / 五折折均值）---")
    for name, det, cfg in [("Linear SVM", best_lin_det, lin_label), ("RBF SVM", best_rbf_det, rbf_label)]:
        fm, oof = det["fold_mean"], det["oof"]
        print(f"  {name} ({cfg})")
        print(f"    折均值: Acc={fm['accuracy']:.4f} Prec+={fm['precision_pos']:.4f} Rec+={fm['recall_pos']:.4f} "
              f"F1+={fm['f1_pos']:.4f} Prec-={fm['precision_neg']:.4f} Rec-={fm['recall_neg']:.4f} "
              f"F1-={fm['f1_neg']:.4f} AUC={fm['auc']:.4f}")
        print(f"    OOF   : Acc={oof['accuracy']:.4f} Prec+={oof['precision_pos']:.4f} Rec+={oof['recall_pos']:.4f} "
              f"F1+={oof['f1_pos']:.4f} Prec-={oof['precision_neg']:.4f} Rec-={oof['recall_neg']:.4f} "
              f"F1-={oof['f1_neg']:.4f} 支持数(负/正)={oof['support_neg']}/{oof['support_pos']}")
        print(f"    CM={oof['confusion_matrix']}  Sens={oof['sensitivity']:.4f} Spec={oof['specificity']:.4f}")
        print(f"    AUC 口径: 连续分(OOF)={oof['auc_pooled_scores']:.4f} vs 硬标签(OOF)={oof['auc_hard_labels']:.4f}")

    # 7. Linear SVM 特征权重（真正的 coef_ 提取）
    _, _, _, feature_names = load_dataset(str(data_path))
    svm_weights = extract_linear_svm_weights(
        X, y_cls, feature_names, C=float(best_linear["C"]))
    print(f"\n--- 6. Linear SVM (C={best_linear['C']:g}) 标准化特征权重（全数据拟合）---")
    print(f"{'rank':<6}{'特征':<10}{'coef':>10}{'bootstrap均值':>16}{'bootstrap std':>15}")
    for r in svm_weights["ranking"]:
        print(f"{r['rank']:<6}{r['feature']:<10}{r['coef_full_data']:>10.4f}"
              f"{r['coef_bootstrap_mean']:>16.4f}{r['coef_bootstrap_std']:>15.4f}")

    # 8. 朴素参考线（多数类）
    majority_ref = naive_classification_reference(y_cls, cv)
    print("\n--- 7. 朴素参考线（每折训练集多数类）---")
    print(f"  折均值 Accuracy={majority_ref['fold_mean']['accuracy']:.6f}  "
          f"OOF Accuracy={majority_ref['oof']['accuracy']:.6f}  "
          f"多数类占比={majority_ref['majority_share']:.6f}")
    print("  Precision/Recall/F1 均为 0：正类从不被预测，AUC 无定义（不可与模型 AUC 并列）。")

    # 9. 汇总
    summary = {
        "data_dir": str(data_path),
        "n_samples": int(len(y_cls)),
        "n_features": int(X.shape[1]),
        "positive_rate": float(y_cls.mean()),
        "naive_majority": majority_ref,
        "baseline_linear": base_res["SVM (linear, C=1)"],
        "baseline_rbf": base_res["SVM (RBF, C=1, gamma='scale')"],
        "linear_scan": linear_scan,
        "best_linear": {
            "C": best_linear["C"],
            "label": lin_label,
            "fold_mean": best_lin_det["fold_mean"],
            "fold_std": best_lin_det["fold_std"],
            "oof": best_lin_det["oof"],
            "per_fold": best_lin_det["per_fold"],
        },
        "rbf_grid": {
            "c_values": rbf_grid["c_values"],
            "gamma_values": rbf_grid["gamma_values"],
            "grid_auc": rbf_grid["grid_auc"],
            "grid_train_auc": rbf_grid["grid_train_auc"],
            "grid_accuracy": rbf_grid["grid_accuracy"],
            "grid_f1": rbf_grid["grid_f1"],
            "details": rbf_grid["details"],
        },
        "best_rbf": {
            "C": best_rbf["C"],
            "gamma": best_rbf["gamma"],
            "label": rbf_label,
            "fold_mean": best_rbf_det["fold_mean"],
            "fold_std": best_rbf_det["fold_std"],
            "oof": best_rbf_det["oof"],
            "per_fold": best_rbf_det["per_fold"],
        },
        "nested_selection": {"linear": nested_linear, "rbf": nested_rbf},
        "linear_svm_weights": svm_weights,
        "run_metadata": {"random_seed": RANDOM_SEED, "cv": "splits.json 固定五折"},
    }
    return summary


def summarize_for_console(summary: Dict[str, object]) -> None:
    """打印可直接抄进报告的分类总表。"""
    print("\n" + "=" * 78)
    print("分类总表（五折折均值；括号内为 OOF 汇总）")
    print("=" * 78)
    header = f"{'模型':<34}{'Acc':>8}{'Prec+':>8}{'Rec+':>8}{'F1+':>8}{'AUC':>8}"
    print(header)
    rows = [
        ("Linear SVM 基线 C=1", summary["baseline_linear"]),
        ("Linear SVM 最优 " + summary["best_linear"]["label"], {"fold_mean": summary["best_linear"]["fold_mean"], "oof": summary["best_linear"]["oof"]}),
        ("RBF SVM 基线 C=1,γ=scale", summary["baseline_rbf"]),
        ("RBF SVM 最优 " + summary["best_rbf"]["label"], {"fold_mean": summary["best_rbf"]["fold_mean"], "oof": summary["best_rbf"]["oof"]}),
    ]
    for name, det in rows:
        fm = det["fold_mean"]
        print(f"{name:<34}{fm['accuracy']:>8.4f}{fm['precision_pos']:>8.4f}"
              f"{fm['recall_pos']:>8.4f}{fm['f1_pos']:>8.4f}{fm['auc']:>8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task A: 分类实验")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    args = parser.parse_args()
    result = run_all_classification(args.data_dir)
    summarize_for_console(result)
