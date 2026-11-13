"""BME1322 Assignment 4: 一键复现入口与共享核心。

本文件是作业的唯一入口，同时承载四个必交脚本共用的基础设施，因此
``assignment4/`` 严格只含讲义第七节要求的 8 项，不再有额外的子包。

运行方式（在仓库根目录或 ``assignment4/`` 下均可）：

    python assignment4/main.py --data-dir <assignment4-data 路径>
    python assignment4/main.py --verify --data-dir <path>     # 先做官方基线核对
    python assignment4/main.py --verify-only --data-dir <path>
    python assignment4/main.py --results-dir results

``--data-dir`` 会完整传递到 classify / regress / ablations；不传时由
``find_data_dir`` 自动解析（支持环境变量 ``A4_DATA_DIR`` 与从当前目录向上搜索），
不依赖任何本机绝对路径。

图表口径：``figures/`` 下 13 张结果图全部由本文件重新生成；
``figures/reg_tree_structure.svg`` 是按真实树结构手工排版的静态示意图，
不参与自动生成，报告 5.3 节已注明。

库版本见同目录 ``requirements.txt``（Python 3.13.5、numpy 2.3.1、
pandas 2.3.3、scipy 1.16.3、scikit-learn 1.8.0、matplotlib 3.10.8）。
"""

# --------------------------------------------------------------------------
# 标准库
# --------------------------------------------------------------------------
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# 第三方依赖
# --------------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# --------------------------------------------------------------------------
# 路径常量（全局唯一定义；图表统一写到 assignment4/figures）
# --------------------------------------------------------------------------
ASSIGNMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSIGNMENT_DIR.parent
FIG_DIR = ASSIGNMENT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 让 `import assignment4.xxx` 在任意工作目录下都可解析
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==========================================================================
# 公共工具：数据定位、固定五折、无泄漏管线、评估协议
# ==========================================================================

RANDOM_SEED = 42
MAE_SCORER = make_scorer(mean_absolute_error, greater_is_better=False)
DATA_DIR_ENV = "A4_DATA_DIR"


# --------------------------------------------------------------------------
# 数据定位
# --------------------------------------------------------------------------
def _is_data_dir(path: Path) -> bool:
    return (path / "heart_cleveland.csv").is_file() and (path / "splits.json").is_file()


def find_data_dir(data_dir: Optional[str] = None) -> Path:
    """定位 assignment4-data 目录，不依赖任何本机绝对路径。

    搜索顺序：显式 ``--data-dir`` → 环境变量 ``A4_DATA_DIR`` → 当前工作目录及其
    各级父目录下的 ``assignment4-data`` / ``hw4/assignment4-data`` →
    仓库内相对位置。因此从仓库根目录、``assignment4/`` 或任意其他目录运行都能解析。
    """
    here = ASSIGNMENT_DIR                           # assignment4/
    assignment_dir = ASSIGNMENT_DIR                 # assignment4/
    repo_root = REPO_ROOT                           # 仓库根
    candidates: List[Path] = []

    # 显式指定的目录必须是有效数据目录，否则立即报错，避免"静默回退到别处的数据"
    if data_dir:
        explicit = Path(data_dir).expanduser()
        if _is_data_dir(explicit):
            return explicit.resolve()
        raise FileNotFoundError(
            f"--data-dir 指定的目录不是有效数据目录: {explicit}\n"
            "该目录需同时包含 heart_cleveland.csv 与 splits.json。"
        )

    env = os.environ.get(DATA_DIR_ENV)
    if env:
        candidates.append(Path(env).expanduser())

    cwd = Path.cwd()
    search_roots = [cwd, *cwd.parents, here, assignment_dir, repo_root]
    for root in search_roots:
        candidates.append(root / "assignment4-data")
        candidates.append(root / "hw4" / "assignment4-data")
    candidates.extend([
        repo_root.parent / "hw4" / "assignment4-data",
        repo_root.parent / "assignment4-data",
        here / "data",
    ])

    for cand in candidates:
        try:
            if cand.is_dir() and _is_data_dir(cand):
                return cand.resolve()
        except OSError:
            continue

    tried = "\n  ".join(str(c) for c in candidates[:12])
    raise FileNotFoundError(
        "未能定位 assignment4-data（需同时包含 heart_cleveland.csv 与 splits.json）。\n"
        "请通过 --data-dir 指定，或设置环境变量 A4_DATA_DIR。已尝试：\n  " + tried
    )


def load_dataset(
    data_dir: Optional[str] = None,
    drop_features: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读取 Cleveland 数据集。

    返回 ``(X, y_cls, y_reg, feature_names)``。``X`` 保留 NaN，
    交由 Pipeline 内的 ``SimpleImputer`` 在训练折内拟合。
    """
    path = find_data_dir(data_dir)
    df = pd.read_csv(path / "heart_cleveland.csv")

    feature_cols = [c for c in df.columns if c != "num"]
    if drop_features:
        feature_cols = [c for c in feature_cols if c not in set(drop_features)]

    X = df[feature_cols].to_numpy(dtype=float)
    num = df["num"].to_numpy(dtype=float)
    return X, (num > 0).astype(int), num, feature_cols


def load_splits(
    data_dir: Optional[str] = None, key: str = "cleveland"
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """读取课程固定五折，返回 ``[(train_idx, test_idx), ...]``。"""
    path = find_data_dir(data_dir)
    with open(path / "splits.json", "r", encoding="utf-8") as f:
        folds = json.load(f)[key]["folds"]
    n = sum(len(f) for f in folds)
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, np.asarray(t)), np.asarray(t)) for t in folds]


# --------------------------------------------------------------------------
# 管线与拟合诊断
# --------------------------------------------------------------------------
def make_pipeline(model: BaseEstimator, scale: bool = True, impute: bool = True) -> Pipeline:
    """中位数填补 →（可选）标准化 → 模型，全部在折内拟合。"""
    steps: List[Tuple[str, object]] = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def fit_with_diagnostics(pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    """拟合管线并显式记录是否收敛，不静默吞掉 ConvergenceWarning。

    返回 ``n_iter``（迭代上限内的最大外循环次数）、``converged``、
    ``fit_status``、``max_iter`` 与警告原文。
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(X, y)

    est = pipe.named_steps["model"]
    raw_iter = getattr(est, "n_iter_", None)
    n_iter = None
    if raw_iter is not None:
        n_iter = int(np.max(np.atleast_1d(np.asarray(raw_iter, dtype=float))))

    raw_status = getattr(est, "fit_status_", None)
    fit_status = int(np.atleast_1d(raw_status)[0]) if raw_status is not None else None

    msgs = [
        str(w.message).strip()
        for w in caught
        if issubclass(w.category, ConvergenceWarning)
    ]
    converged = (not msgs) and (fit_status in (None, 0))
    return {
        "n_iter": n_iter,
        "max_iter": getattr(est, "max_iter", None),
        "fit_status": fit_status,
        "converged": bool(converged),
        "convergence_warning": "; ".join(msgs) if msgs else None,
    }


def _positive_scores(pipe: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, str]:
    """取连续打分：优先 decision_function，其次 predict_proba，最后退回硬标签。"""
    est = pipe.named_steps["model"]
    if hasattr(est, "decision_function"):
        return np.asarray(pipe.decision_function(X), dtype=float), "decision_function"
    if hasattr(est, "predict_proba"):
        return np.asarray(pipe.predict_proba(X))[:, 1], "predict_proba"
    return np.asarray(pipe.predict(X), dtype=float), "predict(硬标签)"


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def binary_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """逐类（0=阴性 / 1=阳性）precision、recall、F1 与支持样本数。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        p = precision_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
        r = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
        f = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
        pm = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rm = recall_score(y_true, y_pred, average="macro", zero_division=0)
        fm = f1_score(y_true, y_pred, average="macro", zero_division=0)
    support = np.bincount(np.asarray(y_true, dtype=int), minlength=2)
    return {
        "precision_neg": float(p[0]),
        "recall_neg": float(r[0]),
        "f1_neg": float(f[0]),
        "precision_pos": float(p[1]),
        "recall_pos": float(r[1]),
        "f1_pos": float(f[1]),
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "support_neg": int(support[0]),
        "support_pos": int(support[1]),
    }


def _fold_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    per_class = binary_per_class(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **per_class,
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "auc": float(roc_auc_score(y_true, score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# --------------------------------------------------------------------------
# 分类评估
# --------------------------------------------------------------------------
def evaluate_classifier_cv(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, float]:
    """五折**折均值**分类指标，与官方 baselines.py 逐位对齐。"""
    pipe = make_pipeline(model, scale=scale)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        # 与 baselines.py 完全相同的调用形式，保证逐位可比
        return {
            "accuracy": float(cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean()),
            "precision": float(cross_val_score(pipe, X, y, cv=cv, scoring="precision").mean()),
            "recall": float(cross_val_score(pipe, X, y, cv=cv, scoring="recall").mean()),
            "f1": float(cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean()),
            "auc": float(cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()),
        }


def evaluate_classifier_detailed(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, object]:
    """分类完整评估：折均值 + 逐折明细 + OOF 汇总 + 收敛诊断。

    返回结构：
    - ``fold_mean``：五折折均值（口径与 baselines.py 相同）
    - ``per_fold``：每折指标与收敛信息
    - ``oof``：把 5 折折外预测拼成全表后重算的汇总指标（含混淆矩阵、逐类指标）
    - ``all_converged``：是否存在未收敛折
    """
    per_fold: List[Dict[str, object]] = []
    oof_pred = np.zeros(len(y), dtype=int)
    oof_score = np.zeros(len(y), dtype=float)
    oof_hard = np.zeros(len(y), dtype=float)

    for k, (train_idx, test_idx) in enumerate(cv):
        pipe = make_pipeline(clone(model), scale=scale)
        diag = fit_with_diagnostics(pipe, X[train_idx], y[train_idx])
        score, score_src = _positive_scores(pipe, X[test_idx])
        train_score, _ = _positive_scores(pipe, X[train_idx])
        pred = pipe.predict(X[test_idx])
        oof_pred[test_idx] = pred
        oof_score[test_idx] = score
        oof_hard[test_idx] = pred.astype(float)

        metrics = _fold_classification_metrics(y[test_idx], pred, score)
        metrics.update({
            "fold": k,
            "train_auc": float(roc_auc_score(y[train_idx], train_score)),
            "score_source": score_src,
            **diag,
        })
        per_fold.append(metrics)

    metric_keys = [
        "accuracy", "precision_pos", "recall_pos", "f1_pos",
        "precision_neg", "recall_neg", "f1_neg",
        "macro_precision", "macro_recall", "macro_f1",
        "sensitivity", "specificity", "auc", "train_auc",
        "tn", "fp", "fn", "tp", "support_neg", "support_pos",
    ]
    fold_mean = {
        key: float(np.mean([f[key] for f in per_fold])) for key in metric_keys
    }
    fold_std = {
        key: float(np.std([f[key] for f in per_fold], ddof=0)) for key in metric_keys
    }

    per_class_oof = binary_per_class(y, oof_pred)
    cm = confusion_matrix(y, oof_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    oof = {
        "accuracy": float(accuracy_score(y, oof_pred)),
        **per_class_oof,
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "auc_pooled_scores": float(roc_auc_score(y, oof_score)),
        "auc_hard_labels": float(roc_auc_score(y, oof_hard)),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    failed_folds = [f["fold"] for f in per_fold if not f["converged"]]
    return {
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "per_fold": per_fold,
        "oof": oof,
        "all_converged": not failed_folds,
        "failed_folds": failed_folds,
        "score_source": per_fold[0]["score_source"],
        # 只保留原始数组，不再提供混口径的标量别名：
        # 旧版把 accuracy/auc 取自 fold_mean、sensitivity/specificity 取自 oof，
        # 放在同一个扁平字典里极易被误读，已删除。调用方须显式写 fold_mean[...] 或 oof[...]。
        "oof_preds": oof_pred,
        "oof_scores": oof_score,
    }


def naive_classification_reference(
    y: np.ndarray, cv: List[Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, object]:
    """分类朴素参考线：每折用训练集多数类预测，返回折均值与 OOF 汇总。"""
    per_fold = []
    oof_pred = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in cv:
        values, counts = np.unique(y[train_idx], return_counts=True)
        majority = int(values[np.argmax(counts)])
        pred = np.full(len(test_idx), majority, dtype=int)
        oof_pred[test_idx] = pred
        per_fold.append({
            "accuracy": float(accuracy_score(y[test_idx], pred)),
            "f1": float(f1_score(y[test_idx], pred, zero_division=0)),
            "precision": float(precision_score(y[test_idx], pred, zero_division=0)),
            "recall": float(recall_score(y[test_idx], pred, zero_division=0)),
        })
    fold_mean = {k: float(np.mean([f[k] for f in per_fold])) for k in ["accuracy", "precision", "recall", "f1"]}
    return {
        "fold_mean": fold_mean,
        "oof": {"accuracy": float(accuracy_score(y, oof_pred))},
        "majority_share": float(max(y.mean(), 1 - y.mean())),
    }


# --------------------------------------------------------------------------
# 回归评估
# --------------------------------------------------------------------------
def evaluate_regressor_cv(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, float]:
    """五折**折均值**回归指标，与官方 baselines.py 逐位对齐。"""
    pipe = make_pipeline(model, scale=scale)
    r2 = cross_val_score(pipe, X, y, cv=cv, scoring="r2").mean()
    mae = -cross_val_score(pipe, X, y, cv=cv, scoring=MAE_SCORER).mean()
    mse = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_mean_squared_error").mean()
    return {"r2": float(r2), "mae": float(mae), "rmse": float(np.sqrt(mse))}


def evaluate_regressor_detailed(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, object]:
    """回归完整评估：折均值 + 逐折明细 + OOF 汇总 + 收敛诊断。"""
    per_fold: List[Dict[str, object]] = []
    oof_pred = np.zeros(len(y), dtype=float)
    train_r2s: List[float] = []

    for k, (train_idx, test_idx) in enumerate(cv):
        pipe = make_pipeline(clone(model), scale=scale)
        diag = fit_with_diagnostics(pipe, X[train_idx], y[train_idx])
        pred = pipe.predict(X[test_idx])
        oof_pred[test_idx] = pred
        train_pred = pipe.predict(X[train_idx])
        train_r2 = float(r2_score(y[train_idx], train_pred))
        train_r2s.append(train_r2)
        per_fold.append({
            "fold": k,
            "r2": float(r2_score(y[test_idx], pred)),
            "mae": float(mean_absolute_error(y[test_idx], pred)),
            "rmse": float(np.sqrt(mean_squared_error(y[test_idx], pred))),
            "train_r2": train_r2,
            **diag,
        })

    fold_mean = {
        key: float(np.mean([f[key] for f in per_fold]))
        for key in ["r2", "mae", "train_r2"]
    }
    # 官方 baselines.py 的 RMSE 口径是 sqrt(逐折 MSE 的均值)，不是"逐折 RMSE 的均值"。
    # 二者在数学上不等，对外报告统一采用官方口径，避免与基线表对不上。
    fold_mse = float(np.mean([f["rmse"] ** 2 for f in per_fold]))
    fold_mean["rmse"] = float(np.sqrt(fold_mse))
    fold_mean["rmse_via_fold_average"] = float(np.mean([f["rmse"] for f in per_fold]))
    fold_std = {
        key: float(np.std([f[key] for f in per_fold], ddof=0))
        for key in ["r2", "mae", "rmse"]
    }
    oof = {
        "r2": float(r2_score(y, oof_pred)),
        "mae": float(mean_absolute_error(y, oof_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, oof_pred))),
    }
    failed_folds = [f["fold"] for f in per_fold if not f["converged"]]
    return {
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "per_fold": per_fold,
        "oof": oof,
        "all_converged": not failed_folds,
        "failed_folds": failed_folds,
        # 不再提供扁平标量别名，调用方须显式写 fold_mean[...] 或 oof[...]
        "oof_preds": oof_pred,
    }


def naive_regression_reference(
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    """回归朴素参考线：每折训练集均值（DummyRegressor(strategy='mean')）。"""
    cv_metrics = evaluate_regressor_cv(DummyRegressor(strategy="mean"), X, y, cv, scale=False)
    oof_pred = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in cv:
        oof_pred[test_idx] = float(np.mean(y[train_idx]))
    cv_metrics["oof"] = {
        "r2": float(r2_score(y, oof_pred)),
        "mae": float(mean_absolute_error(y, oof_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, oof_pred))),
    }
    # 官方 baselines.py 打印的"全预测训练集均值"参考值（全表均值口径）
    cv_metrics["full_table_mean"] = {
        "r2": 0.0,
        "mae": float(np.abs(y - y.mean()).mean()),
        "rmse": float(y.std(ddof=0)),
    }
    return cv_metrics


# --------------------------------------------------------------------------
# 杂项
# --------------------------------------------------------------------------
def to_jsonable(obj):
    """把 numpy 标量/数组与 Path 递归转成可 JSON 序列化的对象。"""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False)
    return path


def describe_environment() -> Dict[str, str]:
    import platform
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "platform": platform.platform(),
    }


def ensure_utf8_stdout() -> None:
    """把标准输出/错误重配为 UTF-8。

    本项目的控制台输出含 `²`、`γ`、`Δ`、`≤`、`→` 等字符，在 Windows 中文环境
    的 GBK(cp936) 控制台下直接 `print` 会抛 ``UnicodeEncodeError`` 并中断实验。
    该函数不改变计算结果，只保证日志能打印出来。若不支持 ``reconfigure``
    （被重定向到非文本流时）则静默跳过。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

# ==========================================================================
# 统一科研可视化规范
# ==========================================================================

matplotlib.use("Agg")

# --------------------------------------------------------------------------
# 全局样式
# --------------------------------------------------------------------------
FIG_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
FIG_WIDTH_SINGLE = 7.2   # 单栏图（Markdown 正文宽度缩放后仍可读）
FIG_WIDTH_DOUBLE = 9.0   # 双子图
BASE_FONT_SIZE = 10
TITLE_FONT_SIZE = 11
LABEL_FONT_SIZE = 10
TICK_FONT_SIZE = 9
LEGEND_FONT_SIZE = 8.5

# 色彩语义（全项目统一，不按图随意改）
COLOR_BASELINE = "#1f5fa9"    # 官方固定基线 / 未调参
COLOR_TUNED = "#e07b39"       # 调参后 / 我的最优
COLOR_REFERENCE = "#8a8a8a"   # 朴素参考线 / 参考基准
COLOR_NEUTRAL = "#4a4a4a"     # 中性数据
COLOR_TRAIN = "#b03a48"       # 训练集指标
COLOR_VALID = "#1f5fa9"       # 验证/交叉验证指标
COLOR_POSITIVE = "#2e7d5b"    # 正向/达标
COLOR_NEGATIVE = "#a83232"    # 负向/退化

LINESTYLES = {
    "baseline": ("-", "o"),
    "tuned": ("--", "s"),
    "reference": (":", None),
    "train": ("--", "^"),
    "valid": ("-", "o"),
}

# 顺序型连续量：感知均匀色图
CMAP_SEQUENTIAL = "viridis"
# 零中心差值：发散色图
CMAP_DIVERGING = "RdBu_r"


def apply_style():
    """应用全局 rcParams。每次绘图入口调用一次即可。"""
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": BASE_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.constrained_layout.use": True,
        "legend.frameon": False,
    })


def save(fig, path: Path, note: str = "") -> Path:
    """保存并关闭，打印一行日志。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    suffix = f"（{note}）" if note else ""
    print(f"[图表] {path.name}{suffix}")
    return path


def direction(metric: str) -> str:
    """返回指标的优劣方向标记，用于轴标签。"""
    arrows = {
        "r2": "↑ 越高越好",
        "auc": "↑ 越高越好",
        "accuracy": "↑ 越高越好",
        "f1": "↑ 越高越好",
        "precision": "↑ 越高越好",
        "recall": "↑ 越高越好",
        "sensitivity": "↑ 越高越好",
        "specificity": "↑ 越高越好",
        "mae": "↓ 越低越好",
        "rmse": "↓ 越低越好",
    }
    return arrows.get(metric.lower(), "")


def axis_label(name: str, metric: str = "") -> str:
    """构造带方向说明的轴标签。"""
    arrow = direction(metric) if metric else ""
    return f"{name}（{arrow}）" if arrow else name


def annotate_best(ax, x, y, text, offset=(0, 12), color=COLOR_TUNED, fontsize=8.5):
    """用箭头标注图中的最优/关键点，样式统一。"""
    ax.annotate(
        text, xy=(x, y), xytext=offset, textcoords="offset points",
        fontsize=fontsize, color=color, ha="center",
        arrowprops=dict(arrowstyle="->", lw=1.0, color=color,
                        shrinkA=0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.7, alpha=0.9),
    )


def panel_label(ax, text):
    """子图编号 (a)/(b)，放在左上角外侧。"""
    ax.text(-0.02, 1.04, text, transform=ax.transAxes,
            fontsize=TITLE_FONT_SIZE, fontweight="bold",
            ha="right", va="bottom")

# ==========================================================================
# 官方基线复现核对
# ==========================================================================

TOL = 0.01

# 与 baselines.py 的 CLASSIFIERS / REGRESSORS 逐项对应（名称必须完全一致）
CLASSIFIERS = [
    ("KNN (k=5)", lambda: KNeighborsClassifier(5), True),
    ("Naive Bayes", lambda: GaussianNB(), False),
    ("Logistic Regression", lambda: LogisticRegression(max_iter=3000), True),
    ("SVM (linear)", lambda: SVC(kernel="linear"), True),
    ("SVM (RBF)", lambda: SVC(), True),
    ("Decision Tree (d=3)", lambda: DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED), False),
]

REGRESSORS = [
    ("Linear Regression", lambda: LinearRegression(), False),
    ("Ridge (alpha=1)", lambda: Ridge(alpha=1.0), True),
    ("Lasso (alpha=0.01)", lambda: Lasso(alpha=0.01), True),
    ("SVR (RBF, C=1)", lambda: SVR(C=1.0), True),
    ("Regression Tree (d=3)", lambda: DecisionTreeRegressor(max_depth=3, random_state=RANDOM_SEED), False),
]


def build_mine(data_dir: Path, verbose: bool = True) -> Dict[str, Dict[str, float]]:
    """按官方固定超参跑一遍，返回与 baselines.py 相同键格式的结果。"""
    X, y_cls, y_reg, _ = load_dataset(str(data_dir))
    cv = load_splits(str(data_dir))

    results: Dict[str, Dict[str, float]] = {}
    if verbose:
        print(f"[*] 分类基线核对（n={len(y_cls)}，固定五折）")
    for name, factory, scale in CLASSIFIERS:
        res = evaluate_classifier_cv(factory(), X, y_cls, cv, scale=scale)
        results[f"cleveland/cls/{name}"] = {k: round(float(v), 6) for k, v in res.items()}
        if verbose:
            print(f"    {name:<24} Acc={res['accuracy']:.6f} Prec={res['precision']:.6f} "
                  f"Rec={res['recall']:.6f} F1={res['f1']:.6f} AUC={res['auc']:.6f}")

    if verbose:
        print(f"[*] 回归基线核对（n={len(y_reg)}，固定五折）")
    for name, factory, scale in REGRESSORS:
        res = evaluate_regressor_cv(factory(), X, y_reg, cv, scale=scale)
        results[f"cleveland/reg/{name}"] = {k: round(float(v), 6) for k, v in res.items()}
        if verbose:
            print(f"    {name:<24} R2={res['r2']:.6f} MAE={res['mae']:.6f} RMSE={res['rmse']:.6f}")
    return results


def _run_official_script(args: List[str], data_dir: Path) -> subprocess.CompletedProcess:
    """执行官方脚本并稳健解码其输出。

    不用 ``text=True`` 让 Python 猜编码，也不用硬编码 UTF-8：
    官方 ``baselines.py`` 含大量中文，其字节编码取决于子进程的
    ``sys.stdout.encoding``（Windows 中文环境通常是 GBK/cp936，
    除非调用方已设 ``PYTHONIOENCODING``）。
    这里强制子进程用 UTF-8 输出，避免依赖父进程 locale。
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, *args], cwd=str(data_dir),
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )


def run_official(
    data_dir: Path,
    mine_path: Path,
    baseline_json_path: Path,
    verbose: bool = True,
) -> Tuple[Optional[Dict[str, Dict[str, float]]], str, str, int]:
    """调用官方 baselines.py：先取 --json，再跑 --verify。返回 (基线字典, json输出, verify输出, 返回码)。"""
    script = data_dir / "baselines.py"
    if not script.is_file():
        raise FileNotFoundError(f"官方基线脚本不存在: {script}")

    proc_json = _run_official_script([str(script), "--json"], data_dir)
    if proc_json.returncode != 0:
        raise RuntimeError(
            f"官方 baselines.py --json 执行失败（退出码 {proc_json.returncode}）:\n{proc_json.stderr}")
    out_json = proc_json.stdout
    # --json 打印的是"人类可读段 + JSON 段"，取最后一个完整 JSON 对象
    start = out_json.rfind("\n{")
    json_text = out_json[start:].strip() if start >= 0 else out_json[out_json.find("{"):].strip()
    baseline = json.loads(json_text)
    dump_json(baseline, baseline_json_path)

    proc_verify = _run_official_script([str(script), "--verify", str(mine_path)], data_dir)
    verify_out = (proc_verify.stdout or "") + (proc_verify.stderr or "")
    if verbose:
        print(f"[*] 官方脚本: {script}")
        print(f"[*] mine.json: {mine_path}")
        print(f"[*] 官方 --verify 返回码: {proc_verify.returncode}")
    return baseline, out_json, verify_out, proc_verify.returncode


def independent_diff(
    baseline: Dict[str, Dict[str, float]],
    mine: Dict[str, Dict[str, float]],
    tol: float = TOL,
) -> Tuple[List[Dict[str, object]], int]:
    """独立重算逐项差值，作为对官方输出的交叉核对。"""
    rows: List[Dict[str, object]] = []
    n_bad = 0
    for key, ref in baseline.items():
        got = mine.get(key)
        if got is None:
            rows.append({"key": key, "metric": "*", "baseline": None, "mine": None,
                         "diff": None, "status": "missing"})
            n_bad += 1
            continue
        for metric, ref_v in ref.items():
            my_v = got.get(metric)
            if my_v is None:
                rows.append({"key": key, "metric": metric, "baseline": float(ref_v),
                             "mine": None, "diff": None, "status": "missing"})
                n_bad += 1
                continue
            d = float(my_v) - float(ref_v)
            ok = abs(d) <= tol
            if not ok:
                n_bad += 1
            rows.append({
                "key": key, "metric": metric,
                "baseline": float(ref_v), "mine": float(my_v),
                "diff": d, "status": "ok" if ok else "exceeds_tolerance",
            })
    return rows, n_bad


def official_says_pass(verify_out: str) -> bool:
    """从官方输出中判断其结论（兼容不同措辞）。"""
    if "全部在容差内" in verify_out:
        return True
    if "超出容差" in verify_out:
        return False
    return False


def run_verify(
    data_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
    keep_files: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """执行完整的官方基线核对。返回结果字典，``passed`` 为最终判定。"""
    data_path = find_data_dir(data_dir)

    if out_dir:
        work = Path(out_dir)
        work.mkdir(parents=True, exist_ok=True)
        cleanup = not keep_files
    else:
        work = Path(tempfile.mkdtemp(prefix="a4_verify_"))
        cleanup = not keep_files

    mine_path = work / "mine.json"
    baseline_path = work / "baseline.json"

    print("\n" + "=" * 78)
    print("官方基线复现核对（容差 %.3f）" % TOL)
    print("=" * 78)

    mine = build_mine(data_path, verbose=verbose)
    dump_json(mine, mine_path)
    print(f"[+] mine.json 已写入: {mine_path}")

    baseline, raw_json, verify_out, verify_rc = run_official(
        data_path, mine_path, baseline_path, verbose=verbose)

    print("\n--- 官方 baselines.py --verify 的原始输出 ---")
    print(verify_out.strip() if verify_out.strip() else "(空)")

    rows, n_bad = independent_diff(baseline, mine, TOL)

    print("\n--- 逐项差值（独立重算，与官方输出交叉核对）---")
    print(f"  {'项目':<42}{'指标':>10}{'基线':>10}{'我的':>10}{'差值':>11}  判定")
    for r in rows:
        if r["status"] == "missing":
            print(f"  {r['key'].replace('cleveland/', 'CLE/'):<42}{r['metric']:>10}"
                  f"{'—':>10}{'—':>10}{'—':>11}  缺失")
            continue
        flag = "OK" if r["status"] == "ok" else "超容差"
        print(f"  {r['key'].replace('cleveland/', 'CLE/'):<42}{r['metric']:>10}"
              f"{r['baseline']:>10.6f}{r['mine']:>10.6f}{r['diff']:>+11.6f}  {flag}")

    max_abs = max((abs(r["diff"]) for r in rows if r["diff"] is not None), default=float("nan"))
    official_ok = official_says_pass(verify_out)

    # 覆盖度检查：independent_diff 只遍历 baseline 的键，因此若官方脚本少输出某个模型
    # （被裁剪、或键名拼写不同），mine 里多出来的模型会被静默跳过并误判为通过。
    # 这里显式要求 baseline 的键集合覆盖 mine，否则判失败。
    only_mine = sorted(set(mine) - set(baseline))
    only_baseline = sorted(set(baseline) - set(mine))

    passed = (n_bad == 0) and official_ok and verify_rc == 0 and not only_mine

    print("\n" + "-" * 78)
    print(f"  参与比对的项目数: {len(baseline)}（官方基线模型）/{len(mine)}（本项目模型）"
          f"/{len(rows)}（指标项）")
    print(f"  超出容差的指标项: {n_bad}")
    print(f"  最大绝对差值: {max_abs:.6f}")
    print(f"  官方脚本判定: {'通过' if official_ok else '未通过/无法判定'}")
    print(f"  独立重算判定: {'通过' if n_bad == 0 else '未通过'}")
    if only_mine:
        print(f"  [覆盖度] 这些模型本项目跑了但官方基线里没有，未被比对：{only_mine}")
    if only_baseline:
        print(f"  [覆盖度] 这些模型官方有但本项目没跑：{only_baseline}")
    if passed:
        print("  [PASS] 全部指标项差值均在容差内，官方 --verify 与独立重算一致，覆盖完整。")
    else:
        print("  [FAIL] 复现核对未通过。请检查预处理是否折内拟合、折是否正确、AUC 是否用连续分数。")
    print("-" * 78)

    if cleanup:
        # 用 shutil.rmtree 而不是逐个 unlink+rmdir：中途异常时也能清干净，
        # 不依赖平台对打开文件句柄的释放时机。
        import shutil

        shutil.rmtree(work, ignore_errors=True)

    return {
        "passed": bool(passed),
        "n_models": len(baseline),
        "n_metric_rows": len(rows),
        "n_exceeded": int(n_bad),
        "max_abs_diff": None if max_abs != max_abs else float(max_abs),
        "tolerance": TOL,
        "official_verify_stdout": verify_out,
        "official_verify_returncode": verify_rc,
        "official_says_pass": bool(official_ok),
        "only_in_mine": only_mine,
        "only_in_baseline": only_baseline,
        "coverage_complete": not only_mine,
        "rows": rows,
        "mine": mine,
        "baseline": baseline,
        "work_dir": None if cleanup else str(work),
    }

# ==========================================================================
# 数据探索图（figures/data_*）
# ==========================================================================

matplotlib.use("Agg")


FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_label_distribution(y_reg: np.ndarray, save_path: Path) -> dict:
    """num 五个等级的样本数与占比。"""
    levels = np.arange(5)
    counts = np.array([(y_reg == v).sum() for v in levels])
    shares = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 3.8))
    # 用中性灰表示阴性 vs 蓝表示阳性，避免与"基线/调参"语义色冲突
    colors = [viz.COLOR_REFERENCE] + [viz.COLOR_BASELINE] * 4
    bars = ax.bar(levels, counts, color=colors, width=0.62)

    for b, c, s in zip(bars, counts, shares):
        ax.text(b.get_x() + b.get_width() / 2, c + 5, f"{c}\n({s:.1f}%)",
                ha="center", va="bottom", fontsize=8.5)

    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(facecolor=viz.COLOR_REFERENCE, label="num=0（无显著狭窄）"),
                       Patch(facecolor=viz.COLOR_BASELINE, label="num>0（有显著狭窄）")],
              loc="upper right", fontsize=8)

    ax.axhline(0, color=viz.COLOR_NEUTRAL, linewidth=0.8)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"num={v}" for v in levels])
    ax.set_xlabel("狭窄程度分级 num（0 = 狭窄 <50%；1–4 = ≥50% 且递增）")
    ax.set_ylabel("样本数（例）")
    ax.set_ylim(0, counts.max() * 1.22)

    positive = counts[1:].sum()
    ax.set_title(
        f"标签分布：n={counts.sum()}，num=0 占 {shares[0]:.1f}%，"
        f"num>0 合计 {positive} 例（{positive / counts.sum() * 100:.1f}%）",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)
    return {
        "counts": counts.tolist(),
        "shares_pct": [round(float(s), 2) for s in shares],
        "n_total": int(counts.sum()),
        "n_positive": int(positive),
        "positive_rate": float(positive / counts.sum()),
    }


def plot_feature_vs_label(X: np.ndarray, y_reg: np.ndarray, feature_names: list,
                          save_path: Path, feature: str = "oldpeak") -> dict:
    """某一连续临床特征在各 num 等级下的分布（抖动散点 + 箱线图）。"""
    j = feature_names.index(feature)
    values = X[:, j]
    levels = np.arange(5)
    rng = np.random.default_rng(RANDOM_SEED)

    fig, ax = plt.subplots(figsize=(viz.FIG_WIDTH_SINGLE, 4.2))

    groups = [values[y_reg == v] for v in levels]
    # 箱体与散点共用同一单色系色阶（蓝色系，与 viz.COLOR_BASELINE 同族）：
    # num 是有序等级，用由浅到深的同色系同时编码等级与分布，
    # 不用跨色相的 viridis，避免读者把色相差异误读成类别差异。
    base = mcolors.to_rgb(viz.COLOR_BASELINE)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "a4_blue_ramp", [(1.0, 1.0, 1.0), base])
    shades = [cmap(t) for t in np.linspace(0.34, 0.95, len(levels))]

    bp = ax.boxplot(groups, positions=levels, widths=0.5, patch_artist=True,
                    showfliers=False, zorder=2)
    for patch, c in zip(bp["boxes"], shades):
        patch.set(facecolor=c, edgecolor=viz.COLOR_NEUTRAL, alpha=0.55,
                  linewidth=0.9)
    for line, c in zip(bp["medians"], shades):
        # 中位线用同色系的深色描边，保证在浅色箱体上仍可辨认
        line.set(color=viz.COLOR_NEUTRAL, linewidth=1.8, zorder=4)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set(color=viz.COLOR_REFERENCE, linewidth=1.0)

    for v, c in zip(levels, shades):
        g = values[y_reg == v]
        xj = v + rng.uniform(-0.19, 0.19, size=len(g))
        ax.scatter(xj, g, s=13, alpha=0.68, color=c,
                   edgecolor=viz.COLOR_NEUTRAL, linewidth=0.25, zorder=3)
        ax.text(v, np.nanmax(values) + 0.35,
                f"n={len(g)}", ha="center", fontsize=8, color=viz.COLOR_NEUTRAL)

    ax.set_xticks(levels)
    ax.set_xticklabels([f"num={v}" for v in levels])
    ax.set_xlabel("狭窄程度分级 num")
    ax.set_ylabel(f"{feature}（运动诱发 ST 段压低，mm）")
    ax.set_ylim(-0.4, np.nanmax(values) + 0.9)

    medians = [float(np.median(g)) if len(g) else float("nan") for g in groups]
    ax.set_title(
        f"oldpeak 与狭窄程度分级的关系（各等级中位数 "
        f"{'/'.join(f'{m:.2f}' for m in medians)} mm）",
        fontsize=viz.TITLE_FONT_SIZE)
    viz.save(fig, save_path)
    return {
        "feature": feature,
        "median_by_level": medians,
        "n_by_level": [int((y_reg == v).sum()) for v in levels],
    }


def run_data_exploration(data_dir: str = None) -> dict:
    """生成两张数据探索图并返回统计量。"""
    data_path = find_data_dir(data_dir)
    X, y_cls, y_reg, feature_names = load_dataset(str(data_path))

    print("\n" + "=" * 78)
    print(">>> 数据探索")
    print("=" * 78)

    label_stats = plot_label_distribution(y_reg, FIG_DIR / "data_label_distribution.png")
    print(f"  标签分布: {label_stats['counts']}（num>0 占 {label_stats['positive_rate']:.4f}）")

    feat_stats = plot_feature_vs_label(
        X, y_reg, feature_names, FIG_DIR / "data_feature_oldpeak.png", feature="oldpeak")
    print(f"  oldpeak 各级中位数: "
          f"{[round(m, 3) for m in feat_stats['median_by_level']]}")

    # 附带的描述统计（供报告引用，不单独成图）
    import pandas as pd

    df = pd.DataFrame(X, columns=feature_names)
    describe = {
        col: {
            "min": float(df[col].min()),
            "median": float(df[col].median()),
            "max": float(df[col].max()),
            "n_missing": int(df[col].isna().sum()),
        }
        for col in feature_names
    }

    return {
        "data_dir": str(data_path),
        "n_samples": int(len(y_reg)),
        "n_features": int(X.shape[1]),
        "label_distribution": label_stats,
        "oldpeak_vs_label": feat_stats,
        "feature_describe": describe,
        "n_missing_cells": int(np.isnan(X).sum()),
        "missing_by_feature": {
            col: int(np.isnan(X[:, i]).sum())
            for i, col in enumerate(feature_names) if np.isnan(X[:, i]).any()
        },
    }

# ==========================================================================
# 扩展分析：回归模型作为分类器（figures/reg_as_classifier）
# ==========================================================================

matplotlib.use("Agg")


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


# --------------------------------------------------------------------------
# 顶层初始化
# --------------------------------------------------------------------------
ensure_utf8_stdout()
apply_style()

# 本文件同时充当可视化模块，供 classify / regress / ablations 以
# `from assignment4 import main as viz` 复用样式常量与 save()；
# 下方数据探索与扩展分析两段的函数体沿用 viz.xxx 写法，故在此自引用别名。
viz = sys.modules[__name__]


# --------------------------------------------------------------------------
# 一键复现入口
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    """依次执行基线核对、数据探索、分类、回归、四项消融与回归转分类。"""
    parser = argparse.ArgumentParser(description="BME1322 Assignment 4 一键复现")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="assignment4-data 目录（含 heart_cleveland.csv 与 splits.json）")
    parser.add_argument("--verify", action="store_true",
                        help="先执行官方 baselines.py --verify 基线核对")
    parser.add_argument("--verify-only", action="store_true",
                        help="只执行基线核对，不跑其余实验")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="结果 JSON 输出目录（默认为系统临时目录，不写入数据目录）")
    parser.add_argument("--keep-verify-files", action="store_true",
                        help="保留 mine.json / baseline.json 便于人工检查")
    args = parser.parse_args(argv)

    # 三个必交脚本在此导入：它们反向依赖本文件的共享核心，
    # 放到函数体内可避免模块级循环导入。
    from assignment4.ablations import run_all_ablations
    from assignment4.classify import run_all_classification, summarize_for_console
    from assignment4.regress import run_all_regression

    start = time.time()
    try:
        data_path = find_data_dir(args.data_dir)
    except FileNotFoundError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    env = describe_environment()
    print("=" * 80)
    print(" BME1322 人工智能 Assignment 4：医学数据分类与回归")
    print(f" 数据路径: {data_path}")
    print(f" 运行环境: Python {env['python']}, numpy {env['numpy']}, "
          f"pandas {env['pandas']}, scikit-learn {env['scikit-learn']}")
    print("=" * 80)

    results = {"environment": env, "data_dir": str(data_path)}

    # Step 0：官方基线核对
    verify_result = None
    if args.verify or args.verify_only:
        print("\n[Step 0] 官方基线复现核对")
        verify_result = run_verify(str(data_path), keep_files=args.keep_verify_files)
        results["verify"] = verify_result
        if not verify_result["passed"]:
            print("\n[错误] 官方基线核对未通过，后续实验结果的参照系不可信。", file=sys.stderr)
            return 1
        if args.verify_only:
            print(f"\n核对完成，耗时 {time.time() - start:.1f} 秒")
            return 0

    # Step 0.5：数据探索图
    print("\n[Step 0.5] 数据探索")
    results["exploration"] = run_data_exploration(str(data_path))

    # Step 1：分类
    print("\n[Step 1] Task A 分类实验")
    cls_summary = run_all_classification(str(data_path))
    summarize_for_console(cls_summary)
    results["classification"] = cls_summary

    # Step 2：回归
    print("\n[Step 2] Task B 回归实验")
    reg_summary = run_all_regression(str(data_path))
    results["regression"] = reg_summary

    # Step 3：四项消融
    print("\n[Step 3] 四项消融与对照实验")
    abl_summary = run_all_ablations(str(data_path))
    results["ablations"] = abl_summary

    # Step 4：回归转分类器
    print("\n[Step 4] 回归模型改造为分类器")
    best_ridge = reg_summary["ridge_scan"]["best_record"]["alpha"]
    best_tree_depth = reg_summary["best_tree_r2"]["max_depth"]
    tree_depth = int(best_tree_depth) if best_tree_depth not in (None, "None") else 3
    rc_summary = run_regression_as_classifier(
        str(data_path), ridge_alpha=best_ridge, tree_depth=tree_depth)
    results["regression_as_classifier"] = rc_summary

    # 结果落盘（默认临时目录，绝不写进课程数据目录）
    out_dir = Path(args.results_dir) if args.results_dir else Path(tempfile.mkdtemp(prefix="a4_results_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = dump_json(results, out_dir / "a4_results.json")
    print(f"\n[+] 完整结果已写入: {out_file}")

    elapsed = time.time() - start
    print("\n" + "=" * 80)
    print(f" 全部实验执行完毕，耗时 {elapsed:.2f} 秒")
    print(f" 图表目录: {FIG_DIR}")
    if verify_result is not None:
        print(f" 基线核对: {'通过' if verify_result['passed'] else '未通过'}")
    print("=" * 80)
    if verify_result is not None and not verify_result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    # 以脚本方式运行时，把自身注册为规范模块名，使
    # `from assignment4.main import ...` 直接复用本模块，不会二次加载。
    sys.modules.setdefault("assignment4.main", sys.modules["__main__"])
    sys.exit(main())
