"""BME1322 Assignment 4: 公共工具模块。

包含数据定位、固定五折加载、无泄漏预处理管线、分类/回归评估协议。

评估协议约定（本模块统一口径，调用方不得混用）：
- ``evaluate_classifier_cv`` / ``evaluate_regressor_cv``
  返回五折**折均值**（逐折算指标再平均），与官方 ``baselines.py`` 逐位对齐。
- ``evaluate_classifier_detailed`` / ``evaluate_regressor_detailed``
  额外返回逐折明细、全样本 OOF（折外）汇总指标与收敛诊断。
  OOF 汇总是"把 5 折预测拼成全表再算一次"，与折均值不是同一个量，
  对外报告时必须标注口径。
"""

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.impute import SimpleImputer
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
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    here = Path(__file__).resolve().parent          # support/
    assignment_dir = here.parent                    # assignment4/
    repo_root = assignment_dir.parent               # 仓库根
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
