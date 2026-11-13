"""BME1322 Assignment 4: 公共工具模块
包含数据读取、划分加载、预处理管线构建、分类与回归评估协议。
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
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


def find_data_dir(data_dir: Optional[str] = None) -> Path:
    """自动解析或定位 assignment4-data 所在目录，绝不硬编码绝对路径。"""
    candidates = []
    if data_dir:
        candidates.append(Path(data_dir))
    
    # 常用相对与推断路径
    base = Path(__file__).resolve().parent
    candidates.extend([
        base / "data",
        base.parent.parent / "hw4" / "assignment4-data",
        base.parent / "assignment4-data",
        Path.cwd() / "assignment4-data",
        Path.cwd() / "hw4" / "assignment4-data",
        Path("F:/大学/大三上/人工智能/hw4/assignment4-data"),
    ])

    for p in candidates:
        if p.exists() and (p / "heart_cleveland.csv").exists() and (p / "splits.json").exists():
            return p.resolve()

    raise FileNotFoundError(
        "未能定位 assignment4-data 数据目录。请通过 --data-dir 指定包含 heart_cleveland.csv 和 splits.json 的文件夹。"
    )


def load_dataset(
    data_dir: Optional[str] = None,
    drop_features: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读取 Cleveland 心脏病数据集。
    
    返回：
        X: 特征矩阵 (303, 13) 浮点型，缺失值保持为 NaN（供 Pipeline 内部 SimpleImputer 拟合）
        y_cls: 二分类标签 (num > 0)
        y_reg: 回归标签 (原始 num，0-4)
        features: 特征名称列表
    """
    path = find_data_dir(data_dir)
    csv_file = path / "heart_cleveland.csv"
    df = pd.read_csv(csv_file)

    feature_cols = [c for c in df.columns if c != "num"]
    if drop_features:
        feature_cols = [c for c in feature_cols if c not in drop_features]

    X = df[feature_cols].to_numpy(dtype=float)
    num = df["num"].to_numpy(dtype=float)
    y_cls = (num > 0).astype(int)
    y_reg = num

    return X, y_cls, y_reg, feature_cols


def load_splits(data_dir: Optional[str] = None, key: str = "cleveland") -> List[Tuple[np.ndarray, np.ndarray]]:
    """读取课程固定的 5 折划分，返回 [(train_idx, test_idx), ...] 列表。"""
    path = find_data_dir(data_dir)
    splits_file = path / "splits.json"
    with open(splits_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    folds = data[key]["folds"]
    n = sum(len(f) for f in folds)
    all_idx = np.arange(n)
    return [(np.setdiff1d(all_idx, np.asarray(test)), np.asarray(test)) for test in folds]


def make_pipeline(model: BaseEstimator, scale: bool = True, impute: bool = True) -> Pipeline:
    """构建严谨无泄漏的预处理管线。
    预处理（中位数填补、标准化）均在交叉验证每一折内部 fit_transform，严防数据泄漏。
    """
    steps = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def evaluate_classifier_cv(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, float]:
    """与 baselines.py 逐位对齐的分类 5 折交叉验证评估函数。
    计算 accuracy, precision, recall, f1, auc 的折均值。
    AUC 使用连续分数（decision_function 或 predict_proba）。
    """
    pipe = make_pipeline(model, scale=scale)
    acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy").mean()
    prec = cross_val_score(pipe, X, y, cv=cv, scoring="precision").mean()
    rec = cross_val_score(pipe, X, y, cv=cv, scoring="recall").mean()
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean()
    auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc": float(auc),
    }


def evaluate_classifier_detailed(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, object]:
    """详细分类评估：包含混淆矩阵、敏感性、特异性以及袋外全样本预测打分。"""
    oof_preds = np.zeros(len(y), dtype=int)
    oof_scores = np.zeros(len(y), dtype=float)
    train_aucs = []

    for train_idx, test_idx in cv:
        pipe = make_pipeline(clone(model), scale=scale)
        pipe.fit(X[train_idx], y[train_idx])

        # 连续打分获取
        estimator = pipe.named_steps["model"]
        if hasattr(estimator, "decision_function"):
            scores = pipe.decision_function(X[test_idx])
            train_sc = pipe.decision_function(X[train_idx])
        elif hasattr(estimator, "predict_proba"):
            scores = pipe.predict_proba(X[test_idx])[:, 1]
            train_sc = pipe.predict_proba(X[train_idx])[:, 1]
        else:
            scores = pipe.predict(X[test_idx]).astype(float)
            train_sc = pipe.predict(X[train_idx]).astype(float)

        preds = pipe.predict(X[test_idx])
        oof_preds[test_idx] = preds
        oof_scores[test_idx] = scores
        train_aucs.append(roc_auc_score(y[train_idx], train_sc))

    cm = confusion_matrix(y, oof_preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # 等价于正例 Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # 阴性确诊率

    base_metrics = evaluate_classifier_cv(model, X, y, cv, scale=scale)
    base_metrics.update({
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "train_auc": float(np.mean(train_aucs)),
        "confusion_matrix": cm.tolist(),
        "oof_preds": oof_preds,
        "oof_scores": oof_scores,
    })
    return base_metrics


def evaluate_regressor_cv(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, float]:
    """与 baselines.py 逐位对齐的回归 5 折交叉验证评估函数。
    计算 R2, MAE, RMSE 的折均值。
    """
    pipe = make_pipeline(model, scale=scale)
    r2 = cross_val_score(pipe, X, y, cv=cv, scoring="r2").mean()
    mae = -cross_val_score(pipe, X, y, cv=cv, scoring=MAE_SCORER).mean()
    mse = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_mean_squared_error").mean()
    rmse = np.sqrt(mse)

    return {
        "r2": float(r2),
        "mae": float(mae),
        "rmse": float(rmse),
    }


def evaluate_regressor_detailed(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: List[Tuple[np.ndarray, np.ndarray]],
    scale: bool = True,
) -> Dict[str, object]:
    """详细回归评估：包含袋外连续预测值与残差分析。"""
    oof_preds = np.zeros(len(y), dtype=float)
    train_r2s = []

    for train_idx, test_idx in cv:
        pipe = make_pipeline(clone(model), scale=scale)
        pipe.fit(X[train_idx], y[train_idx])
        preds = pipe.predict(X[test_idx])
        oof_preds[test_idx] = preds
        train_preds = pipe.predict(X[train_idx])
        train_r2s.append(r2_score(y[train_idx], train_preds))

    base_metrics = evaluate_regressor_cv(model, X, y, cv, scale=scale)
    base_metrics.update({
        "train_r2": float(np.mean(train_r2s)),
        "oof_preds": oof_preds,
    })
    return base_metrics
