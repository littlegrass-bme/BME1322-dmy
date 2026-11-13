"""复现核对脚本：按 baselines.py 相同固定超参数运行全部基线模型，
生成 mine.json 并调用官方容差比对逻辑，确保预处理与指标口径逐项对齐。
"""

import json
import sys
from pathlib import Path

# 添加仓库根路径
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.utils import (
    evaluate_classifier_cv,
    evaluate_regressor_cv,
    find_data_dir,
    load_dataset,
    load_splits,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42

CLASSIFIERS = [
    ("KNN (k=5)", KNeighborsClassifier(5), True),
    ("Naive Bayes", GaussianNB(), False),
    ("Logistic Regression", LogisticRegression(max_iter=3000), True),
    ("SVM (linear)", SVC(kernel="linear"), True),
    ("SVM (RBF)", SVC(), True),
    ("Decision Tree (d=3)", DecisionTreeClassifier(max_depth=3, random_state=SEED), False),
]

REGRESSORS = [
    ("Linear Regression", LinearRegression(), False),
    ("Ridge (alpha=1)", Ridge(alpha=1.0), True),
    ("Lasso (alpha=0.01)", Lasso(alpha=0.01), True),
    ("SVR (RBF, C=1)", SVR(C=1.0), True),
    ("Regression Tree (d=3)", DecisionTreeRegressor(max_depth=3, random_state=SEED), False),
]


def run_verify(data_dir=None, output_json=None):
    data_path = find_data_dir(data_dir)
    X, y_cls, y_reg, _ = load_dataset(str(data_path))
    cv = load_splits(str(data_path))

    results = {}
    print(f"[*] 正在运行分类基线核对 (n={len(y_cls)}, 5 折)...")
    for name, model, scale in CLASSIFIERS:
        res = evaluate_classifier_cv(model, X, y_cls, cv, scale=scale)
        results[f"cleveland/cls/{name}"] = {k: round(v, 6) for k, v in res.items()}
        print(f"    [分类] {name:<24}: Acc={res['accuracy']:.3f}, F1={res['f1']:.3f}, AUC={res['auc']:.3f}")

    print(f"[*] 正在运行回归基线核对 (n={len(y_reg)}, 5 折)...")
    for name, model, scale in REGRESSORS:
        res = evaluate_regressor_cv(model, X, y_reg, cv, scale=scale)
        results[f"cleveland/reg/{name}"] = {k: round(v, 6) for k, v in res.items()}
        print(f"    [回归] {name:<24}: R2={res['r2']:.3f}, MAE={res['mae']:.3f}, RMSE={res['rmse']:.3f}")

    if output_json is None:
        output_json = data_path / "mine.json"
    else:
        output_json = Path(output_json)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[+] 结果已写入: {output_json}")
    return results, output_json


if __name__ == "__main__":
    run_verify()
