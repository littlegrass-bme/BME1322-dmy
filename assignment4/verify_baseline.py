"""复现核对：真正调用官方 ``baselines.py --verify`` 做逐项比对。

旧版只生成 ``mine.json``，从不调用官方脚本，报告里的"完美对齐"没有执行证据。
本版流程：

1. 用与 ``baselines.py`` **完全相同**的固定超参、Pipeline 与固定五折，跑 11 个参考模型，
   写出键格式为 ``cleveland/<cls|reg>/<模型名>`` 的 ``mine.json``；
2. 把官方 ``baselines.py --json`` 的输出存为 ``baseline.json``；
3. 调用 ``python baselines.py --verify mine.json``，捕获它的 stdout；
4. 自己再算一遍逐项差值（作为独立交叉核对，防止官方脚本输出被误读）；
5. 任何一项 ``|Δ| > 0.01`` 即判定失败，返回非零退出码，绝不打印虚假通过。

临时文件默认写到系统临时目录，不会写进课程数据目录。
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from assignment4.utils import (
    RANDOM_SEED,
    dump_json,
    ensure_utf8_stdout,
    evaluate_classifier_cv,
    evaluate_regressor_cv,
    find_data_dir,
    load_dataset,
    load_splits,
)

ensure_utf8_stdout()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="官方基线复现核对")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 目录")
    parser.add_argument("--out-dir", type=str, default=None, help="中间文件目录（默认系统临时目录）")
    parser.add_argument("--keep-files", action="store_true", help="保留 mine.json / baseline.json")
    args = parser.parse_args()
    result = run_verify(args.data_dir, args.out_dir, keep_files=args.keep_files)
    sys.exit(0 if result["passed"] else 1)
