"""BME1322 Assignment 4: 主入口脚本。

一键运行分类实验、回归实验、四项消融与回归转分类器分析，重新生成全部
实验图表与结果 JSON。

用法：
    python assignment4/main.py --data-dir <assignment4-data 路径>
    python assignment4/main.py --verify --data-dir <path>     # 先做官方基线核对
    python assignment4/main.py --verify-only --data-dir <path>
    python assignment4/main.py --results-dir results

``--data-dir`` 会完整传递到所有子模块；不传时由 utils.find_data_dir 自动解析
（支持环境变量 A4_DATA_DIR 与当前目录向上搜索），不依赖任何本机绝对路径。
"""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from assignment4.ablations import run_all_ablations
from assignment4.classify import run_all_classification, summarize_for_console
from assignment4.support.explore import run_data_exploration
from assignment4.support.reg_classifier_exp import run_regression_as_classifier
from assignment4.regress import run_all_regression
from assignment4.support.utils import describe_environment, dump_json, ensure_utf8_stdout, find_data_dir
from assignment4.support.verify_baseline import run_verify

ensure_utf8_stdout()


def main(argv=None) -> int:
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
        verify_result = run_verify(
            str(data_path), keep_files=args.keep_verify_files)
        results["verify"] = verify_result
        if not verify_result["passed"]:
            print("\n[错误] 官方基线核对未通过，后续实验结果的参照系不可信。", file=sys.stderr)
            # 核对失败即中止：参照系不可信时继续跑完全部实验没有意义，
            # 且必须以非零退出码把失败信号传出去（不能吞掉）。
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
    import tempfile

    out_dir = Path(args.results_dir) if args.results_dir else Path(tempfile.mkdtemp(prefix="a4_results_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = dump_json(results, out_dir / "a4_results.json")
    print(f"\n[+] 完整结果已写入: {out_file}")

    elapsed = time.time() - start
    print("\n" + "=" * 80)
    print(f" 全部实验执行完毕，耗时 {elapsed:.2f} 秒")
    print(f" 图表目录: {Path(__file__).resolve().parent / 'figures'}")
    if verify_result is not None:
        print(f" 基线核对: {'通过' if verify_result['passed'] else '未通过'}")
    print("=" * 80)
    # 兜底：任何形态的核对失败都不能返回 0
    if verify_result is not None and not verify_result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
