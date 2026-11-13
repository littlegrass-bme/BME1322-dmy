"""BME1322 Assignment 4: 主入口脚本
一键运行全部分类实验、回归实验、四项消融实验与回归转分类器扩展分析，
重新生成全部实验图表与报告核心数据。

用法：
    python main.py
    python main.py --data-dir "F:/path/to/assignment4-data"
    python main.py --verify
"""

import argparse
import sys
import time
from pathlib import Path

# 添加仓库根路径支持跨目录调用
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from assignment4.ablations import run_all_ablations
from assignment4.classify import run_all_classification
from assignment4.reg_classifier_exp import run_regression_as_classifier
from assignment4.regress import run_all_regression
from assignment4.utils import find_data_dir
from assignment4.verify_baseline import run_verify


def main():
    parser = argparse.ArgumentParser(description="BME1322 Assignment 4: 一键复现全部实验")
    parser.add_argument("--data-dir", type=str, default=None, help="assignment4-data 所在路径")
    parser.add_argument("--verify", action="store_true", help="运行基线对齐核对")
    args = parser.parse_args()

    start_time = time.time()
    data_path = find_data_dir(args.data_dir)
    print("=" * 80)
    print(" BME1322 人工智能 Assignment 4: 医学数据分类与回归统一实验")
    print(f" 数据路径: {data_path}")
    print("=" * 80)

    # 1. 基线复现核对
    if args.verify:
        print("\n[Step 0] 正在执行官方基线核对...")
        run_verify(str(data_path))

    # 2. Task A 分类实验
    print("\n[Step 1] 正在执行 Task A 分类实验 (Linear SVM vs RBF SVM)...")
    cls_summary = run_all_classification(str(data_path))

    # 3. Task B 回归实验
    print("\n[Step 2] 正在执行 Task B 回归实验 (Decision Tree vs Ridge)...")
    reg_summary = run_all_regression(str(data_path))

    # 4. 四项消融实验
    print("\n[Step 3] 正在执行四项消融与对照实验...")
    ablation_summary = run_all_ablations(str(data_path))

    # 5. 回归转分类器分析
    print("\n[Step 4] 正在执行回归模型改造为分类器实验...")
    run_regression_as_classifier()

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f" 全部实验执行完毕！耗时: {elapsed:.2f} 秒")
    print(f" 生成图表目录: {Path(__file__).resolve().parent / 'figures'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
