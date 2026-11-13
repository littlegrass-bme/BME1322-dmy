# BME1322 人工智能 Assignment 4：医学数据分类与回归

本目录包含 Assignment 4 的可复现实验代码、四项消融、扩展分析与图表。
正式报告（`../report.md`）与讨论题简答（`../analysis.md`）另行维护。

## 目录结构

```text
assignment4/
├── main.py                 # 统一入口：一键运行全部实验并生成图表与结果 JSON
├── classify.py             # Task A：Linear/RBF SVM 对比、C 扫描、C-γ 网格、嵌套选参偏差
├── regress.py              # Task B：回归树深度扫描、无泄漏 ccp 后剪枝、Ridge 系数
├── ablations.py            # 四项必做消融（特征、标准化、划分稳定性、模型容量）
├── requirements.txt        # 实测通过的依赖版本
├── figures/                # 报告图表（PNG；后剪枝树另有可缩放 SVG）
└── support/                # 辅助模块：公共函数、绘图规范、基线核对与扩展分析
    ├── __init__.py         # 定义 ASSIGNMENT_DIR 与 FIG_DIR
    ├── utils.py            # 数据定位、固定五折、无泄漏管线、评估协议
    ├── viz.py              # 统一样式常量与保存函数
    ├── explore.py          # 数据探索图（标签分布、oldpeak 分组）
    ├── reg_classifier_exp.py  # 扩展：回归模型作为分类器（连续分 AUC + 阈值扫描）
    ├── verify_baseline.py  # 官方基线复现核对（真正调用 baselines.py --verify）
    └── README.md           # 本文件
```

主实验逻辑（SVM 扫描、回归树与岭回归、四项消融）位于 `assignment4/` 下的
`classify.py`、`regress.py`、`ablations.py`；`support/` 只承载公共能力与扩展分析。

## 环境

实测环境：Python 3.13.5、numpy 2.3.1、pandas 2.3.3、scipy 1.16.3、
scikit-learn 1.8.0、matplotlib 3.10.8（Windows）。

```bash
pip install -r assignment4/requirements.txt
```

## 数据

需要课程提供的 `assignment4-data/`（含 `heart_cleveland.csv`、`splits.json`、
`baselines.py`）。**原始数据不提交进仓库**，需自行放置。

数据目录按以下顺序解析，任选其一即可（不依赖任何本机绝对路径）：

1. 命令行 `--data-dir <path>`；
2. 环境变量 `A4_DATA_DIR`；
3. 从当前工作目录逐级向上查找 `assignment4-data/` 或 `hw4/assignment4-data/`。

因此从仓库根目录、`assignment4/` 或任意其他目录运行都能定位数据。

## 运行

以下命令均在**仓库根目录**执行。

```bash
# 完整实验（分类 + 回归 + 四项消融 + 回归转分类器）
python -m assignment4.main --data-dir /path/to/assignment4-data

# 官方基线复现核对（只做核对，不跑其余实验）
python -m assignment4.main --verify-only --data-dir /path/to/assignment4-data

# 先核对基线，再跑完整实验
python -m assignment4.main --verify --data-dir /path/to/assignment4-data

# 指定结果 JSON 输出目录（默认写系统临时目录，绝不写进课程数据目录）
python -m assignment4.main --data-dir /path/to/assignment4-data --results-dir ./results
```

分模块单独运行同样接受 `--data-dir`：

```bash
python -m assignment4.classify --data-dir /path/to/assignment4-data
python -m assignment4.regress --data-dir /path/to/assignment4-data
python -m assignment4.ablations --data-dir /path/to/assignment4-data
python -m assignment4.support.reg_classifier_exp --data-dir /path/to/assignment4-data

# verify_baseline.py 也可独立运行，失败时退出码为 1
python -m assignment4.support.verify_baseline --data-dir /path/to/assignment4-data
```

也可以直接按文件路径运行，脚本会自动把仓库根加入 `sys.path`：

```bash
python assignment4/main.py --data-dir /path/to/assignment4-data
python assignment4/classify.py --data-dir /path/to/assignment4-data
python assignment4/regress.py --data-dir /path/to/assignment4-data
python assignment4/ablations.py --data-dir /path/to/assignment4-data
python assignment4/support/reg_classifier_exp.py --data-dir /path/to/assignment4-data
python assignment4/support/verify_baseline.py --data-dir /path/to/assignment4-data
```

> **Windows 中文环境提示**：程序内部已自动把 stdout/stderr 重配为 UTF-8，
> 调用官方 `baselines.py` 的子进程也强制使用 UTF-8，因此在默认的 GBK(cp936)
> 控制台下也能正常打印含 `²`、`γ`、`Δ` 的日志，无需手动设置
> `PYTHONIOENCODING`。若你把输出重定向到文件后再用其他工具查看，
> 请按 UTF-8 解码。

所有图表统一写入 `assignment4/figures/`，与 `support/` 的层级无关。

## 基线核对说明

`--verify-only` 会：

1. 用与 `baselines.py` 相同的固定超参与固定五折重跑 11 个参考模型，写出 `mine.json`；
2. 以子进程方式真正执行官方 `baselines.py --verify mine.json` 并捕获其输出；
3. 自己独立重算 45 个指标项的差值，作为对官方输出的交叉核对；
4. 任一项 `|Δ| > 0.01`、或官方判定未通过、或子进程非零退出，均判为失败并返回非零退出码。

临时文件写在系统临时目录（可用 `--keep-verify-files` 保留以便人工检查），
不会写入课程数据目录。

## 评估口径约定

报告与日志中的数字必须标明口径，两种口径不可混用：

* **五折折均值**（`*_fold_mean`）：每折算一次指标，再对 5 个值取平均。
  与官方 `baselines.py` 一致，也是本作业各扫描表的默认口径。
* **全样本折外汇总**（`*_oof`）：把 5 折的折外预测拼成全表后重算一次指标。
  用于混淆矩阵、逐类指标与敏感性/特异性。

此外，`regress.py` 中的"解释性全数据树"由全样本拟合，其训练 R² **不是**泛化性能，
只用于展示分裂结构；其泛化性能以嵌套交叉验证的折均值为准。
