# BME1322 人工智能 Assignment 4: 医学数据分类与回归

本目录包含 BME1322 人工智能课程 Assignment 4 的完整可复现实验代码、消融实验、分析论证与学术实验报告。

## 目录结构

```text
assignment4/
├── main.py                 # 一键运行全部实验并生成全套图表与表格
├── classify.py             # Task A: 分类实验 (Linear SVM 与 RBF SVM 调参及过拟合分析)
├── regress.py              # Task B: 回归实验 (决策树预剪枝/后剪枝与岭回归正则化扫描)
├── ablations.py            # 四项必做消融实验 (特征、标准化、划分稳定性、多项式模型容量)
├── reg_classifier_exp.py   # 扩展实验: 回归模型改造为分类器的连续得分与截断阈值分析
├── verify_baseline.py      # 基线核对脚本 (与官方 baselines.py 逐位比对，容差 < 0.01)
├── utils.py                # 公共模块: 路径自动探测、无泄漏预处理管线与评估协议
├── analysis.md             # 4.6 三道核心讨论题深度解答
├── report.md               # 完整中文学术实验报告 (包含真实数字、图表引用与分析)
├── requirements.txt        # Python 依赖清单
└── figures/                # 报告引用的全部高清图表 (.png)
```

## 环境准备

推荐使用 Python 3.11 或更新版本（本次实验环境为 Python 3.13.5）。

安装核心依赖库：

```bash
pip install -r assignment4/requirements.txt
```

核心依赖包括：`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`。本项目所有可视化均基于纯 `matplotlib` 构建，无需额外部署外部渲染服务。

## 数据说明与路径配置

本作业采用 UCI Cleveland Heart Disease 数据集（303 例，13 个输入特征，标签 `num` 取值 0–4）。

> **注意**：根据课程提交规范，原始数据文件（`heart_cleveland.csv` 与 `splits.json`）属于课程统一材料，**不得提交至个人 Git 仓库中**。

代码内置了智能路径探测机制，会依次在下列位置寻找数据目录：
1. 命令行参数 `--data-dir <path>`
2. 当前目录或子目录下的 `assignment4-data/`
3. 相对路径 `../hw4/assignment4-data/`

如需显式指定数据路径，可直接通过命令行传入参数：

```bash
python assignment4/main.py --data-dir "F:/path/to/assignment4-data"
```

## 实验复现运行方法

在仓库根目录下，可通过以下命令一键运行完整实验流：

### 1. 一键运行全套实验（推荐）

```bash
python assignment4/main.py
```

该命令将依次执行分类基线与参数扫描、回归树复杂度控制与岭回归系数收缩、四项消融实验、回归转分类器实验，并在 `assignment4/figures/` 目录下生成全部 11 张高清科研图表。

### 2. 执行官方基线逐位核对

```bash
python assignment4/main.py --verify
```

该命令将运行全套基线模型（KNN、朴素贝叶斯、逻辑回归、SVM、线性回归、岭回归、Lasso、SVR、回归树），输出与官方 `baselines.py` 的指标逐项差值，所有项差值均满足 $\le 0.01$ 官方容差要求。

### 3. 分模块单独运行

亦可按需单独执行各个实验脚本：

```bash
# 仅运行分类实验与图表绘制
python assignment4/classify.py

# 仅运行回归实验与树结构/岭迹图绘制
python assignment4/regress.py

# 仅运行四项消融实验
python assignment4/ablations.py

# 仅运行回归转分类器深度分析
python assignment4/reg_classifier_exp.py
```

## 核心技术规范与实验保障

1. **绝对无数据泄漏保证**：缺失值中位数填补（`SimpleImputer`）与特征标准化（`StandardScaler`）均封装在 scikit-learn `Pipeline` 内部，仅在交叉验证训练折内拟合（`fit`）再应用于测试折（`transform`），严防全表泄漏。
2. **严格使用固定划分**：除消融实验 3 专项研究单次划分稳定性外，所有主实验严格采用课程给定的 `splits.json` 分层 5 折划分，确保结果横向可比。
3. **真实连续分数计算 AUC**：AUC 严格依据 SVM 决策函数 `decision_function` 输出的连续距离计算，坚决杜绝以硬分类标签计算伪 AUC。
