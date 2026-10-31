# BME1322 人工智能课程作业

本仓库用于整理个人在 BME1322《人工智能》课程中的作业代码、实验报告、可视化结果和必要的运行说明。各次作业按编号分别存放，课程提交代码与拓展实验尽量保持在对应目录内。

## 课程资料与作业仓库

请注意区分课程教学资料和个人作业：

- **课程资料仓库**：课程讲义、教学材料及课程发布的作业说明，见 [BME1322-2026F-ShanghaiTech](https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech)。
- **个人作业仓库**：当前仓库 `littlegrass-bme/BME1322-dmy`，用于保存个人完成的代码、报告和实验结果。

课程资料以课程仓库及教师发布的文件为准；本仓库中的报告和实现是个人作业成果，不替代课程原始要求。

## 作业目录

| 作业 | 主题 | 主要内容 |
|---|---|---|
| [Assignment 0](assignment0/) | 用 AI 学 AI | 记录 AI 工具在课程学习、论文阅读、科研项目、代码开发和写作中的使用方式，并通过概念问答、代码调试和文字整理等任务进行体验与测试。 |
| [Assignment 1](assignment1/) | 广义五子棋 AI | 实现支持不同棋盘大小和连珠数的广义五子棋，使用 Negamax、Alpha-Beta 剪枝、置换表、威胁延伸和着法排序等方法进行对抗搜索；支持人人、人机、机机对战及图形界面。 |
| [Assignment 2](assignment2/) | 手写数字识别 | 使用 MNIST 数据集比较像素朴素贝叶斯与基于固定十二个特征的贝叶斯网络，并提供中文手写识别界面、类别概率展示和个人样本保存功能。报告还记录了特征门控等拓展实验。 |
| [Assignment 3](assignment3/) | 血糖调控与强化学习 | 在课程血糖模拟环境中比较 Model-Based 与 Q-Learning：前者从经验估计状态转移和奖励模型，再通过价值迭代规划；后者直接更新状态—动作价值。另包含数据量、学习率、探索率和访问次数奖励等拓展实验。 |

## 环境与运行

各作业使用的依赖不同，建议按对应目录的 `requirements.txt` 安装，不需要安装一个统一的全局依赖环境。以下命令均从仓库根目录执行。

### Assignment 0：用 AI 学 AI

本作业以文字记录和测试材料为主，阅读 [BME1322_assignment0.md](assignment0/BME1322_assignment0.md) 即可。

### Assignment 1：广义五子棋

- Python：3.9 或更新版本。
- 核心程序和 Tkinter 图形界面使用 Python 标准库，无需额外第三方依赖。

启动图形界面：

```powershell
python assignment1/main.py --gui
```

启动命令行人机对战（默认 15×15 棋盘、五子连珠、人类执黑）：

```powershell
python assignment1/main.py --mode pve --board 15 --win 5
```

也可以通过 `--mode pvp` 或 `--mode eve` 选择人人对战或机机对战。更多参数可运行：

```powershell
python assignment1/main.py --help
```

主要文件：`gomoku_game.py`（规则引擎）、`gomoku_ai.py`（正式 AI）、`arena.py`（对战协议与 AI 加载）、`gui.py` 和 `gui_controller.py`（图形界面）。

### Assignment 2：手写数字识别

- 依赖：见 [assignment2/requirements.txt](assignment2/requirements.txt)。
- 图形界面需要当前 Python 安装包含 Tkinter。
- 课程实验使用 MNIST；原始数据集不随仓库提交，运行训练或正式测试时需要自行准备数据目录。

安装依赖：

```powershell
pip install -r assignment2/requirements.txt
```

启动中文手写识别界面：

```powershell
python assignment2/ui/main.py
```

界面使用仓库内归档的模型参数，不需要先下载 MNIST 或重新训练。运行课程验证：

```powershell
python -m assignment2.main
```

如需执行完整官方测试集评估，显式指定 MNIST 数据目录和输出目录：

```powershell
python -m assignment2.main --stage final-test --data-dir "<MNIST数据目录>" --output-dir assignment2/runs/final-test
```

主要文件：`naive_bayes.py`、`bayes_net.py` 和 `main.py` 为课程模型与统一入口；`data/`、`evaluation/`、`experiments/`、`models/`、`research_v2/`、`research_v3/` 和 `ui/` 按职责存放数据处理、评估、实验、模型及界面实现。详细说明见 [assignment2/README.md](assignment2/README.md)。

### Assignment 3：血糖调控与强化学习

- 依赖：见 [assignment3/requirements.txt](assignment3/requirements.txt)。
- 运行需要课程提供的环境模块 `glucose_env.py)。该课程环境文件未复制进个人仓库；执行前需按课程要求将其放在仓库根目录，或确保其所在目录已加入 `PYTHONPATH`。
- 离线实验数据由课程环境中的采集函数生成，不需要下载额外数据集。

安装依赖：

```powershell
pip install -r assignment3/requirements.txt
```

运行课程主实验并生成报告所需图表：

```powershell
python -m assignment3.main
```

运行拓展实验：

```powershell
python -m assignment3.extended_experiments
```

主实验图表输出到 `assignment3/figures/`；拓展实验图表和汇总数据输出到 `assignment3/extended_results/`。主要实现为 `model_based.py`（模型估计与价值迭代）和 `q_learning.py`（表格 Q-Learning）；实验报告见 [report.md](assignment3/report.md)，简答内容见 [analysis.md](assignment3/analysis.md)。

## 文件与数据说明

- `report.md`：对应作业的实验报告或文字说明；具体内容以各作业目录为准。
- `figures/`、`assets/`：报告中引用的最终图表、界面截图或展示素材。
- `requirements.txt`：对应作业的 Python 依赖。
- MNIST 原始数据、课程提供的环境脚本、个人运行缓存及大规模中间结果不统一存放在仓库中。运行需要这些文件的作业时，请按对应目录说明准备。
- 复现实验前建议先阅读对应作业的报告和目录内 README，确认数据路径、运行入口及输出位置。
