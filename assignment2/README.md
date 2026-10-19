# 手写数字识别

在仓库根目录使用 Python 打开中文手写界面：

```powershell
python assignment2/ui/main.py
```

使用 Python 3.11 或更新版本，也可以运行 `python -m assignment2.ui`。先安装 `requirements.txt` 中的依赖；Python 安装需要包含 Tkinter。当前界面使用固定十二特征联合门控模型，支持绘制、识别、特征作用展示，以及图像和真实数字标签的保存。标签为 0–9 的十个平铺单选按钮。

| 位置 | 内容 |
|---|---|
| [report.md](report.md) | 唯一报告：固定十二特征主方案与最后的门控 Bonus |
| [data/](data/) | MNIST 数据读取与校验：`mnist.py` |
| [evaluation/](evaluation/) | `metrics.py` 计算指标，`official_test.py` 执行完整测试集评估 |
| [experiments/](experiments/) | `baseline_suite.py` 运行历史对照，`baseline_plots.py` 绘图，`legacy_explanation.py` 解释旧特征网络 |
| [ui/](ui/) | 独立的中文界面代码、入口和实际运行截图 |
| [models/](models/) | `fixed12_bn.py` 实现课程十二特征网络，另含界面模型参数与来源清单 |
| [figures/](figures/) | 报告最终使用的流程、结构、指标与误分类图 |
| [research_v2/](research_v2/) | 共享归一化、离散模型和研究实现 |
| [research_v3/](research_v3/) | 十二特征、门控方法及报告生成器 |

`bayes_net.py`、`naive_bayes.py` 与 `main.py` 提供课程统一协议和训练评估入口。贝叶斯网络使用正文中的无门控十二特征及 H→Ru、BU→BL；手写界面从 `ui/main.py` 或 `python -m assignment2.ui` 启动。

根目录按课程提交协议保留以下文件，辅助实现按职责放入子目录：

```text
assignment2/
├── README.md
├── bayes_net.py
├── naive_bayes.py
├── main.py
├── requirements.txt
├── report.md
├── data/               # 数据读取
├── evaluation/         # 指标与正式评估
├── models/             # 十二特征网络与模型参数
├── experiments/        # 历史对照与分析脚本
├── research_v2/        # 共享特征和归一化研究实现
├── research_v3/        # 十二特征消融及报告生成
├── ui/                 # 界面、图像转换和样本保存
└── figures/            # 报告最终图表
```

## 界面与样本保存

在画板书写后点击“识别”，即可查看首选、次选和十类概率。每项特征显示测量状态、是否启用，以及对首选与次选的分数差：正值支持首选，负值支持次选。分数差来自条件概率表的对数概率，表示当前输入中的模型依据。

点击真实数字 0–9 中的一个按钮，再点击“保存样本”。标签由人工选择，继续书写或清空画板后会重置；保存也可在识别前进行。样本默认保存到本地 `assignment2/manual/`，包含原图、二十八像素输入、归一化图、标签及已有的预测记录。重复图像与相同标签会去重，标签冲突会提示。保存的样本不会自动参与训练。

启动时可以通过 `--manual-dir` 指定保存目录。界面加载仓库自带的小型模型，使用界面无需准备 MNIST 数据或重新训练。

人工标签与样本文件的读写由 `ui/sample_store.py` 负责，`ui/samples.py` 组合保存原图、模型输入与预测记录。

## 本地数据

MNIST 数据放在仓库外部。本机使用 `F:\大学\大三上\人工智能\hw2\assignment2-data\mnist`，训练评估时通过 `--data-dir` 指定。`manual/` 保存个人绘图与标签，`runs/` 保存完整实验预测和缓存；`tests/` 与 `results/` 保留本地检查和中间结果。原始数据、个人样本及这些检查产物由 `.gitignore` 排除。报告、最终图表和 `models/` 中的界面模型随 Git 同步。

界面的模型归档包含推理所需参数，启动和保存个人样本无需访问完整实验目录或重新训练。重新开展课程训练和研究实验时，需另外准备 MNIST 数据及相应实验缓存。

正式评估使用全部 60,000 张训练图像训练，并在完整 10,000 张测试图像上比较课程像素朴素贝叶斯与十二特征网络：

```powershell
python -m assignment2.main --stage final-test --data-dir 'F:\大学\大三上\人工智能\hw2\assignment2-data\mnist' --output-dir assignment2/runs/v3/final-fixed12-new-run
```

每次使用新的输出目录，配置、预测和中间结果写入本地 `runs/`。不指定 `--stage` 时执行训练集内验证。

本次完整官方测试中，像素朴素贝叶斯准确率为 84.33%，固定十二特征网络为 91.26%；详细指标和混淆矩阵见报告。

当前界面模型的 91.1833% 为 MNIST 训练集六折开发结果；个人手写表现通过实际保存的标签样本单独统计。课程入口对应无门控十二特征网络，门控作为报告最后的 Bonus。
