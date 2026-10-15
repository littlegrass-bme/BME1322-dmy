# 手写数字识别

在仓库根目录使用 Python 打开中文手写界面：

```powershell
python assignment2/ui/main.py
```

使用 Python 3.11 或更新版本，也可以运行 `python -m assignment2.ui`。本机已验证的解释器是 `C:\Users\21895\miniconda3\python.exe`，完整启动命令见[界面使用说明](docs/UI_USAGE.md)。当前界面使用固定十二特征联合门控模型，支持绘制、识别、特征作用展示，以及图像和真实数字标签的保存。标签为 0–9 的十个平铺单选按钮。

| 位置 | 内容 |
|---|---|
| [report.md](report.md) | 唯一报告：固定十二特征主方案与最后的门控 Bonus |
| [docs/UI_USAGE.md](docs/UI_USAGE.md) | 界面启动、预测解释与样本保存说明 |
| [ui/](ui/) | 独立的中文界面代码、入口和实际运行截图 |
| [models/](models/) | 界面使用的小型模型与来源清单 |
| [figures/](figures/) | 报告最终使用的流程、结构、指标与误分类图 |
| [research_v2/](research_v2/) | 共享归一化、离散模型和研究实现 |
| [research_v3/](research_v3/) | 十二特征、门控方法及报告生成器 |

`bayes_net.py`、`naive_bayes.py`、`data_pipeline.py`、`main.py` 保留课程入口；手写界面统一从 `ui/main.py` 或 `python -m assignment2.ui` 启动。

## 本地数据

MNIST 数据放在仓库外部。本机使用 `F:\大学\大三上\人工智能\hw2\assignment2-data\mnist`，训练评估时通过 `--data-dir` 指定。`manual/` 保存个人绘图与标签，`runs/` 保存完整实验预测和缓存；`tests/` 与 `results/` 保留本地检查和中间结果。原始数据、个人样本及这些检查产物由 `.gitignore` 排除。报告、最终图表和 `models/` 中的界面模型随 Git 同步。

界面的模型归档包含推理所需参数，启动和保存个人样本无需访问完整实验目录或重新训练。重新开展课程训练和研究实验时，需另外准备 MNIST 数据及相应实验缓存。

当前界面模型的 91.1833% 为 MNIST 训练集六折开发结果；个人手写表现通过实际保存的标签样本单独统计。报告正文的无门控十二特征方案对应 `research_v3/model.py`，门控放在最后的 Bonus。课程协议入口目前保留此前锁定的 V2 实现，切换入口与完整测试集评估待确认。
