# 视觉与知识卡权重实验

`visual_base/` 包含 651 例视觉五折实验，`joint/` 包含 60 例单图知识卡联合扫描。两项实验使用不同的视觉底座。

视觉实验在每折 F 集的内层折外预测上，以 logloss 选择融合权重。D 集在特异度不低于 80% 的阈值中，先选择真阳性数最多者，再按真阴性数和阈值从大到小依次打破平局。E 集用于评估。

60 例实验的 B、Q 来自独立封存的视觉和近邻模型，V 是结合单图与知识卡所得的未标定概率，沿用各病例原折阈值。B/Q/V = 82.5%/2.5%/15% 是该子集提出的固定候选。全量检验结果见[配对统计](../single_full/paired_weights.csv)中的 preset。

## 三模块五折扫描

报告图 4 使用[全量实验开发集网格](../single_full/development_grid.csv)和[各折锁定配比](../single_full/development_locks.csv)。每折在开发集特异度至少 80% 的条件下，依次优先减少漏诊、提高最差组敏感度、减少误报和降低对数损失。颜色表示五折开发集平均漏诊数，空心圆为各折细扫后选定的组合。可在本目录运行 `python -B figures/plot_weights.py` 重绘。添加 `--interactive` 可生成本地交互图。

[核验网格](figures/development_grid.py)需要私有的 visual.csv、scores.csv 和 locked.json。[配对分析](figures/paired_weights.py)读取私有的 oof.csv。表内 BQ 是图文实验的固定视觉加近邻对照，preset 是 60 例提出的配比，joint 是逐折选权。三者使用同一视觉底座，另见[实验汇总](../single_full/metrics.csv)。

## 环境与数据

Python 3.9+，依赖 [NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/)、[SciPy](https://scipy.org/) 和 [scikit-learn](https://scikit-learn.org/)；绘图需要 [Matplotlib](https://matplotlib.org/) 和 [Plotly](https://plotly.com/python/)。

视觉脚本依赖项目 `src/skinguard/phase11_data.py` 和 `phase11_fit.py`，需要本地 DDI 数据、冻结特征及五折 vision 缓存。设置 `SKINGUARD_PROJECT` 为本仓库 `project` 目录，`SKINGUARD_DDI_ROOT` 为 DDI 数据目录，然后执行 `python -B visual_base/scan.py`。模型版本、元数据哈希和分折规则须与代码一致；脚本生成的逐例和阈值文件应留在本地。

联合扫描需要本地 `scan_ready.csv`，包含 B、Q、V_single、cut、offset、skin_tone、y 列。设置 `SKINGUARD_JOINT_DATA` 为输入目录后执行 `python -B joint/analyze_joint_v2.py`，结果写入输入目录。

附件提供非逐例汇总、脚本和静态图。`visual_base/selection_trace.csv.gz` 与 `joint/single_fair*_coarse.csv` 记录网格扫描，`metrics.csv`、`paired.csv` 和 `qualified_summary.csv` 记录汇总结果。病例数据、医学图像、逐例预测、模型缓存和密钥不在附件中。
