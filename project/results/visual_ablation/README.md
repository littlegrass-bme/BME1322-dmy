# SkinGuard 视觉与知识卡权重实验

此目录提供两项探索实验的代码、非逐例汇总表及静态图。`visual_base/` 是 651 例视觉五折扫描，`joint/` 是 60 例单图、五图知识卡与基线联合扫描；各自报告说明实验口径和局限。`figures/` 存放静态图与绘图脚本。

不包含病例数据、医学图像、逐例预测、模型缓存、密钥和私有路径。公开表是群体聚合结果；权重选择与评估的设计不能代替独立外部验证。

## 环境和复现

Python 3.9+，依赖 numpy、pandas、scipy、scikit-learn；绘图另需 matplotlib 和 plotly；绘图脚本运行时还会在本地生成交互 HTML 和预览图。视觉脚本依赖项目 `src/skinguard/phase11_data.py`、`phase11_fit.py` 及其依赖，需自行提供合法的 DDI 数据、冻结特征和五折 vision 缓存。设置 `SKINGUARD_PROJECT` 为本仓库 `project` 目录，`SKINGUARD_DDI_ROOT` 为本地 DDI 数据目录。原模型版本、元数据哈希和分折规则须与代码一致。执行 `python -B visual_base/scan.py`；脚本会在本地生成逐例与阈值文件，切勿提交这些文件。

联合扫描需要自行准备未公开的 `scan_ready.csv`，包括 B、Q、V_single、V_five、cut、offset、skin_tone、y 列；设置 `SKINGUARD_JOINT_DATA` 为该文件所在目录，执行 `python -B joint/analyze_joint_v2.py`。该脚本会在输入目录生成扫描输出。缺少私有数据和缓存时不能复现实验，但聚合表可独立供绘图与核对。

仓库内 `visual_base/selection_trace.csv.gz` 及 `joint/*_coarse.csv` 是绘图所需的权重网格汇总；`metrics.csv`、`paired.csv`、`qualified_summary.csv` 是汇总结果。报告中关于 E 集的比较属于描述性评估，不能按 E 挑选权重。

60 例知识卡联合扫描使用M2 基座，651 例实验使用独立的视觉基座，两者不能混为同一基座的结果。B/Q/V = 82.5%/2.5%/15% 是探索候选，并非最终确定参数。


