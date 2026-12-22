# 视觉与知识卡权重实验

报告按三模块固定融合评估 651 例。`auc_fixed` 为视觉分 36.5%、近邻分 14.5%、图文分 49%，`fair=1` 开启初评分组校准。`visual_base/` 记录视觉分内部的调权扫描。

视觉实验在每折 F 集的内层折外预测上，以 logloss 选择融合权重。主分析按各模型校准后的原概率分类，达到 50% 判恶性。初评和两轮补查的灰区均为闭区间 [35%, 65%]。仅在 [Spec80 补充对照](../single_full/spec80_supplement.csv)中，D 集在特异度不低于 80% 的阈值中，先选择真阳性数最多者，再按真阴性数和阈值从大到小依次打破平局。E 集用于评估。

## 三模块五折扫描

报告图 4 使用[开发集网格](../single_full/development_grid.csv)。近邻分和图文分各以 0.5 个百分点改变，视觉分占余量。每种校准状态各 20,301 个组合，颜色表示五折开发集平均 AUROC。图中只标出开启 FairCal 时平均 AUROC 最高的固定配比。五折共用这一配比，开发集病例在其他折参与评估，结果属于内部分析。扫描网格的准确率、漏诊和误报均按 50% 统计。用 `python -B figures/plot_weights.py` 重绘，添加 `--interactive` 可生成本地交互图。

## 配对消融

在本目录运行以下命令，EXPERIMENT_DIR 指向授权的实验缓存目录，需有 visual.csv、scores.csv、locked.json 和 oof.csv。VISUAL_OOF 为视觉模型逐例文件，RF_OOF 为随机森林折外结果，POOL_JSON 为共同初筛名单。REPLAY_DIR 指向含 numeric.csv、calibrated.csv 和 SHA256SUMS 的补查存档。逐例输出 fixed50_oof.csv 仅写入私有实验目录。

```powershell
python -B figures/development_grid.py EXPERIMENT_DIR ../single_full/development_grid.csv
python -B figures/paired_weights.py EXPERIMENT_DIR
python -B figures/audit_rounds.py EXPERIMENT_DIR/fixed50_oof.csv REPLAY_DIR
python -B figures/compare_workflow.py --oof EXPERIMENT_DIR/fixed50_oof.csv --visual VISUAL_OOF --rf RF_OOF
python -B figures/paired_decisions.py EXPERIMENT_DIR VISUAL_OOF POOL_JSON
python -B figures/replay_cases.py RUNTIME_DIR DDI_METADATA_CSV --predictions EXPERIMENT_DIR/fixed50_oof.csv
python -B figures/plot_main.py
python -B figures/plot_subgroup_stages.py
```

[配对分析](figures/paired_weights.py)先关闭初评 FairCal，再分别移除近邻分和图文分。每组均从固定配比单独出发，保留项按原比例归一化。移除近邻分仍使用训练参照选卡。各组均按 50% 分类，复用相同的补查分数。结果包括[五折指标](../single_full/metrics.csv)、[分组明细](../single_full/module_groups.csv)和[判对数差异](../single_full/paired_weights.csv)。pred 表示全队列初评，last 表示双方共同自动结案子集，net 的方向是 compared 减 reference。原始折号从 0 起，报告和 fold_errors.csv 从 1 起。

## 补查核验

[审计脚本](figures/audit_rounds.py)验证 numeric.csv 的 SHA-256，再按 fold 和 id 核对两份存档中 651 例的 P1、P2 分数和阈值。两轮补查按各折训练集上的独立逻辑回归计分。P1 使用 Numeric_Stack、全图分类分和排除首轮四张图后的参照相似度差。P2 再加中央区域分类分、PAD 分类分和 PAD 近邻差。各轮独立估计组偏移，开发集工作点仅用于补充对照。B、Q、V 的组合决定哪些病例进入补查，补查分类器未读取初评组合分。

[每折阈值](../single_full/round_thresholds.csv)用概率表示，development_locks.csv 的 cut 也是概率，spec80_cut 单列补充工作点。主分析和补充对照均在原概率上判定灰区，auto 指 SkinGuard 的自动结案子集。[逐轮汇总](../single_full/round_metrics.csv)中 auto 始终以相同的自动结案病例为分母，entered 仅看进入该轮者，exit 仅看该轮退出者。provisional 包含待人工核查的暂定分类。每行 fn_added 和 fn_fixed 都相对上一轮计算。已结案者的判断不再更新。

## 环境与数据

Python 3.9+，依赖 [NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/)、[SciPy](https://scipy.org/) 和 [scikit-learn](https://scikit-learn.org/)；绘图需要 [Matplotlib](https://matplotlib.org/) 和 [Plotly](https://plotly.com/python/)。

视觉脚本依赖项目 `src/skinguard/phase11_data.py` 和 `phase11_fit.py`，需要本地 DDI 数据、冻结特征及五折 vision 缓存。设置 `SKINGUARD_PROJECT` 为本仓库 `project` 目录，`SKINGUARD_DDI_ROOT` 为 DDI 数据目录，然后执行 `python -B visual_base/scan.py`。模型版本、元数据哈希和分折规则须与代码一致；脚本生成的逐例和阈值文件应留在本地。

附件提供汇总、脚本和静态图。病例照片、完整逐例预测、模型缓存和密钥留在本地。
