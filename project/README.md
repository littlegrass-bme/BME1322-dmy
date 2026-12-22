# SkinGuard：跨肤色皮肤病变初筛与分轮复核

SkinGuard 由戴梦瑶和姚侍成为 BME1322 人工智能课程开发。系统按确定性规则组织初评、补查和人工交接。

## 文件

- [proposal.md](proposal.md)：立项方案；其中架构图是立项阶段方案。
- [report.md](report.md)：最终报告、实验与参考文献。
- [data.md](data.md)：数据来源、使用条件及知识卡取用规则。
- [ai-usage.md](ai-usage.md)：AI 使用及核查纠错记录。
- `figures/` 和 `results/`：报告图表、汇总结果及部分分析脚本。
- `src/`：系统代码、知识库、脚本、依赖和测试。

## 环境与复现

在 `project/` 下安装依赖：

```powershell
pip install -r src/requirements.txt
pip install pandas
$env:PYTHONPATH = "src"
pytest src/tests -q --basetemp=.runtime\pytest_tmp
```

部分测试依赖本地影像和未公开的特征缓存。DDI 五折及内部划分使用 `src/skinguard/phase11_data.py` 中的种子 42。[主分析](results/workflow_comparison.csv)统一按原概率达到 50% 判恶性，初评和两轮补查均以 35% 至 65% 为灰区（含两端）。[开发集 Spec80 对照](results/single_full/spec80_supplement.csv)单独汇报。[选权和消融说明](results/visual_ablation/README.md)提供依赖及命令。全量配对评估见报告附录 D 和[五折汇总](results/single_full/metrics.csv)。

访问 DDI 和 PAD-UFES-20 的方式见 [data.md](data.md)。原始病例图像及模型权重不在本项目目录中。

[工作台服务](src/film6/station6.py)演示初评、补查和签核，依赖本地封存的模型特征、判读回执及影像。工作台的演示快照与报告的三模块离线评估分开保存，报告数值以五折汇总为准。安装依赖后可单独重绘报告图表，无需访问病例照片。

```powershell
python -B src/film6/plot_report_figures.py
python -B results/visual_ablation/figures/plot_subgroup_stages.py
python -B results/visual_ablation/figures/plot_weights.py
```
