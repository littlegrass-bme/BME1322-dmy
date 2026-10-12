# Assignment 2 冻结技术方案与 Luna 实现任务

版本：v1.1；制定日期：2026-10-12。项目根目录：`F:\大学\大三上\人工智能\hw2`。
当前阶段只生成方案，不编写模型代码。作业截止日期为2026-10-25；课程未给出具体截止时刻。

## 1. 目标与范围

以自行实现的Bernoulli/Categorical像素Naive Bayes建立基准，以Small Bayesian Network作为研究模型。通过同特征NB与BN分离特征贡献和结构贡献。优先完成数据pipeline、像素NB、特征提取、BN和evaluation，随后完成课程必需图表与报告；UI为可选阶段。

设计依据为本目录`assignment_2.md`、`assignment2-data/README.md`、`assignment2-data/mnist/manifest.json`和`mnist_loader.py`。数据四个gzip文件的shape、像素范围和SHA-256已核验。当前尚无模型实现及训练结果。

## 2. 不可变课程契约

- `assignment2/naive_bayes.py`必须提供`NaiveBayesClassifier`；`assignment2/bayes_net.py`必须提供`BayesNetClassifier`和`extract_features(X)`。
- 两个公共类保持`__init__(self, alpha: float = 1.0)`、`fit(self, X, y)`、`predict(self, X)`；fit返回self，predict返回(n,)标签。
- 模型输入均为原始0–255像素的(n,784)矩阵，y为(n,)的0–9标签；模型内部完成处理。extract_features返回(n,k)离散矩阵。
- NB的先验、似然、平滑与预测自行实现，使用对数概率。
- BN为类别根节点加6–12个有语义的特征，每个2–5个状态；至少2条特征间边；每特征总父节点数至多2；所有CPT平滑，使用对数联合概率。
- 禁止现成NB/BN、sklearn.naive_bayes、pgmpy、bnlearn、自动结构学习和隐藏变量。不融合像素NB评分进课程BN。
- 完整10,000张test分别评估两个课程模型，记录Accuracy、Macro Precision、Macro Recall、Macro F1、10×10 Confusion Matrix。
- 报告需说明特征、离散化、DAG及每条边、CPT和平滑，并展示至少3张误分类图。原始MNIST不提交课程仓库，外部引用注明来源。
- 课程没有准确率下限、数值评分权重或UI加分承诺。

## 3. 冻结技术设计

### 3.1 数据与baseline

仅使用课程MNIST：60,000 train、10,000 test。用课程loader，不修改原loader；进入模型前展平。seed=2026，按类别分层划分50,000 fit/10,000 validation。各类validation配额用最大余数法，合计精确10,000。划分索引与数据hash可复现保存。

主NaiveBayesClassifier固定Bernoulli：pixel>128，10类先验与前景/背景条件概率均做Laplace平滑，alpha=1.0。额外CategoricalNaiveBayesClassifier用于像素对照，灰度四档为0、1–63、64–159、160–255。两个变体都自行实现，预测累计log概率。可选predict_proba返回归一化(n,10)，列按0–9排序。

核心实验不做网格搜索，不加入额外数据或数据增强。官方test不参与特征、阈值、结构或参数选择。方案冻结后用全部60,000训练图重估概率参数，再进行最终测试批次。

### 3.2 特征取舍与统一定义

冻结10个特征，顺序为A,V,L,K,Ru,Rl,H,C,E,J。移除原候选D（斜向指标）和S（反射相似度），其增量价值尚未验证，首轮优先控制范围。保留Ru/Rl，因为它们刻画局部穿越结构，与灰度质量分布不同。

统一生成B=(pixel>64)，按8连通前景过滤面积<3像素的孤立域，得到结构mask。仅摘要特征使用该mask；像素NB输入不受此过滤影响。采用mask的bbox与masked灰度质量I×B。不开闭运算、不去斜、不resize、不剪枝、不仅保留最大域。连续量统一searchsorted(side=right)分箱。

| 索引 | 特征 | 测量定义 | 分箱/编码 | 状态数 |
|---|---|---|---|---:|
| 0 | A 宽高比 | bbox宽/高 | 切点0.45,0.65,0.85 | 4 |
| 1 | V 上下质量差 | (上1/3质量−下1/3质量)/总质量 | 切点−0.15,0,0.15 | 4 |
| 2 | L 左右质量差 | (左半质量−右半质量)/总质量 | 切点−0.15,0,0.15 | 4 |
| 3 | K 中带质量比 | 中1/3质量/总质量 | 切点0.25,0.40,0.55 | 4 |
| 4 | Ru 上部穿越数 | bbox高度30%位置及相邻行的foreground连续段数中位数 | 0,1,2,≥3 | 4 |
| 5 | Rl 下部穿越数 | bbox高度70%位置及相邻行，同上 | 0,1,2,≥3 | 4 |
| 6 | H 孔洞模式 | 有效孔洞数，单孔时加其垂直位置 | 0无孔；1上；2中；3下；4至少两孔 | 5 |
| 7 | C 连通域数 | 结构mask的8连通域数 | 0,1,2,≥3 | 4 |
| 8 | E 骨架端点数 | 8邻域degree=1的骨架像素数 | 0,1,2,3,≥4 | 5 |
| 9 | J 骨架分支数 | 合并邻接branch候选后的区域数 | 0,1,2,≥3 | 4 |

分区按bbox内像素中心的相对坐标：上u<1/3，中1/3≤u<2/3，下u≥2/3；左u<1/2，右u≥1/2。Ru/Rl中心行取floor(r×(h−1))，相邻±1行clip至边界，三行中位数为整数。

孔洞采用互补4连通背景，外补一圈0，排除与外界连通的背景域，仅计面积≥2像素的孔洞。单孔质心按相同bbox相对坐标分上/中/下。

骨架使用scikit-image skeletonize(method='zhang')。branch候选采用顺时针8邻居环crossing number：相邻二值差绝对值之和的一半（首尾相连），CN≥3；对候选像素按8连通合并后计数。该定义用于避免把邻接分支像素重复计数。

空白结构mask的连续测量A,V,L,K与计数均为0，离散向量固定[0,2,2,0,0,0,0,0,0,0]。空batch返回(0,10)。extract_features输出uint8，不依赖fit、标签、输入batch统计或可变全局分箱。

不加入Euler数、多套对称性、边缘图统计、骨架长度或闭运算双版本特征。对6/9变化、未闭合8、断笔、带横线7通过类别概率和组合特征学习，不硬编码识别规则。

### 3.3 冻结DAG与概率模型

类别Y为根并指向全部10特征。额外仅保留C→E和H→J：前者表达笔画断裂与端点数量的关联，后者表达闭环与骨架交汇结构的关联。这些是统计建模假设，不是因果保证。

删除A→K、D→S、V→H、Ru→Rl及其他未确认的依赖；不使用自动建图或结构搜索。

图共11节点、12条边，最大总父节点数2。基数[4,4,4,4,4,4,5,4,5,4]；feature parent map为7→8和6→9。总CPT为740格、569自由参数。各CPT使用alpha=1.0的Laplace平滑，预测为log P(Y)+各feature log CPT之和。

bayes_net.py包含自实现私有_DiscreteCPTModel，供BN与同特征NB共享计数、平滑及评分逻辑；固定parent map为空时为诊断NB，指定两条feature parent时为课程BN。该引擎不学习结构。公共BayesNetClassifier仍只接收原始(n,784)并内部调用extract_features。

两个课程模型文件自包含：概率逻辑和feature函数在各自文件内，不依赖其他项目模型模块或外部配置文件，支持助教按绝对文件路径加载。第三方基础计算/图像处理包在requirements注明。

## 4. 核心实验：仅六个配置

所有配置alpha=1.0，使用同一划分及固定提取器。S=前6个空间布局feature；T=H,C；Sk=E,J（骨架组，与中带变量K区分）。

| ID | 模型 | 输入 | 目的 |
|---|---|---|---|
| P-B | Bernoulli像素NB | 784二值像素 | 固定基准 |
| P-C | Categorical像素NB | 784四档灰度像素 | 灰度贡献 |
| F-S | 同特征NB | 6个空间布局feature | 摘要信息基准 |
| F-ST | 同特征NB | 空间+拓扑，共8feature | 拓扑贡献 |
| F-STSk | 同特征NB | 全部10feature | 骨架贡献 |
| BN-STSk | 手工BN | 同一全部10feature | 结构贡献 |

F-S→F-ST→F-STSk检验feature贡献；F-STSk→BN-STSk检验结构贡献。诊断NB不替代课程像素NB。首轮不加逐边、全部组合、形态学、重复seed、外部数据等扩展实验；若出现可定位问题，由root决定一个针对性复核，不由worker自动扩展。

每行结果记录Accuracy、Macro Precision、Macro Recall、Macro F1、Confusion Matrix；另保存每类指标、seed、配置、数据/feature版本和耗时。CM行是真值、列是预测，labels固定0–9；zero division定义0。分析改善/恶化的数字对及两模型不同错误，不能只选BN成功例子。最终测试结果不反向调方案，不预先承诺BN高于像素NB。

## 5. 模块与文件结构

冻结逻辑模块：数据、像素NB、摘要feature、CPT/BN、指标/实验入口、报告图表。feature与BN在bayes_net.py内分阶段交接，避免课程直接加载时额外项目导入依赖。

预期源码目录为`F:\大学\大三上\人工智能\hw2\assignment2`：

    assignment2/
      naive_bayes.py
      bayes_net.py
      data_pipeline.py
      evaluation.py
      experiments.py
      main.py
      requirements.txt
      report.md
      tests/
        test_data_pipeline.py
        test_naive_bayes.py
        test_features.py
        test_bayes_net.py
        test_evaluation.py
      figures/
      runs/                 # 本地索引、缓存、结果，不提交
      ui.py                 # 可选，核心验收后才安排

原始assignment2-data保持原位置，不移动、不改动。课程必要文件名称与assignment2/结构必须满足。按用户指示，.gitignore和目录整理交给Luna在后续打包阶段完成，当前不创建。实际Git根目录由后续整理任务核实；规则排除原始MNIST、缓存、临时文件，保留报告和必要figures。

## 6. Luna worker任务契约

worker统一使用gpt-6-luna，按用户明确要求使用max推理；预设luna_worker.toml的模型一致，文件默认medium未被改动。每个任务使用独立上下文，复制课程契约、冻结spec、输入输出和验收标准。worker只能工程实现；不改变模型、feature、DAG、阈值、实验或数据来源；问题回报root。不同worker不得并发编辑同一文件。

### T1 数据pipeline — data_interface_luna

输入：课程loader、manifest、四个MNIST文件和第3.1节划分规则。
输出：data_pipeline.py、数据tests，运行时保存索引/metadata。
验收：真实shape/dtype/标签范围正确；50k/10k精确分层；索引无交集/遗漏且可复现；raw图像不被误归一化；test不参与选择；路径不依赖cwd；导入无训练/落盘。

### T2 像素NB — pdf_requirements_luna

输入：原始(n,784)、标签及第3.1节两种编码；alpha=1.0。
输出：naive_bayes.py、NB tests。
验收：公共协议严格保持；手算toy prior/likelihood/log评分正确；Bernoulli包含背景概率；概率有限且行和1；784维无下溢；predict按batch切分结果不变；fit返回self，fit空batch报错、predict空batch返回空标签；直接加载无副作用。

### T3 特征提取 — primary_sources_luna

输入：原始(n,784)和第3.2节完整固定spec。
输出：bayes_net.py中的extract_features及常量/内部辅助函数、feature tests。
验收：(n,10) uint8且状态范围正确；单张/整批/换序一致；单环/双环、孔位置、断裂、线/T/X骨架、空白/空batchfixtures符合定义；没有batch分箱、标签依赖和未规定形态学；记录提取耗时。完成后交接bayes_net.py并停止编辑该文件。

### T4 BN与诊断引擎 — pdf_requirements_luna

前置：T3验收且文件所有权正式交接。
交接以root明确消息为准：T3特征验收完成，bayes_net.py写权限由primary_sources_luna转交pdf_requirements_luna；原worker停止写该文件，收到该信号后T4才开始。
输入：已交付extract_features、固定基数和第3.3节parent map。
输出：同一bayes_net.py中的BayesNetClassifier、_DiscreteCPTModel及BN tests。
验收：协议与feature不变；11节点/两条feature边/父数≤2；CPT740格，每条件行归一化且正；手算parent-context计数和joint评分正确；未见parent context仍有限；诊断NB与BN仅parent map不同；T3 tests继续通过。

### T5 evaluation与runner — data_interface_luna

前置：T1–T4可集成。
输入：模型、固定extractor与第4节六实验。
输出：evaluation.py、experiments.py、main.py、评估tests、真实JSON/CSV结果。
验收：手算toy CM指标正确；六配置同split/alpha，test无泄漏；CLI默认validation，final-test显式阶段；缓存核对数据hash和feature版本；记录五指标与完整配置；无自动结构/参数网格或GUI；结果可复现。

### T6 必需图表与报告 — primary_sources_luna

前置：T5真实结果齐全，T3文件已交接。
输入：结果文件、固定DAG、错误索引与原图。
输出：figures/与report.md；最低包含课程模型CM、DAG、至少3个误分类图，补充少量pixel likelihood与feature distribution。
验收：数字来自真实结果；图轴/标签完整；报告解释各feature/edge/CPT/smoothing与错误；同时呈现改进和恶化；不根据test改算法。root审核研究结论。

### T7 目录与.gitignore整理 — data_interface_luna

后续打包阶段执行。
输入：作业提交要求、已验收文件和实际Git根。
输出：按assignment2/规范整理的交付目录、适当位置的.gitignore及requirements.txt。
验收：必需文件存在且可从新cwd加载；raw MNIST、runs缓存和临时文件不入Git；报告/必要figures保留；不误删用户文件、不改算法；本阶段不push。

### T8 Tkinter UI — primary_sources_luna，可选

只在核心模型、实验与报告验收后另行安排。
输入：已验收NB/BN、训练一致的输入处理、特征解释数据。
输出：ui.py。
验收：绘图→保持比例缩放/居中→输入预览→两模型预测和分布；空白检测；导入课程模型不触发GUI。当前不执行。

## 7. 调度与总验收

首批T1/T2/T3可并行，彼此不写同文件。T3交接后启动T4；T1–T4完成后T5；真实结果后T6；最后T7。T8不阻塞课程交付。

root负责设计冻结、跨模块集成、验收和研究结论；worker负责规定范围内的工程实现。预计核心实现、实验和报告需3–5个工作日，环境/特征细节预留1–2日；UI再需约0.5–1日。性能不预设百分比，验收以课程合规、概率正确、稳定复现、消融能解释贡献为准。

当前交付仍仅本方案文档；T1–T8的Python实现尚未启动。