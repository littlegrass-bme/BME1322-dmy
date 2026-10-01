# 广义五子棋 AI 作业报告

实验日期：2026-09-29。默认配置 N=15、K=5；棋盘和连珠数均由构造参数决定。

## 1. 完成内容与文件组织

```text
assignment1/
├── gomoku_ai.py           # 固定协议 AI，主体及可选搜索模块
├── gomoku_game.py         # 参数化棋局状态、胜负与和棋管理
├── main.py                # 人人、人机、机机 CLI
├── arena.py               # 课程裁判原样复制
├── random_ai.py           # 课程随机 AI 原样复制
├── requirements.txt       # 仅 Python 标准库
├── report.md              # 本报告
├── tests/
│   ├── test_gomoku.py      # 通用规则、接口、搜索及 PN 回归测试
├── experiments/
│   ├── benchmark.py        # 可复现实验，固定种子与配置开关
│   ├── experiment_suite.py # 正式三模式 N×K 实验 runner
│   └── module_ablation.py  # B0–B3 递增模块消融及定向指标
└── docs/
    ├── interface_baseline.md
    └── test_report.md
```

**课堂要求：** 固定文件名和接口、参数化 N/K、MiniMax/Negamax、Alpha-Beta、深度截断、评估函数、候选生成、限时合法落子。公开 `GomokuAI.__init__` 与 `get_move` 接口保持不变。

**已有增强：** Transposition Table（TT）、有限 Threat Extension（TE）、迭代加深、威胁排序、增量状态和双威胁评分。

**本次新增：** 可关闭的 Progressive Neighborhood（PN）。已按课程要求移除固定应答/离线开局库实现；PN 默认为关闭。

## 2. 运行方式

在本目录执行，坐标从 0 开始。需要 Python 3.9 或以上，不需要 pip 安装依赖。

```powershell
python main.py --mode pvp --board 9 --win 4
python main.py --mode pve --board 15 --win 5 --human 1 --time 5
python main.py --mode eve --board 9 --win 4 --time 0.1 --games 2
python main.py --mode eve --ai-black gomoku_ai.py --ai-white random_ai.py --games 2 --quiet
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5 --time 5 --games 2 --quiet
python -m unittest discover -s tests -p test_gomoku.py -v
python experiments/benchmark.py
```

人人模式循环读取合法空位，错误输入可以重试，输入 q 退出。人机模式由 `--human 1/2` 选择人类棋色。机机模式通过课程加载器加载任意符合接口的两份 AI，并调用课程看门狗；每局重新构造对象，多局交换先后手。棋局完成后停止调用 AI。

实验开关不改协议签名，可以在测试中使用：

```python
ai = GomokuAI(player_id, board_size, win_length)
ai.configure("baseline")      # 完整主体：无 TT、无延伸
ai.configure("tt")            # 主体 + TT
ai.configure("tt_extension")  # 主体 + TT + Threat Extension，默认
ai.configure("B0")             # 同 baseline
ai.configure("B1")             # 同 tt
ai.configure("B2")             # 同 tt_extension
ai.configure("B3")             # B2 + Progressive Neighborhood
ai.enable_progressive_neighborhood = False  # PN 可独立关闭
ai.max_depth = 4              # 可选的实验深度上限；默认上限 64
```

## 3. 冻结的统一接口

```python
class GomokuAI:
    def __init__(self, player_id, board_size, win_length): ...
    def get_move(self, board, last_opponent_move, time_limit): ...
```

`gomoku_ai.py` 只依赖标准库，可单独被助教加载。返回值是 Python `(int, int)` 元组。输入二维列表视为只读，搜索创建私有副本。`last_opponent_move` 保持接口兼容，内部不依赖其有效性，因为当前完整棋盘足够恢复状态。

原始 `assignment-1-code/arena.py` 和 `random_ai.py` 均未修改。实现目录中的副本与原始文件 SHA-256 一致。现有框架采用同进程调用，没有另外的端口、网络或 stdin/stdout 通信协议需要改动。

## 4. 主算法

主调用链：

```text
get_move
  → 建立合法兜底落点和 85% 的搜索 deadline
  → _Position：私有棋盘、K 窗口计数、威胁、邻域、位板
  → 自己一步胜 / 对手一步胜的强制处理
  → generate_candidates → order_moves → _move_features / evaluate
  → _iterative_deepening
      → _search_root
          → _alphabeta（Negamax 形式的 MiniMax + Alpha-Beta）
              → terminal / 候选 / 递归 / 深度截断 evaluate
  → 返回最后一个完整搜索层的最佳落子
```

### 4.1 参数化规则与局部候选

四个方向是横、竖和两条对角线。公开规则检测从最后落子向两侧累计，长度 `>= K` 即获胜，包括长连。搜索通过经过落点的长度 K 窗口检查同样的胜负条件。

初始化枚举所有合法长度 K 窗口，以及每个格点关联的窗口。所有边界来自 N，窗口长度来自 K。局部邻域使用 `R=min(2,K-1)`。空棋盘选择中心附近位置，偶数棋盘选择四个中心格之一。

有棋子时只展开已有子邻域的空位，普通候选按威胁排序后最多保留 `M=max(12,2*K+4)` 个。扫描棋盘以筛选局部空格不等于展开全部空位。双方所有一步胜点的并集均加入候选，且不受普通数量上限影响。

己方有即胜点时直接取胜。对手只有一个即胜点时必须占据该点；对手有两个不同即胜点且己方不能立即获胜，搜索可证明一子无法阻止两个胜点。已经必输时仍返回合法防守落子。

### 4.2 K 窗口评估

对每个长度 K 窗口统计黑白棋子数，空位数由 K 减去二者得到。双方都占据的窗口贡献 0；纯空窗口贡献 0；仅含某一方 c 子的窗口贡献：

```text
w(c) 或 -w(c)
w(c) = 100000 × 4^(-(K-c))，c>=1
```

当距 K 连越近，分值按指数增大；K-1 与 K-2 分别对应 25000 与 6250，而不是写死的“活三/活四”。使用距目标的负指数，避免直接计算巨大正指数。最终评估截断到 ±1e9；证明胜负的分值为约 ±1e12，因此任何静态分不能压过真正的胜负。

纯色 K-1 窗口只剩一个空位。维护每方的 `winning cell → 关联窗口引用数`，按不同落点统计强威胁。一个胜点额外奖励 120000；两个及以上奖励 `500000+20000*count`。重叠窗口指向同一空位只算一个胜点，而一条开放连线的两个可赢端点是两个不同胜点。

总分先表示黑方分减白方分，再按当前行棋方取符号。评估保持颜色对称，适合 Negamax。方案中略重防守的意图放在候选排序中实现，避免在递归不同视角下使用不对称的评估。

`_move_features` 临时放入双方棋子，计算新强威胁、K-2 潜力窗口与评估变化。排序优先即时胜、即时阻挡、产生强威胁、防止对方强威胁、多威胁，再看评估变化和中心距离；对方在该点的潜在改善也提高该点的防守次序。

评估、威胁和邻域增量更新，只重算经过落点的窗口；`undo` 对称恢复。检查双威胁的测试采用独立规则扫描验证效果，允许不同但同样有效的最佳落点。

### 4.3 Negamax、剪枝与终局

```text
negamax(position, depth, alpha, beta, player):
    检查时钟
    若上一落子获胜：返回 -MATE + ply
    若满盘：返回 0
    若当前方能立即获胜：返回 MATE - (ply+1)
    若对方有至少两个独立胜点：返回 -MATE + (ply+2)
    若到达截断深度且没有允许的延伸：返回 evaluate(position, player)
    生成并排序合法候选（唯一必防点可限制为一个）
    对每个候选：
        放子
        value = -negamax(child, depth-1, -beta, -alpha, other)
        finally 撤销
        更新 best 与 alpha
        若 alpha >= beta：剪枝
    返回 best
```

Negamax 与两层 Max/Min 等价，每层返回当前方视角的评分。胜分中的 ply 使更快取胜、更晚失败更优。已证明的一步胜和双胜点必输检查在静态截断前执行；这点在审查后加入了专项回归测试。

### 4.4 时间管理

每次调用先找到一个合法空位，再进行窗口初始化和搜索。`perf_counter()` 使用单调墙钟计时，deadline 为调用起点加 `0.85*time_limit`，为撤销和返回留出余量。时钟在初始化每 32 格/窗口、候选扫描、逐候选排序、每个递归节点、逐落子前检查。

深度依次为 1、2、3……。只有整个根层完成且再次通过时钟检查，才发布该层答案。内部 `SearchTimeout` 被迭代加深或 get_move 捕获；所有已放入的搜索子都经过 finally 撤销。初始化或排序未完成时使用合法兜底；新一层未完成时使用上一完整层。

预算不超过 2ms 时直接返回合法兜底，避免初始化开销。此路径优先满足合法性与时间约束，不能保证战术最优。Python 与操作系统不是硬实时环境，趋于零的预算和任意大的棋盘不能获得普适墙钟保证；当前实测覆盖 0.1ms 及以上、N 最大 25 的相关边界测试，常规协议棋盘矩阵覆盖 N=5..15 的所有合法 K。

## 5. 额外模块

### 5.1 Transposition Table

将双方棋盘编码为两个 Python 整数位板，键包含两方位板、行棋方、剩余延伸预算和根相对 ply。整数编码精确，没有概率哈希碰撞；ply 避免复用不同距离的 mate 分。条目保存深度、评分、EXACT/LOWER/UPPER 界限和最佳落点。

足够深的 EXACT 条目可直接返回；LOWER 更新 alpha，UPPER 更新 beta。新条目的类型相对于 TT 探测后实际搜索的窗口判定。TT 提示只重新排列已经保留的候选，不改变候选集合。

每次 get_move 清表，迭代加深的层之间复用；最多 50000 项。超时的未完成节点不写表，已完成子节点的条目仍有效。此表是运行时搜索缓存，不是预计算固定应答。

### 5.2 Threat Extension

深度为 0 时若存在 K-1 强威胁，且本路径还未延伸，则额外搜索一层并耗尽路径预算。不同分支可以各自延伸一次，单条路径最多一次，防止无界搜索。已可证明的即时胜或双胜点结果直接返回，不需要额外展开；主要延伸的是必须应对的单胜点。

默认启用 TT 和延伸，因为时间约束与回归测试均通过，且延伸能处理截断边界的强制应答。实验尚不能证明它普遍更强，因此保留全部开关，报告搜索开销而不夸大收益。未加入 History Ordering。

## 6. 实验结果

环境：Windows 11，Python 3.12.14，标准库；固定随机种子 20260928。完整数据见 `experiments/results.json`。随机对战与自我对战采用每步 0.05 秒，显著低于课程默认 5 秒；速度与胜率结论只适用于此实验环境和预算。

### 6.1 对随机 AI：每组先后手各 20 局

| N | K | 局数 | 胜/和/负 | 胜率 | AI 平均每步秒 | 最大每步秒 | 平均对局步数 |
|---|---|---:|---|---:|---:|---:|---:|
| 9 | 4 | 40 | 40/0/0 | 100% | 0.016908 | 0.042909 | 7.65 |
| 15 | 5 | 40 | 40/0/0 | 100% | 0.025216 | 0.042955 | 11.25 |

均使用默认 `tt_extension`。时间由课程线程看门狗外部测量，包含线程和复制开销。80 局全部正常结束，没有非法落子、异常或超时。

另外直接运行项目原始 `assignment-1-code/arena.py`，N=15、K=5、每步 5 秒，交换先后手两局对随机 AI：2:0，两局分别 13、14 步。此项是默认时限的协议冒烟测试，不作为 20 局以上统计的替代。

### 6.2 自我对战

| N | K | 局数 | 黑胜 | 白胜 | 和棋 | 平均对局步数 |
|---|---|---:|---:|---:|---:|---:|
| 9 | 4 | 6 | 6 | 0 | 0 | 11.00 |
| 15 | 5 | 6 | 4 | 2 | 0 | 40.33 |

双方使用相同默认算法，每局创建新实例。12 局无协议故障。9×9 四连下先手优势明显，不能把这个结果解读为某配置强于另一个。

### 6.3 搜索深度上限 4 的固定局面对比

使用相同盘面、相同候选上限，预算 5 秒，最大普通深度 4。下表选两组均实际完成 4 层的非速胜盘面，节点数含迭代加深所有完整层。

| N,K | 配置 | 完成深度 | 节点 | 秒 | TT 命中 | 延伸节点 |
|---|---|---:|---:|---:|---:|---:|
| 9,5 | baseline | 4 | 857 | 0.300970 | 0 | 0 |
| 9,5 | baseline + TT | 4 | 760 | 0.249790 | 38 | 0 |
| 9,5 | baseline + TT + Extension | 4 | 1174 | 0.300263 | 48 | 82 |
| 15,5 | baseline | 4 | 796 | 0.583704 | 0 | 0 |
| 15,5 | baseline + TT | 4 | 761 | 0.498886 | 35 | 0 |
| 15,5 | baseline + TT + Extension | 4 | 1027 | 0.557908 | 39 | 68 |

TT 分别减少约 11.3% 和 4.4% 的节点，并与 baseline 返回同一评分和落点。延伸增加约 37.0% 和 29.0% 的节点，反映额外战术展开；15,5 的选择由 `(6,8)` 改为 `(6,9)`。变化本身不证明更优。

原始数据还包含 5,4 与 7,4 的两个战术盘面，三配置均在第 1 层证明胜线并提前结束，因此它们不是“完成 4 层”的性能样本；没有将它们混入上表。

### 6.4 相同时间预算与配置对战

在上面两个普通盘面，每配置每盘重复 3 次，预算均为 0.1 秒：

| 配置 | 平均完成深度 | 平均节点 | 平均秒 |
|---|---:|---:|---:|
| baseline | 2.50 | 301.17 | 0.085046 |
| baseline + TT | 2.50 | 303.00 | 0.085061 |
| baseline + TT + Extension | 2.50 | 329.50 | 0.085039 |

这批浅层搜索没有 TT 命中，不能声称短预算下 TT 必然有收益。节点包含下一未完成层的部分工作，而深度只统计完整层。

9,4、每步 0.05 秒的两两配置对战，每对交换先后手共 4 局：baseline 对 TT 为 2:2，baseline 对 TT+Extension 为 2:2，TT 对 TT+Extension 为 2:2。12 局都由先手获胜，无协议故障。小样本没有证明配置胜率差异。

以上主体实验共 104 局、1194 次调用，全部正常结束。另有原始裁判默认时限测试、12×12 六连跨配置协议测试和 CLI 冒烟测试，详见 `docs/test_report.md`。

## 7. 验证与讨论

21 个 unittest 测试方法全部通过；其中参数矩阵覆盖 N=5..15、所有 3<=K<=N。独立规则 oracle 枚举各个空位验证双方一步胜点，避免测试与 AI 的窗口实现互相依赖。3×3 的完整深度 Negamax 与独立精确 MiniMax 在 30 个合法随机非终局盘面上胜和负结论一致。

其他覆盖包括四方向与长连、奇偶数中心、N=21/25、K=3/4/5/6/7/8/N、颜色对称、K-2 潜力、不同空位双威胁、输入只读、临时状态增量复算、深层超时撤销、上一完整层保留、TT 界限、TT 容量和延伸预算。工作区与最终 D 盘目录均已运行回归；也使用用户环境默认 Python 检查兼容性。

改进过程中的两个问题：一项战术测试误把一个有效落点写成唯一答案，后改为独立验证至少两个不同胜点；另外将可证明的胜负判断提前到深度截断之前，避免已知战术被静态分替代。

当前限制：普通候选的数量裁剪和最大深度上限使算法不是全棋盘精确求解；窗口估值不能完整表达远距离组合战略；短预算可能只用兜底而未完成一层；Python/OS 调度不具备硬实时保证。满盘没有任何合法落点，游戏引擎必须停止调用；若外部在满盘强行调用，返回 `(-1,-1)` 作为无着可下的哨兵，不把它当作协议内合法着法。

后续可扩大不同预算、棋盘和强对手的样本，改善更深搜索的排序与评估校准。当前优先保持接口、时限、落子合法性和可解释性。

## 8. 资料与实现来源

- 本项目作业文件 `Gomoku Game (Assignment - 1).pdf`：规则、协议、算法及报告要求。
- 本项目已有 `广义五子棋AI实现方案.md`：分阶段设计、广义窗口与优化方向。
- 课程提供的 `arena.py`、`random_ai.py`：裁判与随机基线，按原样保留。

新增算法代码依据以上要求与方案编写，开发与审查使用 Codex 辅助；未检索或复制 GitHub、博客、开源五子棋项目或网络现成算法代码。


## 9. GUI 与批量胜率矩阵扩展（2026-09-28）

本次在 `D:\大三上\人工智能\BME1322-dmy\assignment1` 的现有实现上扩展，先完整阅读 AI、棋局、CLI、随机 AI、裁判、实验脚本、已有结果和报告。保留前文历史实验；本节只记录这次实际运行的新验证。没有重写核心 AI，`gomoku_ai.py`、`gomoku_game.py`、`arena.py`、`random_ai.py`、原有 `experiments/benchmark.py` 和 `results.json` 保持原内容。

### 9.1 新增文件与 GUI 启动

- `gui.py`：可选 Tkinter 界面，依赖缺失或 Tk 窗口创建失败时提示继续使用 CLI。
- `gui_controller.py`：与控件无关的轮次、计时、后台任务及播放控制。
- `experiments/batch_benchmark.py`：复用原实验模块的批量矩阵实验。
- `tests/test_gomoku.py`：补回当前仓库中缺失、但旧报告曾提到的核心测试，并补充两方最近落子独立性。
- `tests/test_gui_controller.py`、`tests/test_batch_benchmark.py`：调度与实验输出回归测试。
- `main.py` 只增加可选 `--gui` 路径；原 CLI 参数与三种模式仍可使用。

```powershell
cd 'D:\大三上\人工智能\BME1322-dmy\assignment1'
python gui.py
# 也可以通过原入口启动
python main.py --gui
```

开局手动设置 N、K，必须为整数且满足 `3 <= K <= N`。双方独立选择 Human、Random、Baseline、Baseline+TT、Baseline+TT+Threat Extension。机器选择直接调用现有 `GomokuAI.configure` 的 `baseline`、`tt`、`tt_extension`；Random 直接调用现有随机类，不维护第二套搜索算法。

人类点击空交叉点落子，每步 15 秒；机器每步 5 秒。界面显示双方配置、当前方、对战模式、播放模式、剩余时间、两方最近落子耗时及胜负原因。黑方最近一步使用橙色圆环，白方使用蓝色菱形；分别取棋局的 `last_moves[1]`、`last_moves[2]`，某一方再次落子只移动该方标记，最多保留两个标记。

### 9.2 播放模式与后台任务

只有双方均为机器时，播放控制影响展示；人机与人人直接显示正常落子。对局过程中可随时切换，不重启棋局或重建当前搜索。

| 模式 | 行为 |
|---|---|
| Real-time | 计算完成后在下一次 UI 更新立即显示，不增加人为等待 |
| Step | 第一着自动展示；后续着计算完成后暂存，按 Enter 或“下一步”显示；一次操作只允许一着 |
| Watch | 思考耗时至少 2 秒则不额外延迟；小于 2 秒的快着，确保与上一着的实际显示至少相隔 2 秒 |

AI 在 daemon 后台线程中运行，线程只接触私有棋盘与结果队列。构造 AI 后用 `deadline - perf_counter()` 算剩余时间，并传入原 `get_move`，因此初始化开销也占用本轮 5 秒。界面通过 `after()` 轮询，所有 Tk 控件操作均在主线程执行。

结果带真实完成时戳：晚于 deadline 则超时判负；按时完成但 UI 轮询稍晚不会误判。Step 或 Watch 的展示等待不占用已经完成的思考预算，也不会产生第二次落子。非法着法、AI 异常或任务启动失败均结束对局并显示原因。

关闭或重开时发送取消 Event；GUI 专用子类仅在原 AI 的 `_check_time` 检查点增加取消判断，仍复用原搜索。旧任务绑定自己的队列，新对局不会读取旧结果。关闭时取消 `after`，不在 Tk 主线程阻塞 join。真实搜索取消测试确认线程会退出。

响应性测试发现无条件 Tk 文本更新和整盘重绘开销过大，已改为显示值变化才写控件、格线只在尺寸/N变化时重建、普通落子增量绘制棋子和标记。优化后的真实 AI 搜索期间，700ms 的主线程心跳观察获得 7 次回调，窗口关闭后搜索线程退出。该测量是当前环境的响应性冒烟，不是硬实时指标。

### 9.3 批量 benchmark 命令与格式

以下是旧版 `experiments/batch_benchmark.py` 的历史 diagnostic 默认值：每个有效 `(N,K,算法配置)` 40 局，N 为 5、7、9、12、15，K 为 3、4、5、6、7，每步 5 秒。当前三模式正式实验使用 `experiments/experiment_suite.py`，默认 K 范围已扩为 3..15，并按 15×15 最高配置优先执行。

```powershell
python experiments/batch_benchmark.py
```

默认全网格包含 69 个有效组合，共 2760 局，可能运行较久；本次没有运行这份完整的 5 秒全网格实验。

小规模检查或定制选择：

```powershell
python experiments/batch_benchmark.py --boards 5 7 --wins 3 4 6 --games 2 --time 0.03 --output-dir experiments/batch_smoke
python experiments/batch_benchmark.py --boards 5 --wins 3 4 6 --games 40 --time 0.05 --output-dir experiments/batch_sample
python experiments/batch_benchmark.py --boards 5 7 --wins 3 6 --configs tt_extension --games 2 --time 0.03 --heatmap --output-dir experiments/plot_smoke
```

参数 `--games` 必须为正偶数；`--configs` 可选 baseline、tt、tt_extension；N 的批量范围限定在老师给出的 5..15，K 至少 3。时间和随机种子可配置。

每完成一个组合，保存 `summary.csv`、`summary.json`、`win_rate_matrix.md`。CSV 包含 config、N、K、W、D、L、win_rate、avg_move_time、max_move_time，以及实际局数和时限。胜率定义为 `W/总局数`，和棋不计半胜；时间以秒记录，仅统计当前待评估 AI 的调用，包含裁判线程开销。JSON 还包含每局种子、先后手、胜方、故障和时间统计。

Markdown 按每种配置生成行 N、列 K 的百分比矩阵，并写明实际样本数与时间预算；K>N 为 `—`，尚未完整运行的有效项为 `未运行`。实验不写出未运行的胜率。故障局计入 W/D/L，记录原因，最终返回非零退出码。

`--heatmap` 才尝试导入 Matplotlib/NumPy，使用 Agg 后端。导入或绘图失败只跳过 PNG，表格和实验结果仍保存；无需增加 GUI 的第三方必需依赖。

### 9.4 本次实际实验

三配置、多组 N/K 的 smoke 共 30 局：N=5/7，K=3/4/6，仅有效组合，每组配置 2 局，0.03 秒。全部正常结束，无超时、非法落子、异常。

另在 D 盘项目直接运行 N=5、K=3/4 的三配置实验，每组 40 局、先后手各 20 局，预算 0.05 秒，共 240 局，协议故障 0。实际汇总：

| 配置 | N | K | W | D | L | 胜率 | 平均 AI 每步秒 | 最大 AI 每步秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 5 | 3 | 40 | 0 | 0 | 100.0% | 0.003786 | 0.042748 |
| tt | 5 | 3 | 39 | 0 | 1 | 97.5% | 0.003612 | 0.042691 |
| tt_extension | 5 | 3 | 40 | 0 | 0 | 100.0% | 0.002185 | 0.042721 |
| baseline | 5 | 4 | 40 | 0 | 0 | 100.0% | 0.018640 | 0.042853 |
| tt | 5 | 4 | 40 | 0 | 0 | 100.0% | 0.018176 | 0.042834 |
| tt_extension | 5 | 4 | 40 | 0 | 0 | 100.0% | 0.019221 | 0.042982 |

以下矩阵来自同一 40 局样本；K=6 对 N=5 无效，没有运行：

**baseline**

| N \ K | 3 | 4 | 6 |
|---|---:|---:|---:|
| 5 | 100.0% | 100.0% | — |

**baseline + TT**

| N \ K | 3 | 4 | 6 |
|---|---:|---:|---:|
| 5 | 97.5% | 100.0% | — |

**baseline + TT + Threat Extension**

| N \ K | 3 | 4 | 6 |
|---|---:|---:|---:|
| 5 | 100.0% | 100.0% | — |

原始文件位于 `experiments/batch_sample/`；2 局 smoke 矩阵位于 `experiments/batch_smoke/`，没有混入 40 局样本。另有 6 局可选绘图 smoke，已生成并查看 `experiments/plot_smoke/tt_extension_win_rate_heatmap.png`。以上新批量运行共 276 局，均无协议故障；一次正常失败的棋局保留为 TT 配置的 L=1。

短预算、小棋盘和随机对手的结果不能证明面对强 AI 的胜率，也不能从这组结果推断模块普遍更强。未运行组合、默认 5 秒的完整矩阵都未填写数据。

### 9.5 实际测试与范围

```powershell
python -B -X utf8 -m unittest discover -s tests -p 'test_*.py' -v
python gui.py --smoke-test
```

63 项回归测试已通过：28 项核心规则/搜索回归、16 项 GUI controller/worker、6 项批量 runner、5 项正式实验 suite、8 项开局库回归。覆盖不同 N/K、合法落子、固定接口、输入只读、超短时限、PN 邻域/强制战术/旧行为兼容、模块独立开关，以及 D4 八变换、逆变换、执棋方与颜色归一化、压缩读写、命中和 miss fallback。

真实 Tk 隐藏窗口 smoke 使用 `after` 与后台线程，完成一局 Random 对战，实际经历 Step 暂停、Watch 至少 2 秒间隔、Real-time 继续，并验证黑白各一个标记及关闭。没有使用自动鼠标点击测试。另在真实 15×15 AI 搜索过程中检查了窗口响应与关闭取消。

模拟缺少 Tkinter 时 GUI 提示不可用，但原 `gomoku_ai.py` 仍成功导入并返回合法落子；模拟缺少 Matplotlib 时 CSV/JSON/Markdown 仍正常生成。真实绘图 smoke 也完成。原 CLI 的机机模式仍可正常运行。

当前限制：Python/Tk 与后台搜索会争用 CPU，显示和超时回调可能受操作系统调度延迟影响；不是硬实时 GUI。取消依赖现有 AI 的检查点，daemon 线程不能强制中断任意不合作的外部代码；本 GUI 只提供已知的内部 AI 和 Random，并已验证取消。完整默认批量网格未运行，只报告上述实际样本。


### 9.6 三模式实验矩阵与本轮实测

本实验的“最高难度”同时取预定义范围内最大的棋盘和最大的合法连线长度：**N=15、K=15**。正式 runner 默认 N 为 5、7、9、12、15，K 为 3..15；因此排序后首先测试 15×15。只有某模式对 Random 完成 100 局且结果严格为 `100胜/0和/0负`，才跳过该模式其余较低配置。跳过格显示 `SKIP*`，JSON 记录 `status="skipped_after_hardest_100pct"`，不会填造胜率。此剪枝仅用于 Random 对战。Random 每局使用可复现的独立 seed，每个配置 100 局时 AI 执黑、执白各 50 局。

三种模式分别生成 N×K 纯百分比矩阵；明细 CSV 和 JSON 保留 W/D/L、胜率、均值/最大落子时间、搜索深度、节点数和总步数。模式互战每个 `(N,K)` 配置独立运行有方向的六局：三种模式分别执黑对另外两种模式执白，交换黑白座次也作为另一局记录。之前的 15×7 smoke 数据仍保存在 `experiments/board15_k7_smoke/`，它是次级配置，不再称为最高配置。

本轮实际结果均为短时限 smoke，正式 100 局网格尚未运行：

| 测试 | 实际结果 | 协议故障 |
|---|---|---:|
| `N=5,K=3`，三种模式各对 Random 4 局 | 每模式 4胜/0和/0负；黑白各执先 2 局 | 0 |
| `N=5,K=3`，有方向模式互战 | 6 局均完成，结果均为 Black win | 0 |
| 最高配置 `N=15,K=15`，三种模式各对 Random 10 局 | Baseline 10/0/0；TT 9/1/0；TT+Extension 0/10/0（W/D/L） | 0 |
| `N=15,K=15`，有方向模式互战 | 6 局均为和棋，每局填满 225 格 | 0 |

15×15 smoke 使用每步 `0.05s`，平均深度约 1.17 至 1.86 层，只验证运行、超时和输出路径，不能代表正式搜索强度。实测性能如下：

| 配置 | 平均每步秒 | 最大每步秒 | 平均深度 | 平均节点 | 总步数 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.039432 | 0.043174 | 1.171 | 168.554 | 381 |
| TT | 0.040196 | 0.045103 | 1.422 | 227.830 | 573 |
| TT+Extension | 0.041385 | 0.043170 | 1.862 | 339.338 | 2250 |

所有 15×15 互战都走到满盘；互战逐局 seed、落子序列和黑白两方耗时/搜索数据保存在 `experiments/board15_k15_smoke/results.json`。本轮 15×15 Random 明细和矩阵也保存在同目录。

可继续改进的方向：

1. 按默认 `5s` 时限运行正式 100 局矩阵；当前 50ms smoke 不能比较正式搜索强度。
2. 为长时间网格增加逐配置 checkpoint 和断点续跑，避免中断后丢失已完成组。
3. 对胜率附加置信区间，并在更强对手或不同随机策略下复测；100 局 100% 仍有抽样不确定性。
4. 在互战 Markdown 表中补充黑白双方平均耗时、深度和节点的紧凑摘要；JSON 已保留逐局与逐着数据。

正式 Random 矩阵命令（默认 K=3..15，默认每配置100局、每色50局）：

```powershell
python experiments/experiment_suite.py random --games 100 --time-limit 5 --seed 20260928 --output-dir experiments/experiment_results
```

指定一个配置运行六局有方向模式互战，例如最高配置 15×15：

```powershell
python experiments/experiment_suite.py head-to-head --board 15 --win 15 --time-limit 5 --seed 20260928 --output-dir experiments/experiment_results
```

### 9.7 15×15/K=15 异常核查与新增模块 smoke

先核查了已有 `experiments/board15_k15_smoke/results.json`。K=N=15 时，胜利窗口共有 32 个（15 横、15 竖、2 条长对角线）；没有发现窗口生成、即时胜/挡、协议非法着法或异常退出的实现 bug。原数据中 Baseline 为 10胜/0和/0负，TT 为9胜/1和/0负，TT+Extension 为0胜/10和/0负；因此 Extension 的“0胜”全部是和棋，不能描述成10败。该轮每步预算仅0.05秒，实际内部搜索预算约0.0425秒。TT+Extension 平均完成深度1.862、339节点，1125次调用中1085次未能完成下一迭代层；Baseline 平均深度1.171、169节点。这支持“有限预算下 TE 增加搜索工作，且 K=N 更容易进入满盘平局”的解释，但10局 smoke 不能证明战略原因，也不足以评价正式强度。保留原结果，没有按结果改算法或数据。

当前配置链为 B0（Baseline）→B1（+TT）→B2（+Threat Extension）→B3（+Progressive Neighborhood）。TT、TE、PN 可独立关闭；`configure("B0"…"B3")` 提供递增消融组。老师要求的公开构造器和 `get_move` 签名没有改变。课程 AI 不含固定应答，也不调用外部五子棋引擎。

PN 固定 R1/R2 的 Chebyshev 邻域分别为1/2。Tier0 保留立即胜、必须挡和形成 K−1 单空威胁的着法，不受普通候选上限影响；Tier1 为 R1；Tier2 为 R2−R1。每层迭代加深开始时，剩余预算至少20ms则评估并纳入常规 R2 候选；预算较紧时，仍将按距离/中心快速排序的前2个外圈候选放进浅层，避免第一圈单独搜索至深层。默认 PN 关闭。

使用本次实验脚本运行递增消融（输出 JSON 与 Markdown）：

```powershell
python experiments/module_ablation.py --boards 5 15 --wins 3 5 --games 2 --time-limit 0.05 --seed 20260929 --output experiments/ablation_smoke/results.json
```

本次重新生成 B0–B3 的 5×5/K=3 smoke，每模式 2 局、每步 0.03 秒，共8局，失败0；各模式均取得2胜。样本仅验证移除后的实验链路可运行，不代表正式棋力。此前带固定应答模块统计的消融 summary/result 已从工作树删除并由该 smoke 覆盖。

PN 定向局面中 baseline 候选数为12，PN浅层为18（Tier0/1/2=8/8/2），两者本次返回同一着法，深度均为1。TE horizon 测试触发一次延伸，延伸值与静态估值不同。固定深度 TT 测试中冷启动 B0/B1 都是329节点且得分相同；同一 B1 局面重搜为1节点、命中1次缓存，说明此固定局面只观察到复用收益，没有观察到冷启动剪枝收益。

本轮未运行 B0–B3 正式胜率实验，也未运行正式三配置 N×K 的100局网格或正式 15×15/K=15 每模式100局。旧 15×15/K=15 数据继续仅作为 smoke。完整测试命令：

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```

仓库中各批次的实际 Random、互战和消融 smoke 成绩按局数及时限分组汇总在 [`experiments/score_summary.md`](experiments/score_summary.md)；不同样本量未合并成正式矩阵。

### 9.8 搜索提速的独立开关与实测（2026-09-30）

这轮保持 B0–B3、`GomokuAI(player_id, board_size, win_length)`、`get_move(board, last_opponent_move, time_limit)` 和通信接口不变。新增实验开关均默认关闭：`use_fast_move_features`（排序特征局部投影）、`use_history_ordering`（PV/TT/killer/history 排序）、`use_tt_depth_replacement`、`use_pvs`、`use_aspiration`、`use_pn_shared_budget` 和 `use_lmr`。旧 B3 的 PN 候选策略仍可直接对照。所有实验性代码都不查询固定应答或外部引擎。

确定性局面工具 `experiments/search_optimization_ablation.py` 生成 61 个合法未终局局面，覆盖 5×3、5×5、9×4、11×6、15×5、15×15、边界必防、双威胁和接近满盘。原始 B0–B3 基线共 488 条固定深度/固定时限记录，全部合法、输入棋盘未变；其中每配置 40 个局面实际调用排序特征。5×3 的一个双威胁局面在深度 1 未选预设点，8 条相应记录保留为真实基线战术失败，未计作运行错误。测量记录含 Git commit、配置开关、N/K、时限和局面编号；原始 JSON/CSV 留在 Git 忽略的 `_local_benchmark/results/`，不作为正式胜率矩阵。

| 单独开启的优化 | 固定局面实测 | 当前判断 |
|---|---|---|
| 局部投影排序特征 | 逐空位比较 61 局面，威胁/潜力完全一致、评分差不超过 `1e-9`、候选排序一致；40 个有效局面固定深度配对中位耗时约降低 51%，固定时限完成深度总数 70→77，逐局无深度退步 | 可用于推荐实验组合，正式默认仍关闭 |
| PV/TT/killer/history 排序 | 40 个有效局面固定深度分数一致；中位耗时约增加 3.4%，固定时限有 5 个局面少完成一层 | 未过提速门槛，关闭 |
| TT 深度优先替换 | 固定深度分数一致；中位耗时约增加 1.3%，固定时限深度无稳定改善；已拆分命中、排序、深度足够和实际剪枝统计 | 保留统计与开关，替换策略关闭 |
| PVS | 深度 3 完整结束的 27 个有效局面分数一致；中位耗时约增加 4.2%，节点总数 13596→13818；其余局面因既定时限或提前终局未作为深度 3 速度样本 | 关闭 |
| Aspiration Window | 修复有限根窗口 fail-high 后仍继续搜索的真实 bug；40 个有效局面固定深度 2 分数一致，深度 3 可完整比较的 27 个也一致；中位耗时约增加 4.1%，固定时限有深度退步 | 关闭 |
| PN 共享普通候选预算 | Tier0 战术点不受限；固定局面无新增战术失败。15×15、K=5 的 20 对开局、0.2 秒/步为 26胜/14负；40 对不同开局、1 秒/步为 57胜/23负，配对得分率 71.25%，95% 重抽样区间 63.75%–78.75%，无超时、非法着法或崩溃 | 达到计划的棋力门槛，可用于推荐实验组合，正式默认仍关闭 |
| 保守 LMR | 15×15、K=5 的 20 对开局、0.2 秒/步为 21胜/19负，区间 42.5%–62.5%，但降深触发次数为 **0**，不能据此判断棋力。另一个 5×5、K=5 固定局面深度 5 触发 26 次降深、22 次重搜，节点 9233→8811，耗时约 0.225→0.235 秒 | 未证明有效，关闭 |

PN 的 40 对 1 秒开局使用相同 seed `20260929`、相同开局逐对交换黑白；前 24 个开局是中心 5×5 内的白方第二手，其余取中心 7×7 外圈，全部 40 个互不重复。该样本中黑方仍赢了 63/80 局，因此不能把总胜率单独解释为通用棋力优势；配对结果显示新策略执白时赢了 17/40 局，而旧策略执白时为 0/40。实验只是当前开局集与时间控制下的证据，不代替课程任意 N/K 正式矩阵或外部公开引擎比赛。

推荐**实验**组合可显式设为：

```python
ai = GomokuAI(player_id, board_size, win_length).configure("B3")
ai.use_fast_move_features = True
ai.use_pn_shared_budget = True
```

固定局面可运行 `python experiments/search_optimization_ablation.py --configs B0 B1 B2 B3 --fast-features --pn-shared-budget`；PN 配对复现命令为 `python experiments/search_selfplay_ablation.py --board 15 --win 5 --pairs 40 --time 1 --seed 20260929 --config B3 --fast-features --variant-flag use_pn_shared_budget`。LMR 的 40 对、1 秒/步扩展**未运行**，因为 0.2 秒烟测没有任何实际降深，也未达到晋级依据；本轮没有新增 RandomAI 跑分或外部引擎比赛。最终 `python -B -m unittest discover -s tests` 为 **83 项通过**。
