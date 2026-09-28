# Stage 0 接口冻结与 baseline

完整阅读作业 PDF、已有算法方案及课程两个 Python 文件后开始实现。

## 不修改的内容

- 原始 `assignment-1-code/arena.py` 与 `random_ai.py`。
- 固定提交位置 `assignment1/gomoku_ai.py` 和类名 `GomokuAI`。
- `__init__(player_id, board_size, win_length)` 与 `get_move(board, last_opponent_move, time_limit)` 的签名。
- board 编码 0/1/2、零起点 `(row,col)`、每局新实例及裁判墙钟规则。

已检查框架，无其他端口或通信实现。既有目录最初没有 gomoku_ai.py，因此 AI 是新增文件，未替换既有算法。

## 最小 baseline

使用原始 arena 对原始 random_ai 运行 N=5、K=3、time=0.1 的两局，正常按连线结束。之后建立参数化 AI，按阶段通过规则、评估、搜索、时间与额外模块的定点审查。

`luna_worker` 各阶段仅收到指定核心函数、任务接口与验收标准；没有读取 PDF、方案或遍历项目。总控负责架构、所有代码整合及整体测试。

最终 baseline 通过 `GomokuAI(...).configure("baseline")` 保留。它包含迭代加深、威胁排序与时间管理，不包含 TT 或 Threat Extension。其他两种配置共享相同主体实现，避免对照版本漂移。
