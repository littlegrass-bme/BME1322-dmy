# Experiment suite results

## Baseline vs Random

| N \ K | 3 |
|---:|---:|
| 5 | 100% |

## TT vs Random

| N \ K | 3 |
|---:|---:|
| 5 | 100% |

## TT+Extension vs Random

| N \ K | 3 |
|---:|---:|
| 5 | 100% |

## Experiment rules

正式 Random 实验每个配置对局 100 局，AI 执黑与执白各 50 局；seed 决定可复现的对局序列。
`SKIP*` 仅表示该模式最高合法配置达到 100W/0D/0L 后跳过其余较低配置；跳过项不生成对局，也不填造胜负数据。
Mean move time、depth 和 nodes 按 AI 实际落子统计；mean plies 是每局步数的算术平均，total plies 是所有已完成对局步数之和。

## Random match performance details

| Config | N | K | Status | W-D-L | Win rate | Mean move (s) | Max move (s) | Mean depth | Mean nodes | Total plies |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 5 | 3 | completed | 4-0-0 | 100.0% | 0.003515 | 0.020993 | 0.867 | 42.200 | 28 |
| tt | 5 | 3 | completed | 4-0-0 | 100.0% | 0.003657 | 0.020530 | 1.000 | 44.143 | 26 |
| tt_extension | 5 | 3 | completed | 4-0-0 | 100.0% | 0.001996 | 0.012867 | 0.750 | 31.667 | 22 |

## Head-to-head 5x3

| Black \ White | baseline | tt | tt_extension |
|---|---|---|---|
| baseline | — | Black win | Black win |
| tt | Black win | — | Black win |
| tt_extension | Black win | Black win | — |
