# Experiment suite results

## Baseline vs Random

| N \ K | 15 |
|---:|---:|
| 15 | 100% |

## TT vs Random

| N \ K | 15 |
|---:|---:|
| 15 | 90% |

## TT+Extension vs Random

| N \ K | 15 |
|---:|---:|
| 15 | 0% |

## Experiment rules

正式 Random 实验每个配置对局 100 局，AI 执黑与执白各 50 局；seed 决定可复现的对局序列。
`SKIP*` 仅表示该模式最高合法配置达到 100W/0D/0L 后跳过其余较低配置；跳过项不生成对局，也不填造胜负数据。
Mean move time、depth 和 nodes 按 AI 实际落子统计；mean plies 是每局步数的算术平均，total plies 是所有已完成对局步数之和。

## Random match performance details

| Config | N | K | Status | W-D-L | Win rate | Mean move (s) | Max move (s) | Mean depth | Mean nodes | Total plies |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 15 | 15 | completed | 10-0-0 | 100.0% | 0.039432 | 0.043174 | 1.171 | 168.554 | 381 |
| tt | 15 | 15 | completed | 9-1-0 | 90.0% | 0.040196 | 0.045103 | 1.422 | 227.830 | 573 |
| tt_extension | 15 | 15 | completed | 0-10-0 | 0.0% | 0.041385 | 0.043170 | 1.862 | 339.338 | 2250 |

## Head-to-head 15x15

| Black \ White | baseline | tt | tt_extension |
|---|---|---|---|
| baseline | — | Draw | Draw |
| tt | Draw | — | Draw |
| tt_extension | Draw | Draw | — |
