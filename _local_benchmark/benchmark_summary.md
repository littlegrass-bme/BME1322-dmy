# External-engine benchmark results and reproduction

## Protocol and outcome

This is an external-engine benchmark of the course AI only. It used a 15x15 board, freestyle rule 0 (five or more), 0.2 seconds per move (`tc=3600/0.2`), seed `20260929`, and the same ten fixed opening positions for every group. Each opening was run separately with `-games 2 -repeat`, producing one game with the course AI as Black and one with it as White. The course adapter instantiated the requested existing `B2` or `B3` configuration; the opponent was the named packaged engine.

| Course config | Opponent | Games | W/D/L | Black W/D/L | White W/D/L | Score rate |
|---|---|---:|---:|---:|---:|---:|
| B2 | Pela 7.9 | 20 | 0/0/20 | 0/0/10 | 0/0/10 | 0.0% |
| B2 | Rapfi 0.43.01 AVX2 | 20 | 0/0/20 | 0/0/10 | 0/0/10 | 0.0% |
| B3 | Pela 7.9 | 20 | 0/0/20 | 0/0/10 | 0/0/10 | 0.0% |
| B3 | Rapfi 0.43.01 AVX2 | 20 | 0/0/20 | 0/0/10 | 0/0/10 | 0.0% |

Score rate is `(W + 0.5*D) / games`; each group scored 0/20. All 80 accepted games ended by a five connection. There were no accepted timeout, illegal-move, crash, or other fault games; `failed_attempts` is empty. B2 and B3 have identical W/D/L results against both opponents in this sample.

The ten opening strings and their per-opening hashes are in `external_benchmark_config.json`. Ordered opening-set SHA-256: `99DB7E9F489FA57D2091D8BAAEBA3476F0EBFE4B9353475D2315B41E359D5E31`; config SHA-256 recorded by the run: `e9056e4915266b302c6e32162db6cc8908ab620dc48df05e1f1cdc6424bc4e6e`. Result metadata records executable/source hashes: manager `634bdc567de0c234542a81da382f0e5ecd65a72b65d2a2fb1a469129c6c36463`, Python `7679e53fa969789309e81fdad0d52b8cda5f83c9abf7cb31a3c58bf24b31e264`, Pela executable `b97df7a37c850d9c8d101c30b89d055f072a1b78441eaca052292ff1bb20c411`, Rapfi executable `edd91a7cd0370b41a17fd3070e5d55356d27f17c65a16e0bdb11b47f3e945226`, adapter `59aa3fea7325a366823e9738270a1cbe8c8c53058db15bdf7c408e69ef1e2d55`, and course AI `199d7754308f0e0c112c8d53e01e811100a6d147dce28f36d5bdac625e0e8cb3`. Engine versions were directly checked: Pela 7.9; Rapfi 0.43.01, AVX2 build. These are executable/source hashes, not vendor archive hashes.

Per-game commands and evidence are in `results/raw/<CONFIG>_<OPPONENT>/opening_<NN>_attempt1/`. Each accepted pair directory contains `games.sgf`, `games.msg`, `manager.log`, `stdout.log`, and `command.json`; `results/summary.csv` has one row per game and its raw path, while `results/summary.json` contains all 80 game records, commands, hashes, and fault attempts. B2/Pela opening 01 was imported after offline verification following an SGF parser correction; its provenance is recorded in JSON. Earlier parser-test attempts and invalid multi-opening experiments are kept separately in `results_diagnostic_runner_parse_bug/`.

## Reproduce or resume

From Windows PowerShell, using the same local manager and engine binaries:

```powershell
E:\anaconda\python.exe D:\大三上\人工智能\BME1322-dmy\_local_benchmark\run_external_benchmark.py `
  --manager C:\gomoku-benchmark-tmp\c-gomoku-cli.exe `
  --python E:\anaconda\python.exe `
  --pela C:\gomoku-benchmark-tmp\engines\pela23\pbrain-pela.exe `
  --rapfi C:\gomoku-benchmark-tmp\engines\rapfi25\pbrain-rapfi_avx2.exe `
  --runtime-dir C:\gomoku-benchmark-tmp `
  --output-dir D:\大三上\人工智能\BME1322-dmy\_local_benchmark\results `
  --configs B2 B3 --opponents pela rapfi --resume
```

`--resume` validates benchmark identity/hashes and skips only verified complete pairs. `--validate-only` checks configuration and opening legality without playing games. `--opening-ids 1 2` restricts an invocation for a small protocol check. Each pair is run fail-fast with one retry; a faulty attempt stays under `raw/` and is excluded from W/D/L. The config fixes board/rule/time/seed/openings; CLI supplies local executable paths.

## Not run / diagnostics

No B0/B1 external matches were run. A separate deterministic B0–B3 fixed-position panel was run and is reported below; it is not a game benchmark. The existing `assignment1/experiments/module_ablation.py` CLI plays against RandomAI; its earlier 8-game smoke was moved to `results/diagnostics/module_ablation_random_sanity/` and is marked sanity-only. It is not part of this external-engine matrix and is not evidence of comparative playing strength. No further RandomAI games were run.

## Deterministic fixed-position B0–B3 panel

Ran `fixed_position_ablation.py` on four preflight-checked 9x9/K=5 positions, once for each B0/B1/B2/B3 configuration at a shared 0.12s `get_move` budget. Each config/position uses a new AI instance; `configure` and `get_move` clear the transposition table, so TT is cold for every call. The panel has 16 calls total, no game loop, no opponent process, and no RandomAI. Fixture expectations were checked before searching:

| Fixture | Prevalidated expected action |
|---|---|
| Immediate win | Black may play `(4,1)` or `(4,6)`; both are winning endpoints (flattened cells 37 and 42). |
| K-1 forced block | Block the opponent's only immediate win at `(0,4)` (cell 4). |
| Cross double-threat | Play `(4,4)`; after that move Black has four distinct immediate winning cells: `(1,4)`, `(4,1)`, `(4,6)`, `(6,4)`. |
| Open position | Any legal move that does not create an immediate win for the opponent. |

All four configurations returned legal and panel-correct moves on all four fixtures (4/4 each). They chose `(4,1)`, `(0,4)`, `(4,4)`, and `(3,3)` respectively on those fixtures. Single-call metrics:

| Config | Legal | Tactical | Mean completed depth | Total nodes | Mean elapsed (ms) | TT hits/stores | Threat extensions | Time-budget stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 4/4 | 4/4 | 1.00 | 395 | 26.01 | 0/0 | 0 | 1 |
| B1 | 4/4 | 4/4 | 1.00 | 368 | 26.00 | 0/72 | 0 | 1 |
| B2 | 4/4 | 4/4 | 1.00 | 393 | 26.02 | 0/84 | 12 | 1 |
| B3 | 4/4 | 4/4 | 0.75 | 380 | 26.53 | 0/85 | 12 | 1 |

The one time-budget stop per config occurred on `open_position`; the reported depth is the last fully completed iteration. Open-position depth was 3 for B0/B1/B2 and 2 for B3. B0–B2 generated 16/15/14/14 root candidates across the four fixtures; B3 generated 32/30/33/28. For B3, preflight root coverage was 14 R1 and 14 fully expanded R2 candidates on each position (shallow R2 mode emits 2). Across the actual search, B3 emitted 1,120 R1 and 880 R2 candidates cumulatively, including repeated candidates across search layers; only the cross-threat and open fixtures entered search. These are emitted-candidate counts, not unique board cells.

This small one-call-per-cell panel does not establish comparative strength or a repeatable performance improvement. All configurations already solved the immediate tactics; TT produced no observed hits, Threat Extension produced 12 extensions without changing panel correctness, and PN expanded root candidates while reaching a lower completed depth on the open fixture. It therefore does not justify promoting B1/B2/B3 over B0 as a recommended configuration; module necessity remains unresolved, and the variants remain optional. Timing and node differences are descriptive only because of the tiny sample and deadline-limited open search.

Artifacts: `fixed_position_ablation.py`, `results/fixed_position_ablation.json`, and `results/fixed_position_ablation.csv`. The JSON includes preflight winning-cell sets, every best move, legal/tactical flags, depth, nodes, elapsed time, candidate counts, TT/extension counts, and PN R1/R2 coverage. The result files are git-ignored under `_local_benchmark/results/`.

The 1.0s/5.0s external-engine conditions and 40-game-per-group batches remain unrun. The earlier RandomAI CLI smoke remains isolated in `results/diagnostics/module_ablation_random_sanity/`, outside the external-engine matrix.
