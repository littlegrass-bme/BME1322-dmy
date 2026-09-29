# Local Gomoku benchmark tools

This directory contains the Gomocup protocol adapter, reproducible external-engine benchmark runner, deterministic B0–B3 fixed-position panel, their tests/configuration, and the aggregate report. The adapter imports the coursework AI; it is never imported by `assignment1/gomoku_ai.py` or used during course evaluation.

The c-gomoku-cli manager, downloaded opponent executables, toolchain, SGF files, raw logs, and per-game output are local-only artifacts and are not versioned. The aggregate report records the tested versions, hashes, results, reproduction settings, and limitations. See [benchmark_summary.md](benchmark_summary.md) for the exact PowerShell commands.

Run the local protocol and runner tests from this directory:

```powershell
python -B -X utf8 -m unittest -v test_pbrain_adapter.py test_run_external_benchmark.py
```

The adapter supports `--config B0|B1|B2|B3`, 15x15 freestyle connect-5, and converts Gomocup `(x, y)` coordinates to course `(row, column)`. The runner resumes only complete opening pairs with matching benchmark hashes. It rejects faulty/incomplete pairs from scoring.
