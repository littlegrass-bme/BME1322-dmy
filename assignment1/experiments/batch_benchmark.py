"""Run balanced batch win-rate benchmarks against the random baseline.

Results are checkpointed after each completed (N, K, configuration) group so
an interrupted run still leaves all groups that finished on disk.
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.benchmark import CONFIGS, play_game, summarize


SUMMARY_FIELDS = (
    "config", "N", "K", "games", "time_limit", "W", "D", "L",
    "win_rate", "avg_move_time", "max_move_time",
)


def _unique(values):
    return list(dict.fromkeys(values))


def validate_args(args, parser=None):
    """Validate CLI values and return normalized unique selections."""
    def error(message):
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    boards = _unique(args.boards)
    wins = _unique(args.wins)
    configs = _unique(args.configs)
    if not boards or any(n < 5 or n > 15 for n in boards):
        error("--boards values must be in the teacher range 5..15")
    if not wins or any(k < 3 for k in wins):
        error("--wins values must be at least 3")
    unknown = [config for config in configs if config not in CONFIGS]
    if not configs or unknown:
        error(f"--configs must be selected from {', '.join(CONFIGS)}")
    if args.games <= 0 or args.games % 2:
        error("--games must be a positive even number")
    if not math.isfinite(args.time) or args.time <= 0:
        error("--time must be a finite positive number")
    return boards, wins, configs


def _brief_game(game, config):
    calls = [move for move in game["moves"] if move["config"] == config]
    elapsed = [move["elapsed"] for move in calls]
    return {
        "N": game["N"], "K": game["K"], "seed": game["seed"],
        "time_limit": game["time_limit"], "black": game["black"],
        "white": game["white"], "winner": game["winner"],
        "plies": game["plies"], "failure": game["failure"],
        "ai_time_stats": {
            config: {
                "move_calls": len(elapsed),
                "total_seconds": sum(elapsed),
                "avg_seconds": statistics.mean(elapsed) if elapsed else 0.0,
                "max_seconds": max(elapsed, default=0.0),
            }
        },
    }


def write_summary_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in SUMMARY_FIELDS})


def write_matrix_markdown(path, boards, wins, configs, rows):
    lookup = {(row["config"], row["N"], row["K"]): row for row in rows}
    lines = [
        "# Win-rate matrix",
        "",
        "Cells show W / games as a percentage. `—` means K > N; `未运行` means the valid combination has not completed.",
        "",
    ]
    for config in configs:
        lines.extend((f"## {config}", ""))
        config_rows = [row for row in rows if row["config"] == config]
        if config_rows:
            game_counts = sorted({row["games"] for row in config_rows})
            time_limits = sorted({row["time_limit"] for row in config_rows})
            games_text = ", ".join(str(count) for count in game_counts)
            limits_text = ", ".join(f"{limit:g}" for limit in time_limits)
            lines.append(
                f"Completed samples: {games_text} games per group; time limit "
                f"{limits_text} s; each group is balanced between Black and White."
            )
        else:
            lines.append("No completed samples yet; no run counts or time limits are available.")
        lines.append("")
        header = ["N \\ K", *[str(k) for k in wins]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for n in boards:
            cells = [str(n)]
            for k in wins:
                if k > n:
                    cells.append("—")
                    continue
                row = lookup.get((config, n, k))
                cells.append(f"{100.0 * row['win_rate']:.1f}%" if row else "未运行")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_heatmaps(output_dir, boards, wins, configs, rows):
    """Write optional PNG heatmaps; absence/failure of matplotlib is nonfatal."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        lookup = {(row["config"], row["N"], row["K"]): row["win_rate"] for row in rows}
        for config in configs:
            data = np.full((len(boards), len(wins)), np.nan)
            for i, n in enumerate(boards):
                for j, k in enumerate(wins):
                    if k <= n and (config, n, k) in lookup:
                        data[i, j] = lookup[(config, n, k)] * 100.0
            fig, ax = plt.subplots(figsize=(max(5, len(wins) * 0.8), max(3, len(boards) * 0.55)))
            image = ax.imshow(data, vmin=0, vmax=100, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(wins)), labels=[str(k) for k in wins])
            ax.set_yticks(range(len(boards)), labels=[str(n) for n in boards])
            ax.set_xlabel("K")
            ax.set_ylabel("N")
            ax.set_title(f"{config}: win rate (%)")
            for i, n in enumerate(boards):
                for j, k in enumerate(wins):
                    value = data[i, j]
                    if k > n:
                        label, color = "—", "#444444"
                    elif np.isnan(value):
                        continue
                    else:
                        label = f"{value:.1f}"
                        color = "#222222" if value >= 55 else "white"
                    if label:
                        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8)
            fig.colorbar(image, ax=ax, label="Win rate (%)")
            fig.tight_layout()
            fig.savefig(output_dir / f"{config}_win_rate_heatmap.png", dpi=140)
            plt.close(fig)
    except Exception as exc:  # optional dependency and plotting errors must not lose tabular output
        print(f"heatmap skipped: {exc}", file=sys.stderr, flush=True)


def _save_outputs(output_dir, metadata, summary_rows, game_rows, boards, wins, configs, heatmap):
    write_summary_csv(output_dir / "summary.csv", summary_rows)
    write_matrix_markdown(output_dir / "win_rate_matrix.md", boards, wins, configs, summary_rows)
    payload = {"metadata": metadata, "summary": summary_rows, "games": game_rows}
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if heatmap:
        write_heatmaps(output_dir, boards, wins, configs, summary_rows)


def run(args):
    boards, wins, configs = validate_args(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = [(n, k) for n in boards for k in wins]
    valid_pairs = [(n, k) for n, k in pairs if k <= n]
    skipped_pairs = [{"N": n, "K": k} for n, k in pairs if k > n]
    combinations = [(n, k, config) for n, k in valid_pairs for config in configs]

    summary_rows = []
    game_rows = []
    started = time.perf_counter()
    metadata = {
        "boards": boards, "wins": wins, "configs": configs,
        "games_per_combination": args.games,
        "games_as_black_per_combination": args.games // 2,
        "games_as_white_per_combination": args.games // 2,
        "time_limit_seconds": args.time, "base_seed": args.seed,
        "skipped_K_greater_than_N": skipped_pairs,
        "requested_combinations": len(combinations),
        "completed_combinations": 0,
        "completed": not combinations,
        "win_rate_definition": "W / games; draws are not fractional wins",
        "time_unit": "seconds",
    }
    _save_outputs(output_dir, metadata, summary_rows, game_rows, boards, wins, configs, args.heatmap)

    for index, (n, k, config) in enumerate(combinations):
        games = []
        for game_index in range(args.games):
            labels = ({1: config, 2: "random"} if game_index % 2 == 0
                      else {1: "random", 2: config})
            seed = args.seed + index * args.games + game_index
            games.append(play_game(n, k, labels, args.time, seed))

        result = summarize(games, config)
        row = {
            "config": config, "N": n, "K": k, "games": len(games),
            "time_limit": args.time,
            "W": result["wins"], "D": result["draws"], "L": result["losses"],
            "win_rate": result["wins"] / len(games),
            "avg_move_time": result["mean_move_seconds"],
            "max_move_time": result["max_move_seconds"],
        }
        summary_rows.append(row)
        game_rows.extend(_brief_game(game, config) for game in games)
        metadata["completed_combinations"] = len(summary_rows)
        metadata["completed"] = len(summary_rows) == len(combinations)
        metadata["failed_games"] = sum(game["failure"] is not None for game in game_rows)
        metadata["elapsed_seconds"] = time.perf_counter() - started
        _save_outputs(output_dir, metadata, summary_rows, game_rows, boards, wins, configs, args.heatmap)

        failures = sum(game["failure"] is not None for game in games)
        print(f"[{len(summary_rows)}/{len(combinations)}] {config} N={n} K={k}: "
              f"W/D/L={row['W']}/{row['D']}/{row['L']} failures={failures}",
              flush=True)

    failed_games = sum(game["failure"] is not None for game in game_rows)
    metadata["failed_games"] = failed_games
    metadata["elapsed_seconds"] = time.perf_counter() - started
    _save_outputs(output_dir, metadata, summary_rows, game_rows, boards, wins, configs, args.heatmap)
    print(f"saved results to {output_dir} ({failed_games} failed games)", flush=True)
    return 1 if failed_games else 0


def build_parser():
    parser = argparse.ArgumentParser(description="Balanced batch win-rate benchmark against RandomAI")
    parser.add_argument("--boards", nargs="+", type=int, default=[5, 7, 9, 12, 15])
    parser.add_argument("--wins", nargs="+", type=int, default=[3, 4, 5, 6, 7])
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--games", type=int, default=40,
                        help="positive even total per combination, equally split by color")
    parser.add_argument("--time", type=float, default=5.0, help="per-move time limit in seconds")
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("batch_results"))
    parser.add_argument("--heatmap", action="store_true", help="also write optional matplotlib PNGs")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
