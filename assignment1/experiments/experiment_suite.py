"""Reusable command line runner for randomized and directed Gomoku matches."""

import argparse
import csv
import json
import math
import platform
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.benchmark import CONFIGS, play_game, summarize


DEFAULT_BOARDS = (5, 7, 9, 12, 15)
DEFAULT_WINS = tuple(range(3, 16))


def build_parser():
    parser = argparse.ArgumentParser(description="Run reproducible Gomoku experiment suites")
    sub = parser.add_subparsers(dest="command", required=True)
    random_parser = sub.add_parser("random", help="match each AI configuration against random play")
    random_parser.add_argument("--boards", type=int, nargs="+", default=list(DEFAULT_BOARDS))
    random_parser.add_argument("--wins", type=int, nargs="+", default=list(DEFAULT_WINS))
    random_parser.add_argument("--games", type=int, default=100)
    random_parser.add_argument("--time-limit", type=float, default=5.0)
    random_parser.add_argument("--seed", type=int, default=20260928)
    random_parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("experiment_results"))
    random_parser.set_defaults(handler=run_random)
    h2h = sub.add_parser("head-to-head", help="one directed game per distinct ordered configuration pair")
    h2h.add_argument("--board", type=int, required=True)
    h2h.add_argument("--win", type=int, required=True)
    h2h.add_argument("--time-limit", type=float, default=5.0)
    h2h.add_argument("--seed", type=int, default=20260928)
    h2h.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("experiment_results"))
    h2h.set_defaults(handler=run_head_to_head)
    return parser


def validate_common(n, k, limit):
    if n < 3 or not 3 <= k <= n:
        raise ValueError("board and win must satisfy N >= 3 and 3 <= K <= N")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("time limit must be finite and > 0")


def _read_results(path):
    if not path.exists():
        return {"schema_version": 1, "metadata": {}, "random": {}, "head_to_head": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError
    except (OSError, ValueError, json.JSONDecodeError):
        value = {}
    value.setdefault("schema_version", 1)
    value.setdefault("metadata", {})
    value.setdefault("random", {})
    value.setdefault("head_to_head", {})
    return value


def _save_json(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _random_summary(games, config, n, k, requested):
    if not games:
        return {"N": n, "K": k, "config": config, "status": "not_run", "games": [], "requested_games": requested}
    base = summarize(games, config)
    calls = [m for g in games for m in g["moves"] if m["config"] == config]
    w, d, l = base["wins"], base["draws"], base["losses"]
    return {"N": n, "K": k, "config": config, "status": "completed", "requested_games": requested,
            "games_count": len(games), "wins": w, "draws": d, "losses": l,
            "win_rate": w / len(games), "mean_move_time": statistics.mean(x["elapsed"] for x in calls),
            "max_move_time": max(x["elapsed"] for x in calls), "mean_depth": base["mean_depth"],
            "mean_nodes": base["mean_nodes"], "total_plies": sum(g["plies"] for g in games),
            "mean_plies": base["mean_plies"], "failures": base["failures"], "games": games}


def _write_matrix(path, boards, wins, results):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N \\ K", *wins])
        for n in boards:
            row = [n]
            for k in wins:
                if k > n:
                    row.append("—")
                    continue
                item = results.get(f"{n}x{k}")
                if not item:
                    row.append("")
                elif item["status"] == "skipped_after_hardest_100pct":
                    row.append("SKIP*")
                elif item["status"] == "completed":
                    row.append(f"{item['win_rate']:.0%}")
                else:
                    row.append("")
            writer.writerow(row)


def _write_details(path, results):
    fields = ("N", "K", "status", "games", "wins", "draws", "losses", "win_rate",
              "mean_move_time", "max_move_time", "mean_depth", "mean_nodes", "total_plies")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in results.values():
            row = {"N": item["N"], "K": item["K"], "status": item["status"]}
            if item["status"] == "completed":
                row.update({"games": item["games_count"], **{key: item[key] for key in fields[4:]}})
            writer.writerow(row)


def run_random(args):
    if args.games < 2 or args.games % 2:
        raise ValueError("games must be an even integer >= 2 to balance colors")
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        raise ValueError("time limit must be finite and > 0")
    if any(n < 3 for n in args.boards) or any(k < 3 for k in args.wins):
        raise ValueError("boards and wins must be >= 3")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir
    data = _read_results(out / "results.json")
    run_data = {"seed": args.seed, "boards": args.boards, "wins": args.wins, "games_per_pair": args.games,
                "time_limit": args.time_limit, "pairs": {}}
    pairs = sorted(((n, k) for n in set(args.boards) for k in set(args.wins) if k <= n), reverse=True)
    seed_index = 0
    for config_index, config in enumerate(CONFIGS):
        config_results = {}
        skip_rest = False
        for n, k in pairs:
            key = f"{n}x{k}"
            if skip_rest:
                config_results[key] = {"N": n, "K": k, "config": config,
                                       "status": "skipped_after_hardest_100pct", "requested_games": args.games,
                                       "games": []}
                continue
            games = []
            for g in range(args.games):
                labels = {1: config, 2: "random"} if g % 2 == 0 else {1: "random", 2: config}
                seed = args.seed + seed_index
                seed_index += 1
                game = play_game(n, k, labels, args.time_limit, seed)
                game["colors"] = {"black": labels[1], "white": labels[2]}
                games.append(game)
            summary = _random_summary(games, config, n, k, args.games)
            config_results[key] = summary
            if args.games == 100 and summary["wins"] == 100 and summary["draws"] == 0 and summary["losses"] == 0:
                skip_rest = True
        run_data["pairs"][config] = config_results
        matrix = out / f"random_{config}_matrix.csv"
        _write_matrix(matrix, args.boards, args.wins, config_results)
        _write_details(out / f"random_{config}_details.csv", config_results)
    data["random"] = run_data
    data["metadata"].update({"python": platform.python_version(), "random_seed": args.seed,
                             "last_writer": "random", "merge_policy": "subcommand sections are replaced independently"})
    _save_json(data, out / "results.json")
    _write_summary(data, out / "summary.md")
    print(f"Saved random matrices, {out / 'results.json'}, and {out / 'summary.md'}")
    return data


def _side_stats(game, config, player):
    moves = [m for m in game["moves"] if m["player"] == player and m["config"] == config]
    return {"move_count": len(moves), "total_move_time": sum(m["elapsed"] for m in moves),
            "mean_move_time": statistics.mean(m["elapsed"] for m in moves) if moves else 0.0,
            "mean_depth": statistics.mean(m.get("stats", {}).get("depth", 0) for m in moves) if moves else 0.0,
            "mean_nodes": statistics.mean(m.get("stats", {}).get("nodes", 0) for m in moves) if moves else 0.0}


def run_head_to_head(args):
    validate_common(args.board, args.win, args.time_limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir
    data = _read_results(out / "results.json")
    pair_games = []
    outcomes = {}
    for index, black in enumerate(CONFIGS):
        outcomes[black] = {}
        for white in CONFIGS:
            if black == white:
                outcomes[black][white] = "—"
                continue
            seed = args.seed + index * len(CONFIGS) + CONFIGS.index(white)
            game = play_game(args.board, args.win, {1: black, 2: white}, args.time_limit, seed)
            game["colors"] = {"black": black, "white": white}
            game["black_timing"] = _side_stats(game, black, 1)
            game["white_timing"] = _side_stats(game, white, 2)
            game["outcome"] = "Draw" if game["winner"] == 0 else ("Black win" if game["winner"] == 1 else "White win")
            outcomes[black][white] = game["outcome"]
            pair_games.append(game)
    key = f"{args.board}x{args.win}"
    path = out / f"mode_vs_mode_{key}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Black \\ White", *CONFIGS])
        for black in CONFIGS:
            writer.writerow([black, *(outcomes[black][white] for white in CONFIGS)])
    data["head_to_head"][key] = {"N": args.board, "K": args.win, "seed": args.seed,
                                  "time_limit": args.time_limit, "games": pair_games, "matrix": outcomes}
    data["metadata"].update({"python": platform.python_version(), "last_writer": "head-to-head",
                             "merge_policy": "subcommand sections are replaced independently"})
    _save_json(data, out / "results.json")
    _write_summary(data, out / "summary.md")
    print(f"Saved {path}, {out / 'results.json'}, and {out / 'summary.md'}")
    return data


def _write_summary(data, path):
    lines = ["# Experiment suite results", ""]
    random_data = data.get("random", {})
    boards = random_data.get("boards", list(DEFAULT_BOARDS))
    wins = random_data.get("wins", list(DEFAULT_WINS))
    pairs_by_config = random_data.get("pairs", {})
    titles = {"baseline": "Baseline vs Random", "tt": "TT vs Random",
              "tt_extension": "TT+Extension vs Random"}
    for config in CONFIGS:
        results = pairs_by_config.get(config, {})
        lines += [f"## {titles[config]}", "", "| N \\ K | " + " | ".join(map(str, wins)) + " |",
                  "|---:|" + "---:|" * len(wins)]
        for n in boards:
            cells = []
            for k in wins:
                if k > n:
                    cells.append("—")
                    continue
                item = results.get(f"{n}x{k}")
                if item and item["status"] == "skipped_after_hardest_100pct":
                    cells.append("SKIP*")
                elif item and item["status"] == "completed":
                    cells.append(f"{item['win_rate']:.0%}")
                else:
                    cells.append("")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Experiment rules", "",
              "正式 Random 实验每个配置对局 100 局，AI 执黑与执白各 50 局；seed 决定可复现的对局序列。",
              "`SKIP*` 仅表示该模式最高合法配置达到 100W/0D/0L 后跳过其余较低配置；跳过项不生成对局，也不填造胜负数据。",
              "Mean move time、depth 和 nodes 按 AI 实际落子统计；mean plies 是每局步数的算术平均，total plies 是所有已完成对局步数之和。", ""]
    if pairs_by_config:
        lines += ["## Random match performance details", "",
                  "| Config | N | K | Status | W-D-L | Win rate | Mean move (s) | Max move (s) | Mean depth | Mean nodes | Total plies |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for config in CONFIGS:
            for item in pairs_by_config.get(config, {}).values():
                if item["status"] == "completed":
                    lines.append(f"| {config} | {item['N']} | {item['K']} | completed | {item['wins']}-{item['draws']}-{item['losses']} | {item['win_rate']:.1%} | {item['mean_move_time']:.6f} | {item['max_move_time']:.6f} | {item['mean_depth']:.3f} | {item['mean_nodes']:.3f} | {item['total_plies']} |")
                else:
                    lines.append(f"| {config} | {item['N']} | {item['K']} | {item['status']} | — | — | — | — | — | — | — |")
        lines.append("")
    for key, result in data.get("head_to_head", {}).items():
        lines += [f"## Head-to-head {key}", "", "| Black \\ White | " + " | ".join(CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
        for black in CONFIGS:
            lines.append("| " + black + " | " + " | ".join(result["matrix"][black][white] for white in CONFIGS) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
