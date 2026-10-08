"""Reproducible ablations and matches using the unmodified course watchdog."""

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arena import call_get_move, check_win, validate_move
from gomoku_ai import GomokuAI
from random_ai import GomokuAI as RandomAI

CONFIGS = ("baseline", "tt", "tt_extension")


def new_ai(label, player, n, k):
    return RandomAI(player, n, k) if label == "random" else GomokuAI(player, n, k).configure(label)


def play_game(n, k, labels, limit, seed):
    random.seed(seed)
    board = [[0] * n for _ in range(n)]
    players = {p: new_ai(labels[p], p, n, k) for p in (1, 2)}
    last = {1: None, 2: None}
    records = []
    winner, failure = 0, None
    for ply in range(n * n):
        player = 1 + ply % 2
        before = [row[:] for row in board]
        move, elapsed, error = call_get_move(players[player], board, last[3 - player], limit)
        error = error or validate_move(move, board)
        if board != before:
            error = "input mutated"
        if elapsed > limit:
            error = error or "wall-clock overrun"
        stats = getattr(players[player], "stats", {})
        records.append({"player": player, "config": labels[player], "move": move,
                        "elapsed": elapsed, "stats": dict(stats), "error": error})
        if error:
            winner, failure = 3 - player, error
            break
        r, c = move
        board[r][c] = player
        last[player] = move
        if check_win(board, r, c, player, k):
            winner = player
            break
    return {"N": n, "K": k, "seed": seed, "time_limit": limit,
            "black": labels[1], "white": labels[2], "winner": winner,
            "plies": len(records), "failure": failure, "moves": records}


def summarize(games, config):
    calls = [move for game in games for move in game["moves"] if move["config"] == config]
    wins = sum(game["winner"] != 0 and game["black" if game["winner"] == 1 else "white"] == config
               for game in games)
    draws = sum(game["winner"] == 0 for game in games)
    return {"config": config, "games": len(games), "wins": wins, "draws": draws,
            "losses": len(games) - wins - draws,
            "mean_move_seconds": statistics.mean(m["elapsed"] for m in calls),
            "max_move_seconds": max(m["elapsed"] for m in calls),
            "mean_depth": statistics.mean(m["stats"].get("depth", 0) for m in calls),
            "mean_nodes": statistics.mean(m["stats"].get("nodes", 0) for m in calls),
            "mean_plies": statistics.mean(g["plies"] for g in games),
            "failures": sum(g["failure"] is not None for g in games)}


def positions():
    """Fixed legal nonterminal snapshots, identical for every configuration."""
    result = []
    for n, k in ((5, 4), (7, 4), (9, 5), (15, 5)):
        board = [[0] * n for _ in range(n)]
        m = n // 2
        for r, c, p in ((m, m, 1), (m, m + 1, 2), (m - 1, m, 1),
                        (m + 1, m, 2), (m - 1, m - 1, 1), (m + 1, m + 1, 2)):
            board[r][c] = p
        result.append((n, k, board))
    return result


def measure_position(n, k, board, config, limit, max_depth):
    ai = GomokuAI(1, n, k).configure(config)
    ai.max_depth = max_depth
    before = [row[:] for row in board]
    start = time.perf_counter()
    move = ai.get_move(board, None, limit)
    elapsed = time.perf_counter() - start
    error = validate_move(move, board)
    assert error is None and board == before and elapsed < limit, (config, error, elapsed)
    return {"N": n, "K": k, "config": config, "move": move, "limit": limit,
            "max_depth": max_depth, "elapsed": elapsed, **ai.stats}


def run(args):
    results = {"seed": args.seed, "python": platform.python_version(),
               "platform": platform.platform(), "match_limit": args.time,
               "random_matches": [], "self_matches": [], "ablation_matches": [],
               "fixed_depth": [], "fixed_budget": [], "summaries": []}
    # 20 games as black and 20 as white for each of two N/K settings by default.
    for n, k in ((9, 4), (15, 5)):
        games = []
        for g in range(2 * args.games_per_side):
            labels = {1: "tt_extension", 2: "random"} if g % 2 == 0 else {1: "random", 2: "tt_extension"}
            games.append(play_game(n, k, labels, args.time, args.seed + 1000 * n + g))
        results["random_matches"].extend(games)
        summary = {"N": n, "K": k, **summarize(games, "tt_extension")}
        results["summaries"].append(summary)
        print("random", summary, flush=True)
        games = [play_game(n, k, {1: "tt_extension", 2: "tt_extension"}, args.time,
                           args.seed + 2000 * n + g) for g in range(args.self_games)]
        results["self_matches"].extend(games)
        print("self", {"N": n, "K": k, "games": len(games),
                        "black_wins": sum(g["winner"] == 1 for g in games),
                        "white_wins": sum(g["winner"] == 2 for g in games),
                        "draws": sum(g["winner"] == 0 for g in games),
                        "mean_plies": statistics.mean(g["plies"] for g in games),
                        "failures": sum(g["failure"] is not None for g in games)}, flush=True)
    for n, k, board in positions():
        for config in CONFIGS:
            results["fixed_depth"].append(measure_position(n, k, board, config, 5.0, 4))
            for _ in range(args.repeats):
                results["fixed_budget"].append(measure_position(n, k, board, config, 0.1, 64))
        print("position", n, k, "completed", flush=True)
    for first, second in (("baseline", "tt"), ("baseline", "tt_extension"), ("tt", "tt_extension")):
        for g in range(args.ablation_games):
            labels = {1: first, 2: second} if g % 2 == 0 else {1: second, 2: first}
            game = play_game(9, 4, labels, args.time, args.seed + 4000 + g)
            results["ablation_matches"].append(game)
        print("ablation", first, second, "completed", flush=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    failures = [g for field in ("random_matches", "self_matches", "ablation_matches")
                for g in results[field] if g["failure"]]
    print("saved", args.output, "match failures", len(failures), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=float, default=0.05)
    parser.add_argument("--games-per-side", type=int, default=20)
    parser.add_argument("--self-games", type=int, default=6)
    parser.add_argument("--ablation-games", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    run(parser.parse_args())
