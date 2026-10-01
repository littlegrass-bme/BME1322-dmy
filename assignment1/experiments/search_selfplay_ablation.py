"""Paired, color-swapped self-play for optional search optimizations.

The generated openings are match initial conditions, never AI responses.
Raw results default to the repository's ignored local benchmark directory.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena import call_get_move, check_win, validate_move  # noqa: E402
from gomoku_ai import GomokuAI  # noqa: E402


def opening_set(n, pairs, seed):
    maximum = 48 if n >= 7 else 24
    if n < 5 or not 1 <= pairs <= maximum:
        raise ValueError(f"Require N >= 5 and 1 <= pairs <= {maximum}")
    center = n // 2
    inner = [(r, c) for r in range(center - 2, center + 3)
             for c in range(center - 2, center + 3)
             if (r, c) != (center, center)]
    random.Random(seed).shuffle(inner)
    choices = inner
    if pairs > 24:
        outer = [(r, c) for r in range(center - 3, center + 4)
                 for c in range(center - 3, center + 4)
                 if max(abs(r - center), abs(c - center)) == 3]
        random.Random(seed + 1).shuffle(outer)
        choices += outer
    return [((center, center), white) for white in choices[:pairs]]


def new_ai(color, n, k, config, fast_features, variant_flag=None,
           common_pn_shared_budget=False):
    ai = GomokuAI(color, n, k).configure(config)
    ai.use_fast_move_features = fast_features
    ai.use_pn_shared_budget = common_pn_shared_budget
    if variant_flag is not None:
        setattr(ai, variant_flag, True)
    return ai


def play_one(n, k, limit, opening, config, fast_features, variant_flag,
             variant_color, common_pn_shared_budget=False):
    board = [[0] * n for _ in range(n)]
    black_open, white_open = opening
    board[black_open[0]][black_open[1]] = 1
    board[white_open[0]][white_open[1]] = 2
    last = {1: black_open, 2: white_open}
    players = {
        color: new_ai(color, n, k, config, fast_features,
                      variant_flag if color == variant_color else None,
                      common_pn_shared_budget)
        for color in (1, 2)
    }
    elapsed_by_color = {1: 0.0, 2: 0.0}
    nodes_by_color = {1: 0, 2: 0}
    max_depth_by_color = {1: 0, 2: 0}
    lmr_reductions_by_color = {1: 0, 2: 0}
    lmr_researches_by_color = {1: 0, 2: 0}
    plies = 2
    winner, reason = 0, "board_full"
    for _ in range(n * n - 2):
        color = 1 if plies % 2 == 0 else 2
        move, elapsed, error = call_get_move(players[color], board, last[3 - color], limit)
        elapsed_by_color[color] += elapsed
        if error is not None:
            winner, reason = 3 - color, error
            break
        invalid = validate_move(move, board)
        if invalid is not None:
            winner, reason = 3 - color, f"illegal: {invalid}"
            break
        r, c = move
        board[r][c] = color
        last[color] = (r, c)
        plies += 1
        nodes_by_color[color] += players[color].stats.get("nodes", 0)
        max_depth_by_color[color] = max(max_depth_by_color[color],
                                        players[color].stats.get("depth", 0))
        lmr_reductions_by_color[color] += players[color].stats.get("lmr_reductions", 0)
        lmr_researches_by_color[color] += players[color].stats.get("lmr_researches", 0)
        if check_win(board, r, c, color, k):
            winner, reason = color, "connect_k"
            break
    return {
        "winner": winner, "reason": reason, "plies": plies,
        "variant_color": variant_color,
        "variant_score": 0.5 if winner == 0 else float(winner == variant_color),
        "elapsed_by_color": elapsed_by_color,
        "nodes_by_color": nodes_by_color,
        "max_depth_by_color": max_depth_by_color,
        "lmr_reductions_by_color": lmr_reductions_by_color,
        "lmr_researches_by_color": lmr_researches_by_color,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def run(n, k, pairs, limit, seed, config, fast_features, variant_flag,
        bootstrap_samples=5000, common_pn_shared_budget=False):
    if not 3 <= k <= n or limit <= 0 or bootstrap_samples < 1:
        raise ValueError("Require 3 <= K <= N, positive time and samples")
    openings = opening_set(n, pairs, seed)
    games = []
    pair_scores = []
    for index, opening in enumerate(openings):
        results = []
        for variant_color in (1, 2):
            result = play_one(n, k, limit, opening, config, fast_features,
                              variant_flag, variant_color,
                              common_pn_shared_budget)
            result.update({"opening_id": index, "opening": opening})
            games.append(result)
            results.append(result)
        pair_scores.append(sum(item["variant_score"] for item in results) / 2)
        if (index + 1) % 5 == 0 or index + 1 == pairs:
            print(f"completed_pairs={index + 1}/{pairs}", flush=True)
    rng = random.Random(seed + 1)
    bootstrap = [sum(rng.choice(pair_scores) for _ in pair_scores) / pairs
                 for _ in range(bootstrap_samples)]
    try:
        commit = subprocess.run(["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    wins = sum(game["variant_score"] == 1 for game in games)
    draws = sum(game["variant_score"] == 0.5 for game in games)
    losses = len(games) - wins - draws
    return {
        "git_commit": commit, "N": n, "K": k, "pairs": pairs,
        "games_count": len(games), "seconds_per_move": limit,
        "opening_seed": seed, "base_config": config,
        "fast_features": fast_features, "variant_flag": variant_flag,
        "common_pn_shared_budget": common_pn_shared_budget,
        "wins": wins, "draws": draws, "losses": losses,
        "score_rate": (wins + 0.5 * draws) / len(games),
        "paired_bootstrap_95pct": [percentile(bootstrap, 0.025),
                                    percentile(bootstrap, 0.975)],
        "timeouts": sum("timeout" in game["reason"] for game in games),
        "illegal_moves": sum(game["reason"].startswith("illegal") for game in games),
        "crashes": sum("exception" in game["reason"] for game in games),
        "games": games,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=int, default=9)
    parser.add_argument("--win", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--time", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--config", choices=("B0", "B1", "B2", "B3"), default="B3")
    parser.add_argument("--fast-features", action="store_true")
    parser.add_argument("--common-pn-shared-budget", action="store_true")
    parser.add_argument("--variant-flag", choices=("use_pn_shared_budget", "use_lmr"),
                        required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "_local_benchmark" / "results"
                        / "search_selfplay_ablation.json")
    args = parser.parse_args(argv)
    result = run(args.board, args.win, args.pairs, args.time, args.seed,
                 args.config, args.fast_features, args.variant_flag,
                 args.bootstrap_samples, args.common_pn_shared_budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"games={result['games_count']} W/D/L={result['wins']}/{result['draws']}/{result['losses']} "
          f"score={result['score_rate']:.3f} CI={result['paired_bootstrap_95pct']} "
          f"timeouts={result['timeouts']} illegal={result['illegal_moves']} "
          f"crashes={result['crashes']} saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
