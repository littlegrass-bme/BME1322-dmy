"""Small, reproducible B0-B4 module ablation runner.

This runner is intentionally separate from the official three-mode N x K matrix.
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import call_get_move, check_win, validate_move
from gomoku_ai import GomokuAI, _Position
from random_ai import GomokuAI as RandomAI

CONFIGS = ("B0", "B1", "B2", "B3", "B4")


def play_game(n, k, config, ai_color, limit, seed):
    random.seed(seed)
    board = [[0] * n for _ in range(n)]
    ai = GomokuAI(ai_color, n, k).configure(config)
    random_ai = RandomAI(3 - ai_color, n, k)
    players = {ai_color: ai, 3 - ai_color: random_ai}
    move_records = []
    winner, failure = 0, None
    for ply in range(n * n):
        player = ply % 2 + 1
        before = [row[:] for row in board]
        move, elapsed, error = call_get_move(players[player], board, None, limit)
        error = error or validate_move(move, board)
        if board != before:
            error = error or "input board mutated"
        if elapsed > limit:
            error = error or "time limit exceeded"
        stats = dict(getattr(players[player], "stats", {})) if player == ai_color else {}
        move_records.append({"player": player, "move": move, "elapsed": elapsed,
                             "stats": stats, "error": error})
        if error:
            winner, failure = 3 - player, error
            break
        r, c = move
        board[r][c] = player
        if check_win(board, r, c, player, k):
            winner = player
            break
    ai_win = winner == ai_color
    return {"N": n, "K": k, "config": config, "seed": seed,
            "ai_color": ai_color, "winner": winner,
            "result": "win" if ai_win else "draw" if winner == 0 else "loss",
            "plies": len(move_records), "failure": failure, "moves": move_records}


def summarize(games, config):
    ai_moves = [m for g in games for m in g["moves"] if m["player"] == g["ai_color"]]
    elapsed = [m["elapsed"] for m in ai_moves]
    first_six = [m for g in games for index, m in enumerate(g["moves"])
                 if index < 6 and m["player"] == g["ai_color"]]
    return {"config": config, "games": len(games),
            "wins": sum(g["result"] == "win" for g in games),
            "draws": sum(g["result"] == "draw" for g in games),
            "losses": sum(g["result"] == "loss" for g in games),
            "win_rate": sum(g["result"] == "win" for g in games) / len(games),
            "mean_move_time": statistics.mean(elapsed) if elapsed else 0.0,
            "max_move_time": max(elapsed, default=0.0),
            "mean_depth": statistics.mean(m["stats"].get("depth", 0) for m in ai_moves) if ai_moves else 0.0,
            "mean_nodes": statistics.mean(m["stats"].get("nodes", 0) for m in ai_moves) if ai_moves else 0.0,
            "mean_first_six_move_time": statistics.mean(m["elapsed"] for m in first_six) if first_six else 0.0,
            "mean_plies": statistics.mean(g["plies"] for g in games),
            "timeouts": sum(bool(m["stats"].get("timed_out")) for m in ai_moves),
            "failures": sum(g["failure"] is not None for g in games),
            "book_lookups": sum(m["stats"].get("book_lookups", 0) for m in ai_moves),
            "book_hits": sum(m["stats"].get("book_hits", 0) for m in ai_moves),
            "book_lookup_seconds": sum(m["stats"].get("book_lookup_seconds", 0.0) for m in ai_moves),
            "total_plies": sum(g["plies"] for g in games)}


def targeted_checks(limit):
    """Compact module-specific diagnostics alongside the Random ablation."""
    result = {"tt_fixed_position": [], "threat_extension_horizon": {},
              "progressive_neighborhood": {}, "opening_book_lookup": {}}

    # Same fixed position/depth/value with TT on and off.
    n, k = 7, 5
    board = [[0] * n for _ in range(n)]
    board[3][3], board[3][4], board[0][0], board[6][6] = 1, 2, 1, 2
    tt_ai = None
    for config in ("B0", "B1"):
        ai = GomokuAI(1, n, k).configure(config)
        ai._deadline = time.perf_counter() + 5.0
        ai.stats = {"nodes": 0, "cutoffs": 0, "tt_hits": 0, "tt_stores": 0, "extensions": 0}
        position = _Position(ai, board)
        start = time.perf_counter()
        score = ai._alphabeta(position, 3, -float("inf"), float("inf"), 1, None, 0)
        entry = {"config": config, "depth": 3,
            "score": score, "nodes": ai.stats["nodes"], "tt_hits": ai.stats.get("tt_hits", 0),
            "tt_stores": ai.stats.get("tt_stores", 0), "elapsed": time.perf_counter() - start}
        if config == "B1":
            ai.stats = {"nodes": 0, "cutoffs": 0, "tt_hits": 0, "tt_stores": 0, "extensions": 0}
            repeat = ai._alphabeta(position, 3, -float("inf"), float("inf"), 1, None, 0)
            entry["repeat_nodes"] = ai.stats["nodes"]
            entry["repeat_hits"] = ai.stats["tt_hits"]
            entry["repeat_score"] = repeat
        result["tt_fixed_position"].append(entry)
        ai._deadline = float("inf")

    # Reuse the tactical horizon fixture in test_gomoku.py.
    board = [[0] * 5 for _ in range(5)]
    board[0][0:2] = [1, 1]
    ai = GomokuAI(2, 5, 3).configure("B2")
    position = _Position(ai, board)
    ai.stats = {"nodes": 0, "cutoffs": 0, "extensions": 0}
    ai._deadline = time.perf_counter() + 5.0
    extended_score = ai._alphabeta(position, 0, -float("inf"), float("inf"), 2, None, 0, 1)
    result["threat_extension_horizon"] = {"extended_score": extended_score,
        "static_score": ai.evaluate(position, 2), "extensions": ai.stats["extensions"]}
    ai._deadline = float("inf")

    # Compare old R2 candidate generation and PN's R1 + shallow R2 sample.
    pn_board = [[0] * 7 for _ in range(7)]
    for r, c, player in ((3, 3, 1), (3, 4, 2), (2, 3, 1), (4, 4, 2)):
        pn_board[r][c] = player
    base_ai = GomokuAI(1, 7, 4).configure("B2")
    base_ai._deadline = time.perf_counter() + 5.0
    base_ai.stats = {"nodes": 0, "cutoffs": 0}
    base_position = _Position(base_ai, pn_board)
    old_moves = base_ai.generate_candidates(base_position, 1)
    base_ai._deadline = float("inf")
    pn_ai = GomokuAI(1, 7, 4).configure("B3")
    pn_ai._deadline = time.perf_counter() + 5.0
    pn_ai.stats = {"nodes": 0, "cutoffs": 0, "pn_tier0_candidates": 0,
                   "pn_tier1_candidates": 0, "pn_tier2_candidates": 0}
    pn_position = _Position(pn_ai, pn_board)
    pn_moves, tier_counts, _ = pn_ai._generate_progressive_candidates(pn_position, 1, False)
    pn_ai._deadline = float("inf")
    result["progressive_neighborhood"] = {"old_candidate_count": len(old_moves),
        "progressive_candidate_count": len(pn_moves), "tier0_tier1_tier2": list(tier_counts),
        "shallow_r2_limit": 2}
    for config, ai_class in (("B2", GomokuAI), ("B3", GomokuAI)):
        ai = ai_class(1, 7, 4).configure(config)
        start = time.perf_counter()
        move = ai.get_move(pn_board, None, limit)
        result["progressive_neighborhood"].setdefault("search", []).append({
            "config": config, "move": list(move), "elapsed": time.perf_counter() - start,
            "depth": ai.stats.get("depth", 0), "nodes": ai.stats.get("nodes", 0)})

    try:
        from opening_book import OpeningBook
        book_path = GomokuAI(1, 15, 5).opening_book_path
        book = OpeningBook(book_path)
        opening = [[0] * 15 for _ in range(15)]
        opening[7][7] = 1
        start = time.perf_counter()
        lookup = book.lookup(opening, 2, 15, 5)
        result["opening_book_lookup"] = {"hit": lookup is not None,
            "move": list(lookup[0]) if lookup else None,
            "lookup_seconds": time.perf_counter() - start,
            "states": len(book.entries), "bytes": book_path.stat().st_size if book_path.exists() else 0}
    except (ImportError, OSError):
        result["opening_book_lookup"] = {"hit": False, "error": "book unavailable"}
    return result


def run(args):
    if args.games < 2 or args.games % 2:
        raise ValueError("--games must be an even integer >= 2")
    if args.time_limit <= 0:
        raise ValueError("--time-limit must be > 0")
    pairs = [(n, k) for n in args.boards for k in args.wins if 3 <= k <= n]
    if not pairs:
        raise ValueError("no legal N/K pairs")
    output = {"seed": args.seed, "games_per_pair_config": args.games,
              "time_limit": args.time_limit, "pairs": {}, "summaries": []}
    try:
        from opening_book import OpeningBook
        default_book = GomokuAI(1, 15, 5).opening_book_path
        output["opening_book"] = {"path": str(default_book),
                                  "states": len(OpeningBook(default_book).entries),
                                  "bytes": default_book.stat().st_size if default_book.exists() else 0}
    except (ImportError, OSError, AttributeError):
        output["opening_book"] = {"states": 0, "bytes": 0}
    failures = []
    output["targeted"] = targeted_checks(args.time_limit)
    for n, k in pairs:
        output["pairs"][f"{n}x{k}"] = {}
        for ci, config in enumerate(CONFIGS):
            games = []
            for g in range(args.games):
                color = 1 if g % 2 == 0 else 2
                seed = args.seed + n * 100000 + k * 1000 + ci * 100 + g
                game = play_game(n, k, config, color, args.time_limit, seed)
                games.append(game)
                if game["failure"]:
                    failures.append(game)
            summary = {"N": n, "K": k, **summarize(games, config)}
            output["pairs"][f"{n}x{k}"][config] = summary
            output["summaries"].append(summary)
            print(f"{n}x{k} {config}: W/D/L {summary['wins']}/{summary['draws']}/{summary['losses']}; "
                  f"mean={summary['mean_move_time']:.4f}s max={summary['max_move_time']:.4f}s "
                  f"depth={summary['mean_depth']:.2f} nodes={summary['mean_nodes']:.1f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# B0–B4 module ablation", "", "Ablation chain: B0 → B1 (+TT) → B2 (+Threat Extension) → B3 (+Progressive Neighborhood) → B4 (+offline opening book).", "",
             "| N | K | Config | W/D/L | Win rate | Mean s/move | Max s/move | First 6 mean s/move | Mean depth | Mean nodes | Mean plies | Timeouts | Failures | Book hits/lookups |", "|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|"]
    for row in output["summaries"]:
        lines.append(f"| {row['N']} | {row['K']} | {row['config']} | {row['wins']}/{row['draws']}/{row['losses']} | {row['win_rate']:.1%} | {row['mean_move_time']:.4f} | {row['max_move_time']:.4f} | {row['mean_first_six_move_time']:.4f} | {row['mean_depth']:.2f} | {row['mean_nodes']:.1f} | {row['mean_plies']:.1f} | {row['timeouts']} | {row['failures']} | {row['book_hits']}/{row['book_lookups']} |")
    target = output["targeted"]
    tt = {item["config"]: item for item in target["tt_fixed_position"]}
    pn = target["progressive_neighborhood"]
    ob = target["opening_book_lookup"]
    lines += ["", "## Targeted module checks", "",
              f"Fixed-depth TT position (depth 3): cold B0/B1 nodes={tt['B0']['nodes']}/{tt['B1']['nodes']}, scores={tt['B0']['score']:.3f}/{tt['B1']['score']:.3f}; repeated B1 nodes={tt['B1'].get('repeat_nodes', 0)}, hits={tt['B1'].get('repeat_hits', 0)}.",
              f"Threat Extension horizon fixture: {target['threat_extension_horizon']['extensions']} extension(s); extended score={target['threat_extension_horizon']['extended_score']:.3f}, static score={target['threat_extension_horizon']['static_score']:.3f}.",
              f"PN candidate fixture: old candidates={pn['old_candidate_count']}, progressive={pn['progressive_candidate_count']} (tiers 0/1/2={pn['tier0_tier1_tier2']}); B2/B3 moves and search counts are in JSON.",
              f"Opening book: {ob.get('states', 0)} states, {ob.get('bytes', 0)} bytes; direct lookup hit={ob.get('hit', False)}, lookup={ob.get('lookup_seconds', 0.0):.6f}s.",
              "", f"Seed base: {args.seed}; games/config/pair: {args.games}, evenly split by color; time limit: {args.time_limit}s.", f"Opening book file: {output['opening_book']['states']} states, {output['opening_book']['bytes']} bytes.", "", f"Detailed JSON: `{args.output.name}`.", ""]
    args.output.with_name("summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {args.output} and {args.output.with_name('summary.md')}; failures={len(failures)}")
    if failures:
        raise SystemExit(1)


def build_parser():
    parser = argparse.ArgumentParser(description="Run B0-B4 incremental Gomoku module ablations")
    parser.add_argument("--boards", type=int, nargs="+", default=[5, 7])
    parser.add_argument("--wins", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("ablation_smoke") / "results.json")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
