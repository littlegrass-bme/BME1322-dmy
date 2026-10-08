"""Comprehensive paired self-play, ablation, and baseline match runner.

Supports:
- 0.2s smoke test (7 N,K configurations, 2 pairs each)
- 0.2s paired matrix (Old vs New across 7 N,K configurations)
- 1.0s representative paired matrix ((5,3), (11,6), (15,5), (15,15) 10 pairs each)
- PN Shared Budget independent ablation (FastON+SharedOFF vs FastON+SharedON)
- RandomAI baseline matches (>=20 games, balanced colors, fully seeded)
- Self-play matches (submitted default vs itself, combined stats)
- 5.0s protocol and time limit verification
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena import call_get_move, check_win, validate_move  # noqa: E402
from gomoku_ai import GomokuAI  # noqa: E402
import random_ai  # noqa: E402

OUTPUT_DEFAULT = Path(r"D:\大三上\人工智能\hw1\最终验证")

PROFILES = {
    "Old": {"type": "configured", "base": "B3", "fast_features": False, "shared_budget": False},
    "New": {"type": "configured", "base": "B3", "fast_features": True, "shared_budget": True},
    "FastON_SharedOFF": {"type": "configured", "base": "B3", "fast_features": True, "shared_budget": False},
    "FastON_SharedON": {"type": "configured", "base": "B3", "fast_features": True, "shared_budget": True},
    "submitted_default": {"type": "default"},
    "active_lines": {"type": "active_lines"},
    "random": {"type": "random"},
}


def make_ai(color: int, n: int, k: int, profile_name: str):
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile: {profile_name}")
    spec = PROFILES[profile_name]
    if spec["type"] == "random":
        return random_ai.GomokuAI(color, n, k)
    if spec["type"] == "default":
        ai = GomokuAI(color, n, k)
        ai.use_fast_move_features = True
        ai.use_pn_shared_budget = False
        return ai
    if spec["type"] == "active_lines":
        ai = GomokuAI(color, n, k)
        ai.enable_active_lines = True
        return ai
    # configured
    ai = GomokuAI(color, n, k).configure(spec["base"])
    ai.use_fast_move_features = spec["fast_features"]
    ai.use_pn_shared_budget = spec["shared_budget"]
    return ai


def opening_set(n: int, pairs: int, seed: int):
    center = n // 2
    inner = [(r, c) for r in range(center - 2, center + 3)
             for c in range(center - 2, center + 3)
             if 0 <= r < n and 0 <= c < n and (r, c) != (center, center)]
    rng = random.Random(seed)
    rng.shuffle(inner)
    choices = inner
    if pairs > len(inner):
        outer = [(r, c) for r in range(center - 3, center + 4)
                 for c in range(center - 3, center + 4)
                 if 0 <= r < n and 0 <= c < n and max(abs(r - center), abs(c - center)) == 3]
        rng_outer = random.Random(seed + 1)
        rng_outer.shuffle(outer)
        choices = inner + outer
    if pairs > len(choices):
        remaining = [(r, c) for r in range(n) for c in range(n)
                     if (r, c) != (center, center) and (r, c) not in choices]
        rng_rem = random.Random(seed + 2)
        rng_rem.shuffle(remaining)
        choices += remaining
    if pairs > len(choices) and choices:
        repeats = (pairs + len(choices) - 1) // len(choices)
        choices = (choices * repeats)[:pairs]
    return [((center, center), white) for white in choices[:pairs]]


def _sha256(path: Path) -> str:
    # Normalizes newlines to LF for consistent checksum
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def build_manifest(profile_a: str | None = None, profile_b: str | None = None):
    try:
        commit = subprocess.run(["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True,
                                encoding="utf-8", errors="replace").stdout.strip()
    except Exception:
        commit = None
    try:
        dirty = bool(subprocess.run(["git", "-C", str(ROOT.parent), "status", "--porcelain"],
                                    check=True, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace").stdout.strip())
    except Exception:
        dirty = None
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profiles": {
            "profile_a": PROFILES.get(profile_a) if profile_a else None,
            "profile_b": PROFILES.get(profile_b) if profile_b else None,
        },
        "sha256": {
            "gomoku_ai.py": _sha256(ROOT / "gomoku_ai.py"),
            "arena.py": _sha256(ROOT / "arena.py"),
            "random_ai.py": _sha256(ROOT / "random_ai.py"),
            "match_validation.py": _sha256(Path(__file__).resolve()),
        }
    }


def play_game(n: int, k: int, limit: float, opening: tuple,
              black_profile: str, white_profile: str,
              game_seed: int | None = None):
    """Plays one game, explicitly setting the global RNG seed if provided (for RandomAI reproducibility)."""
    if game_seed is not None:
        random.seed(game_seed)

    board = [[0] * n for _ in range(n)]
    black_open, white_open = opening
    board[black_open[0]][black_open[1]] = 1
    board[white_open[0]][white_open[1]] = 2
    last = {1: black_open, 2: white_open}
    players = {
        1: make_ai(1, n, k, black_profile),
        2: make_ai(2, n, k, white_profile),
    }
    stats_by_color = {
        1: {"elapsed_total": 0.0, "max_elapsed": 0.0, "nodes_total": 0, "depths": [], "moves": 0},
        2: {"elapsed_total": 0.0, "max_elapsed": 0.0, "nodes_total": 0, "depths": [], "moves": 0},
    }
    move_history = [
        {"ply": 1, "color": 1, "move": list(black_open), "elapsed": 0.0},
        {"ply": 2, "color": 2, "move": list(white_open), "elapsed": 0.0},
    ]
    plies = 2
    winner, reason = 0, "board_full"
    for _ in range(n * n - 2):
        color = 1 if plies % 2 == 0 else 2
        move, elapsed, error = call_get_move(players[color], board, last[3 - color], limit)
        stats_by_color[color]["elapsed_total"] += elapsed
        stats_by_color[color]["max_elapsed"] = max(stats_by_color[color]["max_elapsed"], elapsed)
        stats_by_color[color]["moves"] += 1
        if hasattr(players[color], "stats"):
            stats_by_color[color]["nodes_total"] += players[color].stats.get("nodes", 0)
            stats_by_color[color]["depths"].append(players[color].stats.get("depth", 0))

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
        move_history.append({"ply": plies, "color": color, "move": [r, c], "elapsed": elapsed})
        if check_win(board, r, c, color, k):
            winner, reason = color, f"{k}_in_a_row"
            break

    return {
        "winner": winner,
        "reason": reason,
        "plies": plies,
        "game_seed": game_seed,
        "black_profile": black_profile,
        "white_profile": white_profile,
        "stats_black": stats_by_color[1],
        "stats_white": stats_by_color[2],
        "move_history": move_history,
        "final_board": [row[:] for row in board],
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def run_paired_match(n: int, k: int, pairs: int, limit: float, seed: int,
                     profile_a: str, profile_b: str, checkpoint_path: Path | None = None):
    openings = opening_set(n, pairs, seed)
    results = []
    pair_scores_a = []
    start_pair = 0

    # Strict checkpoint verification to prevent configuration cross-talk
    if checkpoint_path and checkpoint_path.is_file():
        try:
            cached = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if (cached.get("N") == n and cached.get("K") == k and
                cached.get("limit") == limit and cached.get("seed") == seed and
                cached.get("profile_a") == profile_a and cached.get("profile_b") == profile_b):
                if cached.get("pairs") == pairs and len(cached.get("games", [])) == 2 * pairs:
                    print(f"Resuming complete {n}x{n} K={k} from checkpoint: {checkpoint_path}", flush=True)
                    return cached
                # Partial checkpoint
                cached_games = cached.get("games", [])
                completed_pairs = len(cached_games) // 2
                if completed_pairs > 0 and completed_pairs < pairs:
                    results = cached_games[: completed_pairs * 2]
                    pair_scores_a = cached.get("pair_scores_a", [])[:completed_pairs]
                    start_pair = completed_pairs
                    print(f"Resuming {n}x{n} K={k} from pair {start_pair}/{pairs}", flush=True)
        except Exception:
            pass

    for p_idx in range(start_pair, pairs):
        opening = openings[p_idx]
        seed_g1 = seed + p_idx * 1000 + 1
        seed_g2 = seed + p_idx * 1000 + 2

        # Game 1: profile_a is Black, profile_b is White
        g1 = play_game(n, k, limit, opening, profile_a, profile_b, game_seed=seed_g1)
        score_a_g1 = 1.0 if g1["winner"] == 1 else 0.5 if g1["winner"] == 0 else 0.0
        g1["score_a"] = score_a_g1
        g1["pair_index"] = p_idx
        g1["opening"] = opening
        results.append(g1)

        # Game 2: profile_b is Black, profile_a is White
        g2 = play_game(n, k, limit, opening, profile_b, profile_a, game_seed=seed_g2)
        score_a_g2 = 1.0 if g2["winner"] == 2 else 0.5 if g2["winner"] == 0 else 0.0
        g2["score_a"] = score_a_g2
        g2["pair_index"] = p_idx
        g2["opening"] = opening
        results.append(g2)

        pair_score = (score_a_g1 + score_a_g2) / 2.0
        pair_scores_a.append(pair_score)

        # Atomic incremental checkpoint after every completed pair
        if checkpoint_path:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temp_payload = {
                "N": n, "K": k, "pairs": pairs, "completed_pairs": p_idx + 1,
                "profile_a": profile_a, "profile_b": profile_b,
                "limit": limit, "seed": seed,
                "pair_scores_a": pair_scores_a,
                "games": results,
            }
            checkpoint_path.write_text(json.dumps(temp_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if (p_idx + 1) % 5 == 0 or p_idx + 1 == pairs:
            print(f"[{n}x{n} K={k}] completed pairs {p_idx + 1}/{pairs}", flush=True)

    # Compute final metrics
    wins_a = sum(g["score_a"] == 1.0 for g in results)
    draws_a = sum(g["score_a"] == 0.5 for g in results)
    losses_a = sum(g["score_a"] == 0.0 for g in results)
    total_games = len(results)
    score_rate_a = (wins_a + 0.5 * draws_a) / total_games if total_games else 0.0

    # Bootstrap 95% CI on pairs
    rng = random.Random(seed + 100)
    boot_means = [
        sum(rng.choice(pair_scores_a) for _ in range(pairs)) / pairs
        for _ in range(5000)
    ]
    ci_95 = [percentile(boot_means, 0.025), percentile(boot_means, 0.975)]

    # Black vs White stats
    black_wins = sum(g["winner"] == 1 for g in results)
    white_wins = sum(g["winner"] == 2 for g in results)
    draw_count = sum(g["winner"] == 0 for g in results)

    # Move metrics for A and B
    a_moves = 0
    a_time = 0.0
    a_max_time = 0.0
    a_nodes = 0
    a_depths = []
    b_moves = 0
    b_time = 0.0
    b_max_time = 0.0
    b_nodes = 0
    b_depths = []

    # All moves combined across both players (for self-play and global averages)
    total_all_moves = 0
    total_all_time = 0.0

    is_self_play = (profile_a == profile_b)

    for g in results:
        total_all_moves += g["stats_black"]["moves"] + g["stats_white"]["moves"]
        total_all_time += g["stats_black"]["elapsed_total"] + g["stats_white"]["elapsed_total"]

        if is_self_play:
            # Both Black and White are the same algorithm
            for s in (g["stats_black"], g["stats_white"]):
                a_moves += s["moves"]
                a_time += s["elapsed_total"]
                a_max_time = max(a_max_time, s["max_elapsed"])
                a_nodes += s["nodes_total"]
                a_depths.extend(s["depths"])
                b_moves += s["moves"]
                b_time += s["elapsed_total"]
                b_max_time = max(b_max_time, s["max_elapsed"])
                b_nodes += s["nodes_total"]
                b_depths.extend(s["depths"])
        else:
            if g["black_profile"] == profile_a:
                s_a = g["stats_black"]
                s_b = g["stats_white"]
            else:
                s_a = g["stats_white"]
                s_b = g["stats_black"]
            a_moves += s_a["moves"]
            a_time += s_a["elapsed_total"]
            a_max_time = max(a_max_time, s_a["max_elapsed"])
            a_nodes += s_a["nodes_total"]
            a_depths.extend(s_a["depths"])
            b_moves += s_b["moves"]
            b_time += s_b["elapsed_total"]
            b_max_time = max(b_max_time, s_b["max_elapsed"])
            b_nodes += s_b["nodes_total"]
            b_depths.extend(s_b["depths"])

    payload = {
        "N": n, "K": k, "pairs": pairs, "total_games": total_games,
        "profile_a": profile_a, "profile_b": profile_b,
        "limit": limit, "seed": seed,
        "wins_a": wins_a, "draws_a": draws_a, "losses_a": losses_a,
        "score_rate_a": score_rate_a,
        "bootstrap_95pct_ci": ci_95,
        "pair_scores_a": pair_scores_a,
        "black_wins": black_wins, "white_wins": white_wins, "draws": draw_count,
        "avg_plies": sum(g["plies"] for g in results) / total_games if total_games else 0.0,
        "combined_both_players": {
            "total_moves": total_all_moves,
            "total_time": total_all_time,
            "avg_time_per_move": total_all_time / total_all_moves if total_all_moves else 0.0,
        },
        "profile_a_stats": {
            "moves": a_moves,
            "avg_time_per_move": a_time / a_moves if a_moves else 0.0,
            "max_time_per_move": a_max_time,
            "avg_nodes_per_move": a_nodes / a_moves if a_moves else 0.0,
            "avg_depth": sum(a_depths) / len(a_depths) if a_depths else 0.0,
        },
        "profile_b_stats": {
            "moves": b_moves,
            "avg_time_per_move": b_time / b_moves if b_moves else 0.0,
            "max_time_per_move": b_max_time,
            "avg_nodes_per_move": b_nodes / b_moves if b_moves else 0.0,
            "avg_depth": sum(b_depths) / len(b_depths) if b_depths else 0.0,
        },
        "anomalies": {
            "timeouts": sum("timeout" in g["reason"] for g in results),
            "illegal": sum(g["reason"].startswith("illegal") for g in results),
            "exceptions": sum("exception" in g["reason"] for g in results),
        },
        "games": results,
    }

    if checkpoint_path:
        checkpoint_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


def run_experiment_suite(mode: str, output_root: Path):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"{mode}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs_matrix = [
        (5, 3), (7, 4), (9, 5), (11, 6), (15, 5), (15, 7), (15, 15)
    ]

    summary_rows = []
    suite_data = {"mode": mode, "timestamp": stamp, "results": {}}

    if mode == "smoke":
        manifest = build_manifest(profile_a="New", profile_b="Old")
        suite_data["manifest"] = manifest
        print("=== RUNNING 0.2s SMOKE TEST (2 pairs each) ===", flush=True)
        for n, k in configs_matrix:
            ck = out_dir / f"smoke_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=2, limit=0.2, seed=20260929,
                                   profile_a="New", profile_b="Old", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "pairs": 2, "limit": 0.2,
                "W": res["wins_a"], "D": res["draws_a"], "L": res["losses_a"],
                "score_rate": res["score_rate_a"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "paired_02":
        manifest = build_manifest(profile_a="New", profile_b="Old")
        suite_data["manifest"] = manifest
        pair_counts = {
            (5, 3): 20, (7, 4): 20, (9, 5): 20, (11, 6): 20,
            (15, 5): 40, (15, 7): 20, (15, 15): 10
        }
        print("=== RUNNING 0.2s FORMAL PAIRED MATRIX ===", flush=True)
        for (n, k), pairs in pair_counts.items():
            ck = out_dir / f"paired02_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=pairs, limit=0.2, seed=20260929,
                                   profile_a="New", profile_b="Old", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "pairs": pairs, "limit": 0.2,
                "W": res["wins_a"], "D": res["draws_a"], "L": res["losses_a"],
                "score_rate": res["score_rate_a"],
                "ci_low": res["bootstrap_95pct_ci"][0],
                "ci_high": res["bootstrap_95pct_ci"][1],
                "depth_new": res["profile_a_stats"]["avg_depth"],
                "depth_old": res["profile_b_stats"]["avg_depth"],
                "depth_delta": res["profile_a_stats"]["avg_depth"] - res["profile_b_stats"]["avg_depth"],
                "avg_plies": res["avg_plies"],
                "black_wins": res["black_wins"], "white_wins": res["white_wins"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "paired_10":
        manifest = build_manifest(profile_a="New", profile_b="Old")
        suite_data["manifest"] = manifest
        configs_1s = [(5, 3), (11, 6), (15, 5), (15, 15)]
        print("=== RUNNING 1.0s REPRESENTATIVE PAIRED MATRIX (10 pairs each) ===", flush=True)
        for n, k in configs_1s:
            ck = out_dir / f"paired10_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=10, limit=1.0, seed=20260929,
                                   profile_a="New", profile_b="Old", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "pairs": 10, "limit": 1.0,
                "W": res["wins_a"], "D": res["draws_a"], "L": res["losses_a"],
                "score_rate": res["score_rate_a"],
                "ci_low": res["bootstrap_95pct_ci"][0],
                "ci_high": res["bootstrap_95pct_ci"][1],
                "depth_new": res["profile_a_stats"]["avg_depth"],
                "depth_old": res["profile_b_stats"]["avg_depth"],
                "depth_delta": res["profile_a_stats"]["avg_depth"] - res["profile_b_stats"]["avg_depth"],
                "avg_plies": res["avg_plies"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "ablation_pn":
        manifest = build_manifest(profile_a="FastON_SharedON", profile_b="FastON_SharedOFF")
        suite_data["manifest"] = manifest
        configs_ablation = [(5, 3), (11, 6), (15, 5), (15, 15)]
        print("=== RUNNING PN SHARED BUDGET INDEPENDENT ABLATION ===", flush=True)
        for n, k in configs_ablation:
            ck = out_dir / f"ablation_pn_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=10, limit=0.2, seed=20260929,
                                   profile_a="FastON_SharedON", profile_b="FastON_SharedOFF", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "pairs": 10, "limit": 0.2,
                "W": res["wins_a"], "D": res["draws_a"], "L": res["losses_a"],
                "score_rate": res["score_rate_a"],
                "ci_low": res["bootstrap_95pct_ci"][0],
                "ci_high": res["bootstrap_95pct_ci"][1],
                "depth_on": res["profile_a_stats"]["avg_depth"],
                "depth_off": res["profile_b_stats"]["avg_depth"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "random_ai":
        manifest = build_manifest(profile_a="submitted_default", profile_b="random")
        suite_data["manifest"] = manifest
        print("=== RUNNING RANDOM AI BASELINE MATCHES (20 games each, fully seeded) ===", flush=True)
        for n, k in [(9, 4), (15, 5)]:
            ck = out_dir / f"random_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=10, limit=0.2, seed=20260929,
                                   profile_a="submitted_default", profile_b="random", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "games": 20, "limit": 0.2,
                "W": res["wins_a"], "D": res["draws_a"], "L": res["losses_a"],
                "score_rate": res["score_rate_a"],
                "avg_move_time": res["profile_a_stats"]["avg_time_per_move"],
                "max_move_time": res["profile_a_stats"]["max_time_per_move"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "self_play":
        manifest = build_manifest(profile_a="submitted_default", profile_b="submitted_default")
        suite_data["manifest"] = manifest
        print("=== RUNNING SELF-PLAY MATCHES (10 games each, combined stats) ===", flush=True)
        for n, k in [(9, 4), (15, 5)]:
            ck = out_dir / f"selfplay_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=5, limit=0.2, seed=20260929,
                                   profile_a="submitted_default", profile_b="submitted_default", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "games": 10, "limit": 0.2,
                "black_wins": res["black_wins"], "white_wins": res["white_wins"], "draws": res["draws"],
                "avg_plies": res["avg_plies"],
                "avg_move_time": res["combined_both_players"]["avg_time_per_move"],
                "max_move_time": res["profile_a_stats"]["max_time_per_move"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "verify_5s":
        manifest = build_manifest(profile_a="submitted_default", profile_b="submitted_default")
        suite_data["manifest"] = manifest
        print("=== RUNNING 5.0s PROTOCOL AND INTERFACE VERIFICATION ===", flush=True)
        ck = out_dir / "verify_5s_15x5.json"
        res = run_paired_match(15, 5, pairs=1, limit=5.0, seed=20260929,
                               profile_a="submitted_default", profile_b="submitted_default", checkpoint_path=ck)
        suite_data["results"]["15x5"] = res
        summary_rows.append({
            "N": 15, "K": 5, "games": 2, "limit": 5.0,
            "avg_move_time": res["combined_both_players"]["avg_time_per_move"],
            "max_move_time": res["profile_a_stats"]["max_time_per_move"],
            "avg_depth": res["profile_a_stats"]["avg_depth"],
            "avg_plies": res["avg_plies"],
            "timeouts": res["anomalies"]["timeouts"],
            "illegal": res["anomalies"]["illegal"],
            "exceptions": res["anomalies"]["exceptions"],
        })

    # Save summary files
    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "suite_data.json").write_text(json.dumps(suite_data, indent=2, ensure_ascii=False), encoding="utf-8")
    if summary_rows:
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            fieldnames = list(summary_rows[0].keys())
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"Suite {mode} finished. Directory: {out_dir}", flush=True)
    return out_dir, summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[
        "smoke", "paired_02", "paired_10", "ablation_pn", "random_ai", "self_play", "verify_5s", "all"
    ], default="smoke")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()

    if args.mode == "all":
        modes = ["smoke", "paired_02", "paired_10", "ablation_pn", "random_ai", "self_play", "verify_5s"]
    else:
        modes = [args.mode]

    for m in modes:
        run_experiment_suite(m, args.output_root)


if __name__ == "__main__":
    main()
