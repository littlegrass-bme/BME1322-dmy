"""Comprehensive paired self-play, ablation, and baseline match runner.

Supports:
- 0.2s smoke test (7 N,K configurations, 2 pairs each)
- 0.2s paired matrix (Old vs New across 7 N,K configurations)
- 1.0s representative paired matrix ((5,3), (11,6), (15,5), (15,15) 10 pairs each)
- PN Shared Budget independent ablation (FastON+SharedOFF vs FastON+SharedON)
- RandomAI baseline matches (>=20 games, balanced colors)
- Self-play matches (submitted default vs itself)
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

ROOT = Path(__file__).resolve().parents[1]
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
        # All other cells
        remaining = [(r, c) for r in range(n) for c in range(n)
                     if (r, c) != (center, center) and (r, c) not in choices]
        rng_rem = random.Random(seed + 2)
        rng_rem.shuffle(remaining)
        choices += remaining
    return [((center, center), white) for white in choices[:pairs]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest():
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
        "sha256": {
            "gomoku_ai.py": _sha256(ROOT / "gomoku_ai.py"),
            "arena.py": _sha256(ROOT / "arena.py"),
            "random_ai.py": _sha256(ROOT / "random_ai.py"),
        }
    }


def play_game(n: int, k: int, limit: float, opening: tuple,
              black_profile: str, white_profile: str):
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
        1: {"elapsed_total": 0.0, "nodes_total": 0, "depths": [], "moves": 0},
        2: {"elapsed_total": 0.0, "nodes_total": 0, "depths": [], "moves": 0},
    }
    plies = 2
    winner, reason = 0, "board_full"
    for _ in range(n * n - 2):
        color = 1 if plies % 2 == 0 else 2
        move, elapsed, error = call_get_move(players[color], board, last[3 - color], limit)
        stats_by_color[color]["elapsed_total"] += elapsed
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
        if check_win(board, r, c, color, k):
            winner, reason = color, f"{k}_in_a_row"
            break

    return {
        "winner": winner,
        "reason": reason,
        "plies": plies,
        "black_profile": black_profile,
        "white_profile": white_profile,
        "stats_black": stats_by_color[1],
        "stats_white": stats_by_color[2],
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def run_paired_match(n: int, k: int, pairs: int, limit: float, seed: int,
                     profile_a: str, profile_b: str, checkpoint_path: Path | None = None):
    openings = opening_set(n, pairs, seed)
    results = []
    pair_scores_a = []

    # Check for existing checkpoint
    if checkpoint_path and checkpoint_path.is_file():
        try:
            cached = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if cached.get("N") == n and cached.get("K") == k and cached.get("pairs") == pairs:
                print(f"Resuming {n}x{n} K={k} from checkpoint: {checkpoint_path}", flush=True)
                return cached
        except Exception:
            pass

    for p_idx, opening in enumerate(openings):
        # Game 1: profile_a is Black, profile_b is White
        g1 = play_game(n, k, limit, opening, profile_a, profile_b)
        score_a_g1 = 1.0 if g1["winner"] == 1 else 0.5 if g1["winner"] == 0 else 0.0
        g1["score_a"] = score_a_g1
        g1["pair_index"] = p_idx
        g1["opening"] = opening
        results.append(g1)

        # Game 2: profile_b is Black, profile_a is White
        g2 = play_game(n, k, limit, opening, profile_b, profile_a)
        score_a_g2 = 1.0 if g2["winner"] == 2 else 0.5 if g2["winner"] == 0 else 0.0
        g2["score_a"] = score_a_g2
        g2["pair_index"] = p_idx
        g2["opening"] = opening
        results.append(g2)

        pair_score = (score_a_g1 + score_a_g2) / 2.0
        pair_scores_a.append(pair_score)

        if (p_idx + 1) % 5 == 0 or p_idx + 1 == pairs:
            print(f"[{n}x{n} K={k}] completed pairs {p_idx + 1}/{pairs}", flush=True)

    # Compute metrics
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
    a_nodes = 0
    a_depths = []
    b_moves = 0
    b_time = 0.0
    b_nodes = 0
    b_depths = []

    for g in results:
        if g["black_profile"] == profile_a:
            s_a = g["stats_black"]
            s_b = g["stats_white"]
        else:
            s_a = g["stats_white"]
            s_b = g["stats_black"]
        a_moves += s_a["moves"]
        a_time += s_a["elapsed_total"]
        a_nodes += s_a["nodes_total"]
        a_depths.extend(s_a["depths"])
        b_moves += s_b["moves"]
        b_time += s_b["elapsed_total"]
        b_nodes += s_b["nodes_total"]
        b_depths.extend(s_b["depths"])

    payload = {
        "N": n, "K": k, "pairs": pairs, "total_games": total_games,
        "profile_a": profile_a, "profile_b": profile_b,
        "limit": limit, "seed": seed,
        "wins_a": wins_a, "draws_a": draws_a, "losses_a": losses_a,
        "score_rate_a": score_rate_a,
        "bootstrap_95pct_ci": ci_95,
        "black_wins": black_wins, "white_wins": white_wins, "draws": draw_count,
        "avg_plies": sum(g["plies"] for g in results) / total_games if total_games else 0.0,
        "profile_a_stats": {
            "avg_time_per_move": a_time / a_moves if a_moves else 0.0,
            "avg_nodes_per_move": a_nodes / a_moves if a_moves else 0.0,
            "avg_depth": sum(a_depths) / len(a_depths) if a_depths else 0.0,
        },
        "profile_b_stats": {
            "avg_time_per_move": b_time / b_moves if b_moves else 0.0,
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
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


def run_experiment_suite(mode: str, output_root: Path):
    manifest = build_manifest()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"{mode}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs_matrix = [
        (5, 3), (7, 4), (9, 5), (11, 6), (15, 5), (15, 7), (15, 15)
    ]

    summary_rows = []
    suite_data = {"manifest": manifest, "mode": mode, "timestamp": stamp, "results": {}}

    if mode == "smoke":
        # 0.2s smoke test: 2 pairs per configuration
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
        # 0.2s formal paired matrix:
        # 5x3 20; 7x4 20; 9x5 20; 11x6 20; 15x5 40; 15x7 20; 15x15 10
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
        # 1.0s representative paired matrix: (5,3), (11,6), (15,5), (15,15) 10 pairs each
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
        # PN Shared Budget independent ablation:
        # FastON_SharedON vs FastON_SharedOFF on (5,3), (11,6), (15,5), (15,15) 10 pairs each (0.2s)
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
        # Submitted default vs RandomAI: (9,4) and (15,5), 20 games each (10 black, 10 white)
        print("=== RUNNING RANDOM AI BASELINE MATCHES (20 games each) ===", flush=True)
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
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "self_play":
        # Submitted default vs Submitted default: (9,4) and (15,5), 10 games each
        print("=== RUNNING SELF-PLAY MATCHES (10 games each) ===", flush=True)
        for n, k in [(9, 4), (15, 5)]:
            ck = out_dir / f"selfplay_n{n}_k{k}.json"
            res = run_paired_match(n, k, pairs=5, limit=0.2, seed=20260929,
                                   profile_a="submitted_default", profile_b="submitted_default", checkpoint_path=ck)
            suite_data["results"][f"{n}x{k}"] = res
            summary_rows.append({
                "N": n, "K": k, "games": 10, "limit": 0.2,
                "black_wins": res["black_wins"], "white_wins": res["white_wins"], "draws": res["draws"],
                "avg_plies": res["avg_plies"],
                "avg_move_time": res["profile_a_stats"]["avg_time_per_move"],
                "timeouts": res["anomalies"]["timeouts"],
                "illegal": res["anomalies"]["illegal"],
                "exceptions": res["anomalies"]["exceptions"],
            })

    elif mode == "verify_5s":
        # 5.0s protocol verification: 15x5 1 pair (2 games) at 5.0s/step
        print("=== RUNNING 5.0s PROTOCOL AND INTERFACE VERIFICATION ===", flush=True)
        ck = out_dir / "verify_5s_15x5.json"
        res = run_paired_match(15, 5, pairs=1, limit=5.0, seed=20260929,
                               profile_a="submitted_default", profile_b="submitted_default", checkpoint_path=ck)
        suite_data["results"]["15x5"] = res
        summary_rows.append({
            "N": 15, "K": 5, "games": 2, "limit": 5.0,
            "avg_move_time": res["profile_a_stats"]["avg_time_per_move"],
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
