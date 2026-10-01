"""Bounded, full-legal-move horizon diagnostics for small connect-K boards."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve()
ASSIGNMENT = HERE.parents[1]
sys.path.insert(0, str(ASSIGNMENT))
from gomoku_ai import MATE  # noqa: E402
from experiments import search_optimization_ablation as soa  # noqa: E402
from experiments import final_validation as fv  # noqa: E402


def _winner_after_last(board, side_to_move, k, last_move):
    if last_move is None:
        return None
    previous = 3 - side_to_move
    r, c = last_move
    # Fast local check uses only the rule oracle helper, never the AI's windows.
    if soa._wins_at(board, r, c, previous, k):
        return previous
    return None


class IntervalOracle:
    """Exhaustive bounded negamax with sound value intervals in {-1,0,1}."""
    def __init__(self, n, k, node_budget=20000):
        self.n = n
        self.k = k
        self.node_budget = max(0, int(node_budget))
        self.nodes = 0
        self.cutoffs = 0
        self.cache = {}

    @staticmethod
    def _unknown():
        return (-1, 1)

    def _solve(self, board, side, remaining, last_move):
        winner = _winner_after_last(board, side, self.k, last_move)
        if winner is not None:
            value = 1 if winner == side else -1
            return (value, value)
        empty = [(r, c) for r in range(self.n) for c in range(self.n) if board[r][c] == 0]
        if not empty:
            return (0, 0)
        if remaining <= 0:
            self.cutoffs += 1
            return self._unknown()
        if self.nodes >= self.node_budget:
            self.cutoffs += 1
            return self._unknown()
        flat = tuple(value for row in board for value in row)
        key = (flat, side, remaining, self.n, self.k)
        if key in self.cache:
            return self.cache[key]
        self.nodes += 1
        lower, upper = -1, -1
        for r, c in empty:
            board[r][c] = side
            try:
                child_lower, child_upper = self._solve(board, 3 - side, remaining - 1, (r, c))
            finally:
                board[r][c] = 0
            move_lower, move_upper = -child_upper, -child_lower
            lower = max(lower, move_lower)
            upper = max(upper, move_upper)
            # A proved winning child fixes the maximizer's value exactly.
            if lower == 1:
                upper = 1
                break
        result = (lower, upper)
        self.cache[key] = result
        return result

    def analyze(self, board, side, depth, selected_move=None):
        if len(board) != self.n or any(len(row) != self.n for row in board):
            raise ValueError("board dimensions do not match oracle")
        if side not in (1, 2) or depth < 0:
            raise ValueError("side must be 1/2 and depth nonnegative")
        snapshot = [row[:] for row in board]
        legal = [(r, c) for r in range(self.n) for c in range(self.n) if board[r][c] == 0]
        if not legal:
            return {"bounds": [], "selected": None, "selection_status": "draw",
                    "nodes": self.nodes, "cutoffs": self.cutoffs, "board_unchanged": board == snapshot}
        moves = []
        for r, c in legal:
            board[r][c] = side
            try:
                child_lower, child_upper = self._solve(board, 3 - side, depth - 1, (r, c))
            finally:
                board[r][c] = 0
            moves.append({"move": [r, c], "lower": -child_upper, "upper": -child_lower})
        selected = None
        selection_status = "unknown"
        if selected_move is not None:
            selected = next((item for item in moves if tuple(item["move"]) == tuple(selected_move)), None)
            if selected is None:
                selection_status = "illegal_selected_move"
            else:
                best_lower = max(item["lower"] for item in moves)
                if selected["upper"] < best_lower:
                    selection_status = "proven_suboptimal"
                elif (selected["lower"] == selected["upper"]
                      and all(item["upper"] <= selected["lower"] for item in moves)):
                    selection_status = "proven_optimal"
        return {
            "bounds": moves,
            "selected": selected,
            "selection_status": selection_status,
            "best_proven_lower": max(item["lower"] for item in moves),
            "nodes": self.nodes,
            "cutoffs": self.cutoffs,
            "cache_entries": len(self.cache),
            "board_unchanged": board == snapshot,
        }


def _validate_snapshot(board, side, k, last_move):
    n = len(board)
    if not (3 <= k <= n) or any(len(row) != n for row in board):
        return False
    if any(value not in (0, 1, 2) for row in board for value in row):
        return False
    if soa.has_win(board, 1, k) or soa.has_win(board, 2, k):
        return False
    black = sum(value == 1 for row in board for value in row)
    white = sum(value == 2 for row in board for value in row)
    expected_side = 1 if black == white else 2 if black == white + 1 else None
    if side != expected_side:
        return False
    empties = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
    return bool(empties) and (last_move is None or board[last_move[0]][last_move[1]] in (1, 2))


def generate_fixtures(seed=20260929, max_cases=40):
    """Sample deterministic legal snapshots from bounded random legal playouts."""
    rng = random.Random(seed)
    fixtures = []
    seen = set()
    game_limit = max(1, max_cases * 3)
    for game_index in range(game_limit):
        n, k = 5, (3 if game_index % 2 == 0 else 4)
        board = [[0] * n for _ in range(n)]
        history = []
        side = 1
        while len(history) < n * n:
            if len(history) >= 6 and not soa.has_win(board, 1, k) and not soa.has_win(board, 2, k):
                last_move = history[-1] if history else None
                signature = (tuple(value for row in board for value in row), side, k)
                if signature not in seen and _validate_snapshot(board, side, k, last_move):
                    seen.add(signature)
                    fixtures.append({"id": f"h_n{n}_k{k}_{len(fixtures) + 1:02d}",
                                     "N": n, "K": k, "board": [row[:] for row in board],
                                     "player": side, "last_opponent_move": list(last_move)})
                    if len(fixtures) >= max_cases:
                        return fixtures
            empty = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
            if not empty:
                break
            move = rng.choice(empty)
            board[move[0]][move[1]] = side
            history.append(move)
            if soa._wins_at(board, move[0], move[1], side, k):
                break
            side = 3 - side
    return fixtures


def build_manifest(args):
    repo = ASSIGNMENT.parent
    try:
        commit = soa.subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                    check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    try:
        dirty = bool(soa.subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                                       check=True, capture_output=True, text=True).stdout.strip())
    except Exception:
        dirty = None
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version,
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "seed": args.seed,
        "oracle": {"depth": "min(empty_count,6)", "node_budget": args.node_budget,
                   "semantics": "sound interval negamax; unknown bounds are [-1,1]"},
        "ai": {"profile": "B0", "depths": args.ai_depths, "time_cap": args.time_cap},
        "profile_flags": fv.profile_flags("B0"),
        "sha256": {
            "horizon_validation.py": soa.Path(__file__).resolve() and __import__("hashlib").sha256(HERE.read_bytes()).hexdigest(),
            "gomoku_ai.py": __import__("hashlib").sha256((ASSIGNMENT / "gomoku_ai.py").read_bytes()).hexdigest(),
            "search_optimization_ablation.py": __import__("hashlib").sha256((HERE.parent / "search_optimization_ablation.py").read_bytes()).hexdigest(),
            "final_validation.py": __import__("hashlib").sha256((HERE.parent / "final_validation.py").read_bytes()).hexdigest(),
        },
    }


def _same_hashes(manifest):
    import hashlib
    paths = {
        "horizon_validation.py": HERE,
        "gomoku_ai.py": ASSIGNMENT / "gomoku_ai.py",
        "search_optimization_ablation.py": HERE.parent / "search_optimization_ablation.py",
        "final_validation.py": HERE.parent / "final_validation.py",
    }
    final = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    return final == manifest["sha256"], final


def _ai_case(fixture, depth, cap):
    ai = fv.make_ai_profile(fixture["player"], fixture["N"], fixture["K"], "B0")
    ai.max_depth = depth
    board = [row[:] for row in fixture["board"]]
    before = [row[:] for row in board]
    move = ai.get_move(board, tuple(fixture["last_opponent_move"]), cap)
    legal = (isinstance(move, tuple) and len(move) == 2
             and all(isinstance(v, int) and not isinstance(v, bool) for v in move)
             and 0 <= move[0] < fixture["N"] and 0 <= move[1] < fixture["N"]
             and before[move[0]][move[1]] == 0)
    return ai, move, legal, board == before


def run_fixture(fixture, node_budget=20000, ai_depths=(1, 2, 3, 4), time_cap=0.25):
    empties = sum(value == 0 for row in fixture["board"] for value in row)
    oracle_depth = min(empties, 6)
    oracle = IntervalOracle(fixture["N"], fixture["K"], node_budget)
    oracle_by_move = oracle.analyze(fixture["board"], fixture["player"], oracle_depth)
    records = []
    for depth in ai_depths:
        ai, move, legal, unchanged = _ai_case(fixture, depth, time_cap)
        proof = oracle.analyze(fixture["board"], fixture["player"], oracle_depth, move)
        horizon = False
        records.append({
            "fixture_id": fixture["id"], "N": fixture["N"], "K": fixture["K"],
            "player": fixture["player"], "profile": "B0", "requested_depth": depth,
            "actual_depth": ai.stats.get("depth", 0),
            "target_completed": ai.stats.get("depth", 0) >= depth,
            "move": list(move) if isinstance(move, tuple) else move,
            "legal": legal, "board_unchanged": unchanged,
            "nodes": ai.stats.get("nodes", 0), "elapsed": ai.stats.get("elapsed", 0.0),
            "timed_out": bool(ai.stats.get("timed_out", False)),
            "oracle_depth": oracle_depth, "oracle_node_budget": node_budget,
            "oracle_moves": oracle_by_move["bounds"],
            "oracle_nodes": proof["nodes"], "oracle_cutoffs": proof["cutoffs"],
            "oracle_cache_entries": proof.get("cache_entries", 0),
            "selected_bounds": proof["selected"],
            "selected_status": proof["selection_status"],
            "oracle_board_unchanged": proof["board_unchanged"],
            "horizon_found": horizon,
        })
    by_depth = {row["requested_depth"]: row for row in records}
    depth_one = by_depth.get(1)
    if depth_one and depth_one["selected_status"] == "proven_suboptimal":
        horizon = any(row["requested_depth"] > 1 and row["target_completed"]
                      and row["selected_status"] == "proven_optimal" for row in records)
        for row in records:
            row["horizon_found"] = horizon
    return records


def _select_fixtures(fixtures, fixture_ids):
    if not fixture_ids:
        return fixtures
    wanted = set(fixture_ids)
    selected = [fixture for fixture in fixtures if fixture["id"] in wanted]
    missing = wanted - {fixture["id"] for fixture in selected}
    if missing:
        raise ValueError("unknown fixture id(s): " + ", ".join(sorted(missing)))
    return selected


def run_horizon(args):
    manifest = build_manifest(args)
    fixtures = generate_fixtures(args.seed, min(40, args.max_cases))
    fixtures = _select_fixtures(fixtures, args.fixture_ids)
    records = []
    for index, fixture in enumerate(fixtures, 1):
        records.extend(run_fixture(fixture, args.node_budget, args.ai_depths, args.time_cap))
        print(f"[{index}/{len(fixtures)}] {fixture['id']} oracle/AI depths complete", flush=True)
    same, final_hashes = _same_hashes(manifest)
    counts = defaultdict(int)
    for row in records:
        counts[row["selected_status"]] += 1
    payload = {"manifest": manifest, "hash_integrity": same, "final_sha256": final_hashes,
               "fixture_count": len(fixtures), "record_count": len(records),
               "selection_status_counts": dict(counts),
               "horizon_found_count": sum(row["horizon_found"] for row in records),
               "records": records}
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = root / f"horizon_{stamp}"
    suffix = 1
    while result_dir.exists():
        result_dir = root / f"horizon_{stamp}_{suffix}"
        suffix += 1
    result_dir.mkdir()
    (result_dir / "horizon_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    columns = sorted({key for row in records for key in row})
    with (result_dir / "horizon_validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    print(f"Result directory: {result_dir}; fixtures={len(fixtures)} records={len(records)}; hash={same}")
    return payload


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--max-cases", type=int, default=40)
    parser.add_argument("--node-budget", type=int, default=20000)
    parser.add_argument("--ai-depths", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--time-cap", type=float, default=0.25)
    parser.add_argument("--fixture-ids", nargs="*")
    parser.add_argument("--output-root", default=r"D:\大三上\人工智能\hw1\最终验证")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not (1 <= args.max_cases <= 40) or args.node_budget < 0 or args.time_cap <= 0:
        raise SystemExit("max-cases must be 1..40, node-budget nonnegative, time-cap positive")
    if any(depth <= 0 for depth in args.ai_depths):
        raise SystemExit("AI depths must be positive")
    return 0 if run_horizon(args)["hash_integrity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
