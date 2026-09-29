"""Deterministic tactical panel for B0-B3; it only evaluates fixed positions."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "assignment1"))
from gomoku_ai import GomokuAI, _Position  # noqa: E402

CONFIGS = ("B0", "B1", "B2", "B3")
N, K = 9, 5
SEARCH_BUDGET = 0.12


def board_of(stones):
    board = [[0] * N for _ in range(N)]
    for r, c, player in stones:
        if board[r][c]:
            raise ValueError(f"overlapping fixture stones at {(r, c)}")
        board[r][c] = player
    return board


FIXTURES = [
    {
        "name": "immediate_win",
        "description": "Black has four contiguous stones and two legal winning endpoints.",
        "player": 1,
        "stones": [(4, c, 1) for c in (2, 3, 4, 5)] + [(1, 1, 2), (7, 7, 2)],
        "expect": "play_any_own_immediate_win",
    },
    {
        "name": "forced_block_k_minus_1",
        "description": "White has an edge four; Black must occupy its only winning cell.",
        "player": 1,
        "stones": [(0, c, 2) for c in (0, 1, 2, 3)] + [(5, 5, 1), (7, 7, 1)],
        "expect": "block_all_opponent_immediate_wins",
    },
    {
        "name": "create_cross_double_threat",
        "description": "The center move creates four distinct immediate winning cells.",
        "player": 1,
        "stones": ([(4, c, 1) for c in (2, 3, 5)]
                   + [(r, 4, 1) for r in (2, 3, 5)]
                   + [(0, 0, 2), (0, 8, 2), (8, 0, 2), (8, 8, 2)]),
        "expect": "create_at_least_two_distinct_winning_cells",
        "expected_move": [4, 4],
    },
    {
        "name": "open_position",
        "description": "Open local position without immediate wins; any legal safe local move is acceptable.",
        "player": 1,
        "stones": [(4, 4, 1), (3, 4, 2), (5, 5, 1), (3, 5, 2), (5, 3, 1)],
        "expect": "legal_and_no_new_opponent_immediate_win",
    },
]


def winning_cells(ai, board, player):
    pos = _Position(ai, board)
    return sorted(pos.wins[player])


def preflight():
    """Prove fixture labels against the engine's line-window contract first."""
    proved = []
    for fixture in FIXTURES:
        board = board_of(fixture["stones"])
        player = fixture["player"]
        ai = GomokuAI(player, N, K).configure("B0")
        own = winning_cells(ai, board, player)
        opp = winning_cells(ai, board, 3 - player)
        if fixture["name"] == "immediate_win":
            assert own and len(own) == 2 and not opp, (fixture["name"], own, opp)
        elif fixture["name"] == "forced_block_k_minus_1":
            assert not own and len(opp) == 1 and opp == [4], (fixture["name"], own, opp)
        elif fixture["name"] == "create_cross_double_threat":
            assert not own and not opp, (fixture["name"], own, opp)
            after = [row[:] for row in board]
            after[4][4] = player
            post = winning_cells(ai, after, player)
            assert len(post) >= 2 and len(post) == 4, (fixture["name"], post)
        elif fixture["name"] == "open_position":
            assert not own and not opp, (fixture["name"], own, opp)
        post_wins = []
        if fixture["name"] == "create_cross_double_threat":
            post_wins = post
        proved.append({"name": fixture["name"], "own_winning_cells": own,
                       "opponent_winning_cells": opp,
                       "expected_move": fixture.get("expected_move"),
                       "post_move_own_winning_cells": post_wins,
                       "preflight": "passed"})
    return proved


def tactical_correct(fixture, board, move, player):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int) or not isinstance(c, int):
        return False
    if not (0 <= r < N and 0 <= c < N) or board[r][c] != 0:
        return False
    ai = GomokuAI(player, N, K).configure("B0")
    own = set(winning_cells(ai, board, player))
    opp = set(winning_cells(ai, board, 3 - player))
    cell = r * N + c
    if fixture["expect"] == "play_any_own_immediate_win":
        return cell in own
    if fixture["expect"] == "block_all_opponent_immediate_wins":
        return bool(own and cell in own) or (not own and cell in opp)
    if fixture["expect"] == "create_at_least_two_distinct_winning_cells":
        after = [row[:] for row in board]
        after[r][c] = player
        return len(winning_cells(ai, after, player)) >= 2
    if fixture["expect"] == "legal_and_no_new_opponent_immediate_win":
        after = [row[:] for row in board]
        after[r][c] = player
        return not winning_cells(ai, after, 3 - player)
    raise ValueError(f"unknown expectation {fixture['expect']}")


def candidate_metrics(config, board, player):
    probe = GomokuAI(player, N, K).configure(config)
    probe.stats = {"nodes": 0}
    probe._deadline = time.perf_counter() + 2.0
    pos = _Position(probe, board)
    candidates = probe.generate_candidates(pos, player)
    pn = None
    if config == "B3":
        pn_ai = GomokuAI(player, N, K).configure("B3")
        pn_ai.stats = {"pn_tier0_candidates": 0, "pn_tier1_candidates": 0,
                       "pn_tier2_candidates": 0}
        pn_ai._deadline = time.perf_counter() + 2.0
        pn_pos = _Position(pn_ai, board)
        _, shallow, _ = pn_ai._generate_progressive_candidates(pn_pos, player, False)
        _, expanded, _ = pn_ai._generate_progressive_candidates(pn_pos, player, True)
        pn = {"root_shallow_tiers_0_1_2": list(shallow),
              "root_expanded_tiers_0_1_2": list(expanded),
              "root_r1_count": expanded[1], "root_r2_expanded_count": expanded[2]}
    return len(candidates), pn


def run():
    preflight_rows = preflight()
    records = []
    for fixture in FIXTURES:
        board = board_of(fixture["stones"])
        player = fixture["player"]
        for config in CONFIGS:
            root_count, pn_root = candidate_metrics(config, board, player)
            ai = GomokuAI(player, N, K).configure(config)
            before = [row[:] for row in board]
            move = ai.get_move(board, None, SEARCH_BUDGET)
            legal = (isinstance(move, tuple) and len(move) == 2
                     and all(isinstance(v, int) and not isinstance(v, bool) for v in move)
                     and 0 <= move[0] < N and 0 <= move[1] < N
                     and board[move[0]][move[1]] == 0 and board == before)
            correct = bool(legal and tactical_correct(fixture, board, move, player))
            stats = dict(ai.stats)
            record = {
                "fixture": fixture["name"], "config": config, "player": player,
                "move": list(move) if isinstance(move, tuple) else move,
                "legal": legal, "tactical_correct": correct,
                "expected_tactic": fixture["expect"],
                "expected_move": fixture.get("expected_move"),
                "completed_depth": stats.get("depth", 0), "nodes": stats.get("nodes", 0),
                "elapsed_seconds": stats.get("elapsed", 0.0),
                "timed_out": bool(stats.get("timed_out", False)),
                "tt_hits": stats.get("tt_hits", 0), "tt_stores": stats.get("tt_stores", 0),
                "threat_extensions": stats.get("extensions", 0),
                "root_candidate_count": root_count,
                "pn_root_coverage": pn_root,
                "pn_search_tier0_candidates": stats.get("pn_tier0_candidates", 0),
                "pn_search_r1_candidates": stats.get("pn_tier1_candidates", 0),
                "pn_search_r2_candidates": stats.get("pn_tier2_candidates", 0),
                "pn_expanded_layers": stats.get("pn_expanded_layers", []),
            }
            records.append(record)
            print(f"{fixture['name']} {config}: move={move} correct={int(correct)} "
                  f"depth={record['completed_depth']} nodes={record['nodes']} "
                  f"time={record['elapsed_seconds']:.4f}s cand={root_count}", flush=True)
    results = {
        "purpose": "deterministic fixed-position module ablation; no games or random opponent",
        "board_size": N, "win_length": K, "search_budget_seconds": SEARCH_BUDGET,
        "configs": {"B0": "baseline", "B1": "+TT", "B2": "+Threat Extension", "B3": "+Progressive Neighborhood"},
        "fixture_preflight": preflight_rows,
        "panel_summary": {}, "records": records,
    }
    for config in CONFIGS:
        rows = [r for r in records if r["config"] == config]
        results["panel_summary"][config] = {
            "positions": len(rows), "legal_correct": sum(r["legal"] for r in rows),
            "tactical_correct": sum(r["tactical_correct"] for r in rows),
            "legal_rate": sum(r["legal"] for r in rows) / len(rows),
            "tactical_rate": sum(r["tactical_correct"] for r in rows) / len(rows),
            "mean_completed_depth": sum(r["completed_depth"] for r in rows) / len(rows),
            "total_nodes": sum(r["nodes"] for r in rows),
            "mean_elapsed_seconds": sum(r["elapsed_seconds"] for r in rows) / len(rows),
            "tt_hits": sum(r["tt_hits"] for r in rows),
            "tt_stores": sum(r["tt_stores"] for r in rows),
            "threat_extensions": sum(r["threat_extensions"] for r in rows),
            "timeouts": sum(r["timed_out"] for r in rows),
        }
    out_json = HERE / "results" / "fixed_position_ablation.json"
    out_csv = HERE / "results" / "fixed_position_ablation.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = ["fixture", "config", "move", "legal", "tactical_correct", "completed_depth",
              "nodes", "elapsed_seconds", "root_candidate_count", "timed_out",
              "tt_hits", "tt_stores", "threat_extensions",
              "pn_root_coverage", "pn_search_tier0_candidates", "pn_search_r1_candidates",
              "pn_search_r2_candidates", "pn_expanded_layers"]
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(row[k]) if isinstance(row[k], (dict, list)) else row[k]
                          for k in fields} for row in records)
    print(f"Saved {out_json} and {out_csv}")
    return results


if __name__ == "__main__":
    run()
