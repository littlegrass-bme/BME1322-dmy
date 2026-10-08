"""Fixed-position search instrumentation; no game runner or stochastic opponent."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gomoku_ai import GomokuAI  # noqa: E402

CONFIGS = ("B0", "B1", "B2", "B3")
BOARD_K_PAIRS = ((5, 3), (5, 5), (9, 4), (11, 6), (15, 5), (15, 15))
CONFIG_FLAGS = {
    "B0": {"tt": False, "threat_extension": False, "progressive_neighborhood": False},
    "B1": {"tt": True, "threat_extension": False, "progressive_neighborhood": False},
    "B2": {"tt": True, "threat_extension": True, "progressive_neighborhood": False},
    "B3": {"tt": True, "threat_extension": True, "progressive_neighborhood": True},
}


def blank(n):
    return [[0] * n for _ in range(n)]


def has_win(board, player, k):
    n = len(board)
    for r in range(n):
        for c in range(n):
            if board[r][c] != player:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all(0 <= r + i * dr < n and 0 <= c + i * dc < n
                       and board[r + i * dr][c + i * dc] == player
                       for i in range(k)):
                    return True
    return False


def _wins_at(board, row, col, player, k):
    """Rule-only win check through one newly placed stone."""
    n = len(board)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = 1
        for sign in (-1, 1):
            rr, cc = row + sign * dr, col + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                length += 1
                rr += sign * dr
                cc += sign * dc
        if length >= k:
            return True
    return False


def _winning_cells_nonterminal(board, player, k):
    n = len(board)
    return [(r, c) for r in range(n) for c in range(n)
            if board[r][c] == 0 and _wins_at(board, r, c, player, k)]


def winning_cells(board, player, k):
    n = len(board)
    found = []
    # Preserve the previous oracle behavior for already terminal positions.
    already_won = has_win(board, player, k)
    if not already_won:
        return _winning_cells_nonterminal(board, player, k)
    for r in range(n):
        for c in range(n):
            if board[r][c]:
                continue
            if already_won:
                board[r][c] = player
                wins = has_win(board, player, k)
                board[r][c] = 0
            else:
                wins = _wins_at(board, r, c, player, k)
            if wins:
                found.append((r, c))
    return found


def _build_tactical_oracle(fixture):
    """Prove all legal tactical replies using rules only, never AI ranking."""
    n, k, player, board = (fixture[key] for key in ("N", "K", "player", "board"))
    strategy = fixture["strategy"]
    if strategy == "open_position":
        return {"oracle_status": "not_applicable", "accepted_moves": [], "proofs": []}

    own_before = winning_cells(board, player, k)
    opponent_before = winning_cells(board, 3 - player, k)
    legal = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
    proofs = []
    forced_forks = []
    successful_blocks = []
    for r, c in legal:
        after = [row[:] for row in board]
        after[r][c] = player
        own_won_now = _wins_at(after, r, c, player, k)
        own_after = ([] if own_won_now else
                     _winning_cells_nonterminal(after, player, k))
        opponent_after = _winning_cells_nonterminal(after, 3 - player, k)
        forced_win = len(own_after) >= 2 and not opponent_after
        proof = {
            "move": [r, c],
            "own_immediate_winning_cells_before_move": [list(p) for p in own_before],
            "opponent_immediate_winning_cells_before_move": [list(p) for p in opponent_before],
            "own_immediate_winning_cells_after_move": [list(p) for p in own_after],
            "opponent_immediate_winning_cells_after_move": [list(p) for p in opponent_after],
            "forced_win_boolean": bool(forced_win),
        }
        proofs.append(proof)
        if forced_win:
            forced_forks.append((r, c))
        if not opponent_after:
            successful_blocks.append((r, c))

    if strategy == "immediate_win":
        accepted = own_before
        status = "proven" if accepted else "unknown"
    elif strategy == "forced_block":
        if own_before:
            accepted = own_before
            status = "proven"
        elif opponent_before:
            accepted = successful_blocks
            status = "proven" if accepted else "unknown"
        else:
            accepted, status = [], "unknown"
    elif strategy == "create_double_threat":
        accepted = forced_forks
        status = "proven" if accepted else "unknown"
    elif strategy == "only_empty_cell":
        accepted = legal if len(legal) == 1 else []
        status = "proven" if accepted else "unknown"
    else:
        accepted, status = [], "unknown"
    return {
        "oracle_status": status,
        "accepted_moves": [list(p) for p in accepted],
        "proofs": proofs,
    }


def _ensure_tactical_oracle(fixture):
    if not all(key in fixture for key in ("oracle_status", "accepted_moves", "proofs")):
        fixture.update(_build_tactical_oracle(fixture))
    return fixture


def _counts(board):
    return sum(v == 1 for row in board for v in row), sum(v == 2 for row in board for v in row)


def _turn_from_counts(board):
    black, white = _counts(board)
    if black == white:
        return 1
    if black == white + 1:
        return 2
    raise ValueError(f"illegal turn counts: black={black}, white={white}")


def _safe_place(board, cell, player, k, baseline_wins):
    r, c = cell
    if board[r][c]:
        return False
    board[r][c] = player
    ok = not has_win(board, 1, k) and not has_win(board, 2, k)
    if ok:
        ok = (winning_cells(board, 1, k), winning_cells(board, 2, k)) == baseline_wins
    if not ok:
        board[r][c] = 0
    return ok


def _balance_board(board, player_to_move, k, variant, reserved=()):
    """Add deterministic safe fillers until alternating-move parity is valid."""
    base_wins = (winning_cells(board, 1, k), winning_cells(board, 2, k))
    n = len(board)
    banned = set(reserved)
    total = n * n
    step = 37  # coprime with each supported N*N; rotates a deterministic scan.
    start = (variant * 53 + 11) % total
    order = [((start + i * step) % total) for i in range(total)]
    while True:
        black, white = _counts(board)
        if (player_to_move == 1 and black == white) or (
                player_to_move == 2 and black == white + 1):
            break
        if player_to_move == 1:
            player = 1 if black < white else 2
        else:
            player = 1 if black <= white else 2
        placed = False
        for cell in order:
            r, c = divmod(cell, n)
            if (r, c) in banned or board[r][c]:
                continue
            if _safe_place(board, (r, c), player, k, base_wins):
                placed = True
                break
        if not placed:
            raise ValueError(f"could not balance N={n} K={k} fixture without changing tactics")
    if _turn_from_counts(board) != player_to_move:
        raise AssertionError("balancing produced the wrong side to move")


def _last_opponent_move(board, player_to_move):
    previous_player = 3 - player_to_move
    n = len(board)
    for r in range(n - 1, -1, -1):
        for c in range(n - 1, -1, -1):
            if board[r][c] == previous_player:
                return (r, c)
    raise ValueError("fixture must contain a previous opponent move")


def _fixture(name, n, k, board, player, strategy, target_cells=None, expected_move=None):
    own = winning_cells(board, player, k)
    opponent = winning_cells(board, 3 - player, k)
    fixture = {
        "id": name, "N": n, "K": k, "board": board,
        "player": player, "last_opponent_move": _last_opponent_move(board, player),
        "strategy": strategy,
        "expected_moves": [list(p) for p in (target_cells or [])],
        "own_winning_cells": [list(p) for p in own],
        "opponent_winning_cells": [list(p) for p in opponent],
        "expected_move": list(expected_move) if expected_move else None,
    }
    return _ensure_tactical_oracle(fixture)


def _edge_near_full_fixtures():
    # 13-black/12-white pattern with no monochromatic row, column or diagonal.
    # Removing one black stone yields 12/12, one legal empty cell, Black to move.
    pattern = (
        "11010",
        "01101",
        "10010",
        "01011",
        "10001",
    )
    holes = [(0, 0), (0, 1), (0, 3), (1, 2), (2, 0), (3, 4)]
    fixtures = []
    for i, hole in enumerate(holes):
        board = blank(5)
        for r in range(5):
            for c in range(5):
                if (r, c) == hole:
                    continue
                board[r][c] = 1 if pattern[r][c] == "1" else 2
        fixtures.append(_fixture(f"n5_k5_near_full_{i + 1:02d}", 5, 5, board, 1,
                                 "only_empty_cell", [hole]))
    return fixtures


def build_fixtures():
    fixtures = []
    for pair_index, (n, k) in enumerate(BOARD_K_PAIRS):
        if (n, k) == (5, 5):
            fixtures.extend(_edge_near_full_fixtures())
            continue

        # Immediate win, horizontal; side to move Black. Protect the whole line.
        player = 1
        board = blank(n)
        row = n // 2
        start = (n - k) // 2
        for c in range(start, start + k - 1):
            board[row][c] = player
        _balance_board(board, player, k, pair_index * 10 + 1,
                       reserved={(row, c) for c in range(n)})
        target = winning_cells(board, player, k)
        fixtures.append(_fixture(f"n{n}_k{k}_immediate_win_h", n, k, board, player,
                                 "immediate_win", target))

        # Immediate win, vertical; side to move White.
        player = 2
        board = blank(n)
        col = n // 2
        for r in range(k - 1):
            board[r][col] = player
        _balance_board(board, player, k, pair_index * 10 + 2,
                       reserved={(r, col) for r in range(n)})
        target = winning_cells(board, player, k)
        fixtures.append(_fixture(f"n{n}_k{k}_immediate_win_v", n, k, board, player,
                                 "immediate_win", target))

        # Edge K-1 threat: only the in-board endpoint is a winning/blocking cell.
        player = 1
        threat_player = 2
        board = blank(n)
        for c in range(k - 1):
            board[0][c] = threat_player
        _balance_board(board, player, k, pair_index * 10 + 3,
                       reserved={(0, c) for c in range(n)})
        target = winning_cells(board, threat_player, k)
        fixtures.append(_fixture(f"n{n}_k{k}_edge_block_h", n, k, board, player,
                                 "forced_block", target))

        player = 2
        threat_player = 1
        board = blank(n)
        for r in range(k - 1):
            board[r][0] = threat_player
        _balance_board(board, player, k, pair_index * 10 + 4,
                       reserved={(r, 0) for r in range(n)})
        target = winning_cells(board, threat_player, k)
        fixtures.append(_fixture(f"n{n}_k{k}_edge_block_v", n, k, board, player,
                                 "forced_block", target))

        # Completing the center forms two K-1 lines with distinct winning points.
        player = 1
        center = min(n - 2, max(k - 2, (n + k - 4) // 2))
        board = blank(n)
        for delta in range(1, k - 1):
            board[center][center - delta] = player
            board[center - delta][center] = player
        after_center = [row[:] for row in board]
        after_center[center][center] = player
        future_cross_wins = {(r, c) for r, c in winning_cells(after_center, player, k)
                             if r == center or c == center}
        # For K=3, the two supporting arms can also form a diagonal threat.
        # Block any pre-existing non-cross winning points before balancing.
        for r, c in winning_cells(board, player, k):
            if (r, c) not in future_cross_wins:
                board[r][c] = 3 - player
        reserved = ({(center, c) for c in range(n)}
                    | {(r, center) for r in range(n)})
        _balance_board(board, player, k, pair_index * 10 + 5, reserved=reserved)
        cross_expected = (center, center)
        after = [row[:] for row in board]
        after[center][center] = player
        post_wins = winning_cells(after, player, k)
        if winning_cells(board, player, k) or winning_cells(board, 3 - player, k) or len(post_wins) < 2:
            raise ValueError(f"invalid cross-threat fixture N={n} K={k}")
        fixtures.append(_fixture(f"n{n}_k{k}_cross_double_threat", n, k, board, player,
                                 "create_double_threat", [cross_expected], cross_expected))

        # Sparse fixed pattern; the turn is Black and both players have no win.
        player = 1
        board = blank(n)
        board[0][0] = 1
        board[n - 1][n - 1] = 2
        _balance_board(board, player, k, pair_index * 10 + 6)
        fixtures.append(_fixture(f"n{n}_k{k}_open_sparse", n, k, board, player, "open_position"))
        open_pairs = [
            ((0, n - 1), (n - 1, 0)),
            ((0, n // 2), (n - 1, n // 2)),
            ((n // 2, 0), (n // 2, n - 1)),
            ((n // 2, n // 2), (0, n - 1)),
            ((n - 1, n - 1), (0, n // 2)),
        ]
        for variant, (black_cell, white_cell) in enumerate(open_pairs, start=2):
            open_board = blank(n)
            open_board[black_cell[0]][black_cell[1]] = 1
            open_board[white_cell[0]][white_cell[1]] = 2
            _balance_board(open_board, 1, k, pair_index * 100 + variant)
            if winning_cells(open_board, 1, k) or winning_cells(open_board, 2, k):
                raise ValueError(f"open pattern unexpectedly has immediate win: N={n} K={k}")
            fixtures.append(_fixture(f"n{n}_k{k}_open_sparse_{variant:02d}", n, k,
                                     open_board, 1, "open_position"))

    validate_fixtures(fixtures)
    return fixtures


def validate_fixtures(fixtures, require_full_set=True):
    if require_full_set and len(fixtures) < 30:
        raise ValueError(f"expected >=30 fixtures, got {len(fixtures)}")
    if not fixtures:
        raise ValueError("at least one fixture is required")
    ids = [f["id"] for f in fixtures]
    if len(ids) != len(set(ids)):
        raise ValueError("fixture ids must be unique")
    if require_full_set:
        pairs = {(f["N"], f["K"]) for f in fixtures}
        if not set(BOARD_K_PAIRS).issubset(pairs):
            raise ValueError(f"missing required board/K groups: {pairs}")
    for fixture in fixtures:
        _ensure_tactical_oracle(fixture)
        n, k, board, player = (fixture[key] for key in ("N", "K", "board", "player"))
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError(f"bad board dimensions: {fixture['id']}")
        if any(cell not in (0, 1, 2) for row in board for cell in row):
            raise ValueError(f"bad cell value: {fixture['id']}")
        if _turn_from_counts(board) != player:
            raise ValueError(f"side-to-move parity mismatch: {fixture['id']}")
        if has_win(board, 1, k) or has_win(board, 2, k):
            raise ValueError(f"fixture is already terminal: {fixture['id']}")
        last = fixture["last_opponent_move"]
        if not (0 <= last[0] < n and 0 <= last[1] < n and board[last[0]][last[1]] == 3 - player):
            raise ValueError(f"invalid previous-opponent move: {fixture['id']}")
        own = winning_cells(board, player, k)
        opp = winning_cells(board, 3 - player, k)
        if fixture["strategy"] == "immediate_win":
            if not own or {tuple(p) for p in fixture["expected_moves"]} != set(own):
                raise ValueError(f"immediate-win expectation mismatch: {fixture['id']}")
        elif fixture["strategy"] == "forced_block":
            if own or not opp or {tuple(p) for p in fixture["expected_moves"]} != set(opp):
                raise ValueError(f"forced-block expectation mismatch: {fixture['id']}")
        elif fixture["strategy"] == "create_double_threat":
            move = fixture["expected_move"]
            if own or opp or not move or board[move[0]][move[1]]:
                raise ValueError(f"bad cross-threat fixture: {fixture['id']}")
            if fixture["oracle_status"] != "proven" or not fixture["accepted_moves"]:
                raise ValueError(f"double-threat fixture has no proven fork: {fixture['id']}")
        elif fixture["strategy"] == "only_empty_cell":
            empties = [(r, c) for r in range(n) for c in range(n) if not board[r][c]]
            if len(empties) != 1 or [list(p) for p in empties] != fixture["expected_moves"]:
                raise ValueError(f"near-full expectation mismatch: {fixture['id']}")
        elif fixture["strategy"] != "open_position":
            raise ValueError(f"unknown strategy: {fixture['strategy']}")
    return True


def _correct(fixture, move):
    _ensure_tactical_oracle(fixture)
    if fixture["oracle_status"] != "proven":
        return None
    n, k, player, board = (fixture[key] for key in ("N", "K", "player", "board"))
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if (isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int)
            or not isinstance(c, int) or not (0 <= r < n and 0 <= c < n) or board[r][c]):
        return False
    return [r, c] in fixture["accepted_moves"]


class InstrumentedGomokuAI(GomokuAI):
    """Measurement-only overrides; search ranking/behavior remains in GomokuAI."""
    def __init__(self, *args):
        super().__init__(*args)
        self.order_seconds = 0.0
        self.feature_calls = 0

    def order_moves(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return super().order_moves(*args, **kwargs)
        finally:
            self.order_seconds += time.perf_counter() - started

    def _move_features(self, *args, **kwargs):
        self.feature_calls += 1
        return super()._move_features(*args, **kwargs)


def run_case(fixture, config, mode, fixed_depth=1, fixed_time=0.05, depth_time_limit=2.0,
             fast_features=False, history_ordering=False, tt_depth_replacement=False,
             pvs=False, aspiration=False, pn_shared_budget=False, lmr=False,
             ai_factory=None):
    _ensure_tactical_oracle(fixture)
    n, k, player = fixture["N"], fixture["K"], fixture["player"]
    ai = (InstrumentedGomokuAI(player, n, k).configure(config)
          if ai_factory is None else ai_factory(player, n, k))
    ai.use_fast_move_features = bool(fast_features)
    ai.use_history_ordering = bool(history_ordering)
    ai.use_tt_depth_replacement = bool(tt_depth_replacement)
    ai.use_pvs = bool(pvs)
    ai.use_aspiration = bool(aspiration)
    ai.use_pn_shared_budget = bool(pn_shared_budget)
    ai.use_lmr = bool(lmr)
    if mode == "fixed_depth":
        ai.max_depth = fixed_depth
        limit = depth_time_limit
    elif mode == "fixed_time":
        ai.max_depth = 64
        limit = fixed_time
    else:
        raise ValueError(f"unknown mode {mode}")
    board = [row[:] for row in fixture["board"]]
    before = [row[:] for row in board]
    error = None
    try:
        move = ai.get_move(board, tuple(fixture["last_opponent_move"]), limit)
    except Exception as exc:
        move = None
        error = f"{type(exc).__name__}: {exc}"
    stats = dict(ai.stats)
    legal = (isinstance(move, tuple) and len(move) == 2
             and all(isinstance(v, int) and not isinstance(v, bool) for v in move)
             and 0 <= move[0] < n and 0 <= move[1] < n and before[move[0]][move[1]] == 0)
    board_unchanged = board == before
    config_flags = dict(CONFIG_FLAGS[config]) if config in CONFIG_FLAGS else {
        "tt": bool(ai.use_tt), "threat_extension": bool(ai.use_threat_extension),
        "progressive_neighborhood": bool(ai.enable_progressive_neighborhood),
    }
    config_flags["fast_move_features"] = bool(fast_features)
    config_flags["history_ordering"] = bool(history_ordering)
    config_flags["tt_depth_replacement"] = bool(tt_depth_replacement)
    config_flags["pvs"] = bool(pvs)
    config_flags["aspiration"] = bool(aspiration)
    config_flags["pn_shared_budget"] = bool(pn_shared_budget)
    config_flags["lmr"] = bool(lmr)
    row = {
        "fixture_id": fixture["id"], "N": n, "K": k, "config": config, "mode": mode,
        "config_flags": config_flags, "fast_features": bool(fast_features),
        "history_ordering": bool(history_ordering),
        "tt_depth_replacement": bool(tt_depth_replacement),
        "pvs": bool(pvs),
        "aspiration": bool(aspiration),
        "pn_shared_budget": bool(pn_shared_budget),
        "lmr": bool(lmr),
        "player": player, "expected_strategy": fixture["strategy"],
        "expected_moves": fixture["expected_moves"], "move": list(move) if isinstance(move, tuple) else move,
        "oracle_status": fixture["oracle_status"],
        "accepted_moves": fixture["accepted_moves"], "proofs": fixture["proofs"],
        "legal": legal,
        "tactical_correct": (None if fixture["oracle_status"] != "proven"
                             else bool(legal and _correct(fixture, move))),
        "board_unchanged": board_unchanged,
        "stable": error is None and legal and board_unchanged,
        "error": error,
        "fixed_depth_target": fixed_depth if mode == "fixed_depth" else None,
        "fixed_time_budget": fixed_time if mode == "fixed_time" else None,
        "depth_time_limit": depth_time_limit if mode == "fixed_depth" else None,
        "depth": stats.get("depth", 0), "score": stats.get("score"),
        "nodes": stats.get("nodes", 0),
        "extensions": stats.get("extensions", 0),
        "stats_snapshot": stats,
        "tt_found": stats.get("tt_found", 0),
        "tt_ordering": stats.get("tt_ordering", 0),
        "tt_depth_qualified": stats.get("tt_depth_qualified", 0),
        "tt_cutoffs": stats.get("tt_cutoffs", 0),
        "pvs_scouts": stats.get("pvs_scouts", 0),
        "pvs_researches": stats.get("pvs_researches", 0),
        "aspiration_fail_low": stats.get("aspiration_fail_low", 0),
        "aspiration_fail_high": stats.get("aspiration_fail_high", 0),
        "aspiration_researches": stats.get("aspiration_researches", 0),
        "lmr_reductions": stats.get("lmr_reductions", 0),
        "lmr_researches": stats.get("lmr_researches", 0),
        "order_seconds": ai.order_seconds, "feature_calls": ai.feature_calls,
        "elapsed": stats.get("elapsed", 0.0), "timed_out": bool(stats.get("timed_out", False)),
    }
    return row


def run(fixtures=None, configs=CONFIGS, fixed_depth=1, fixed_time=0.05,
        depth_time_limit=2.0, fast_features=False, history_ordering=False,
        tt_depth_replacement=False, pvs=False, aspiration=False,
        pn_shared_budget=False, lmr=False):
    fixtures = build_fixtures() if fixtures is None else fixtures
    validate_fixtures(fixtures, require_full_set=False)
    rows = []
    for fixture in fixtures:
        for config in configs:
            for mode in ("fixed_depth", "fixed_time"):
                rows.append(run_case(fixture, config, mode, fixed_depth, fixed_time,
                                     depth_time_limit, fast_features, history_ordering,
                                     tt_depth_replacement, pvs, aspiration,
                                     pn_shared_budget, lmr))
    summaries = {}
    for config in configs:
        for mode in ("fixed_depth", "fixed_time"):
            selected = [row for row in rows if row["config"] == config and row["mode"] == mode]
            proven = [row for row in selected if row["oracle_status"] == "proven"]
            summaries[f"{config}_{mode}"] = {
                "records": len(selected), "stable": sum(row["stable"] for row in selected),
                "tactical_correct": sum(row["tactical_correct"] is True for row in proven),
                "tactical_denominator": len(proven),
                "oracle_not_applicable": sum(row["oracle_status"] == "not_applicable" for row in selected),
                "oracle_unknown": sum(row["oracle_status"] == "unknown" for row in selected),
                "feature_active": sum(row["feature_calls"] > 0 for row in selected),
                "feature_calls": sum(row["feature_calls"] for row in selected),
                "nodes": sum(row["nodes"] for row in selected),
                "mean_depth": sum(row["depth"] for row in selected) / len(selected) if selected else 0.0,
                "mean_order_seconds": sum(row["order_seconds"] for row in selected) / len(selected) if selected else 0.0,
                "mean_elapsed": sum(row["elapsed"] for row in selected) / len(selected) if selected else 0.0,
                "timed_out": sum(row["timed_out"] for row in selected),
            }
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[3]),
                                 "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    for row in rows:
        row["git_commit"] = commit
    return {
        "git_commit_at_run": commit,
        "fixture_count": len(fixtures), "configs": list(configs),
        "config_flags": {config: {**CONFIG_FLAGS[config],
                                  "fast_move_features": bool(fast_features),
                                  "history_ordering": bool(history_ordering),
                                  "tt_depth_replacement": bool(tt_depth_replacement),
                                  "pvs": bool(pvs),
                                  "aspiration": bool(aspiration),
                                  "pn_shared_budget": bool(pn_shared_budget),
                                  "lmr": bool(lmr)}
                         for config in configs},
        "fast_features": bool(fast_features),
        "history_ordering": bool(history_ordering),
        "tt_depth_replacement": bool(tt_depth_replacement),
        "pvs": bool(pvs),
        "aspiration": bool(aspiration),
        "pn_shared_budget": bool(pn_shared_budget),
        "lmr": bool(lmr),
        "fixed_depth_target": fixed_depth, "fixed_time_budget": fixed_time,
        "depth_time_limit": depth_time_limit, "fixtures": fixtures,
        "summaries": summaries, "records": rows,
    }


def write_results(results, output_json):
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_csv = output_json.with_suffix(".csv")
    columns = ["fixture_id", "N", "K", "config", "config_flags", "fast_features", "history_ordering", "tt_depth_replacement", "pvs", "aspiration", "pn_shared_budget", "lmr", "git_commit", "mode", "player", "expected_strategy",
        "expected_moves", "move", "oracle_status", "accepted_moves", "proofs",
        "legal", "tactical_correct", "board_unchanged", "stable", "error",
               "fixed_depth_target", "fixed_time_budget", "depth_time_limit", "depth", "score", "nodes",
               "tt_found", "tt_ordering", "tt_depth_qualified", "tt_cutoffs", "pvs_scouts", "pvs_researches",
               "aspiration_fail_low", "aspiration_fail_high", "aspiration_researches",
               "lmr_reductions", "lmr_researches",
               "order_seconds", "feature_calls", "elapsed", "timed_out"]
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in results["records"]:
            writer.writerow({key: (json.dumps(record.get(key, results["git_commit_at_run"]), ensure_ascii=False)
                                   if isinstance(record.get(key, results["git_commit_at_run"]), (list, dict))
                                   else record.get(key, results["git_commit_at_run"]))
                             for key in columns})
    return output_json, output_csv


def build_parser():
    parser = argparse.ArgumentParser(description="Deterministic Gomoku search instrumentation on fixed fixtures")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--fixture-ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="run only the first N fixture records")
    parser.add_argument("--fixed-depth", type=int, default=1)
    parser.add_argument("--fixed-time", type=float, default=0.05)
    parser.add_argument("--depth-time-limit", type=float, default=2.0)
    parser.add_argument("--fast-features", action="store_true", default=False,
                        help="enable the optional projected move-feature implementation")
    parser.add_argument("--history-ordering", action="store_true", default=False,
                        help="enable the optional PV, TT, killer, and history ordering")
    parser.add_argument("--tt-depth-replacement", action="store_true", default=False,
                        help="preserve deeper TT entries instead of overwriting them")
    parser.add_argument("--pvs", action="store_true", default=False,
                        help="enable principal variation search")
    parser.add_argument("--aspiration", action="store_true", default=False,
                        help="enable aspiration windows in iterative deepening")
    parser.add_argument("--pn-shared-budget", action="store_true", default=False,
                        help="share the PN ordinary candidate budget across R1 and R2")
    parser.add_argument("--lmr", action="store_true", default=False,
                        help="enable conservative late-move reductions")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[3] / "_local_benchmark" / "results" / "search_optimization_ablation.json")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    fixtures = build_fixtures()
    if args.fixture_ids:
        selected = set(args.fixture_ids)
        fixtures = [f for f in fixtures if f["id"] in selected]
        missing = selected - {f["id"] for f in fixtures}
        if missing:
            raise ValueError(f"unknown fixture ids: {sorted(missing)}")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >=1")
        fixtures = fixtures[:args.limit]
    if args.fixed_depth < 1 or args.fixed_time <= 0 or args.depth_time_limit <= 0:
        raise ValueError("depth and time budgets must be positive")
    results = run(fixtures, args.configs, args.fixed_depth, args.fixed_time,
                  args.depth_time_limit, fast_features=args.fast_features,
                  history_ordering=args.history_ordering,
                  tt_depth_replacement=args.tt_depth_replacement,
                  pvs=args.pvs, aspiration=args.aspiration,
                  pn_shared_budget=args.pn_shared_budget, lmr=args.lmr)
    json_path, csv_path = write_results(results, args.output)
    failures = [r for r in results["records"] if not r["stable"]]
    print(f"fixtures={len(fixtures)} configs={len(args.configs)} records={len(results['records'])} "
          f"invalid={len(failures)}; saved {json_path} and {csv_path}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
