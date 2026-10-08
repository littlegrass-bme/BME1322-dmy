"""Independent rule oracle, protocol, tactical and search regression tests."""

import inspect
import random
import sys
import time
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import arena
from gomoku_ai import GomokuAI, MATE, SearchTimeout, _Position
from search_optimization_ablation import build_fixtures


def blank(n):
    return [[0] * n for _ in range(n)]


def oracle_win(board, player, k):
    n = len(board)
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all(0 <= r + i * dr < n and 0 <= c + i * dc < n
                       and board[r + i * dr][c + i * dc] == player for i in range(k)):
                    return True
    return False


def oracle_moves(board, player, k):
    result = set()
    n = len(board)
    for r in range(n):
        for c in range(n):
            if not board[r][c]:
                board[r][c] = player
                if oracle_win(board, player, k):
                    result.add(r * n + c)
                board[r][c] = 0
    return result


def legal_random_board(n, k, rng, steps):
    board = blank(n)
    empty = list(range(n * n))
    rng.shuffle(empty)
    for i, cell in enumerate(empty[:steps]):
        r, c = divmod(cell, n)
        board[r][c] = 1 + i % 2
        if oracle_win(board, 1 + i % 2, k):
            board[r][c] = 0
            break
    return board


def fingerprint(position):
    return (position.cells[:], [c[:] for c in position.counts],
            dict(position.wins[1]), dict(position.wins[2]),
            position.neighbors[:], position.bits[:], position.empty_count)


class GomokuTests(unittest.TestCase):
    def test_interface_and_framework_loading(self):
        self.assertEqual(list(inspect.signature(GomokuAI.__init__).parameters),
                         ["self", "player_id", "board_size", "win_length"])
        self.assertEqual(list(inspect.signature(GomokuAI.get_move).parameters),
                         ["self", "board", "last_opponent_move", "time_limit"])
        from pathlib import Path
        cls, _ = arena.load_ai(Path(__file__).resolve().parents[2] / "gomoku_ai.py")
        board = blank(15)
        move, _, error = arena.call_get_move(cls(1, 15, 5), board, None, 0.1)
        self.assertIsNone(error)
        self.assertIsNone(arena.validate_move(move, board))

    def test_center_odd_even_and_large_board(self):
        for n, k in ((3, 3), (6, 4), (15, 5), (21, 7), (25, 25)):
            board = blank(n)
            move = GomokuAI(1, n, k).get_move(board, None, 0.1)
            self.assertEqual(move, (n // 2, n // 2))
            self.assertEqual(board, blank(n))

    def test_win_directions_long_lines_and_invalid_origin(self):
        for k in range(3, 9):
            n = k + 2
            ai = GomokuAI(1, n, k)
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                board = blank(n)
                start = (0, n - 1) if dc == -1 else (0, 0)
                for i in range(k + 1):
                    r, c = start[0] + i * dr, start[1] + i * dc
                    board[r][c] = 1
                self.assertTrue(ai.check_win(board, *start, 1))
                self.assertFalse(ai.check_win(board, *start, 2))
                self.assertFalse(ai.check_win(board, -1, 0, 1))
                p = _Position(ai, board)
                self.assertTrue(ai._won_at(p, start[0] * n + start[1], 1))

    def test_forced_move_all_k_and_directions(self):
        for k in range(3, 9):
            n = k + 2
            for player in (1, 2):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    board = blank(n)
                    r, c = (0, n - 1) if dc == -1 else (0, 0)
                    for i in range(k - 1):
                        board[r + i * dr][c + i * dc] = player
                    target = (r + (k - 1) * dr, c + (k - 1) * dc)
                    ai = GomokuAI(1, n, k)
                    snapshot = [row[:] for row in board]
                    self.assertEqual(ai.get_move(board, None, 0.1), target)
                    self.assertEqual(board, snapshot)

    def test_k_equals_board_size_immediate_win_and_block(self):
        n = k = 15
        win_board = blank(n)
        win_board[0][:14] = [1] * 14
        block_board = blank(n)
        block_board[1][:14] = [2] * 14
        for config in ("baseline", "tt", "tt_extension"):
            with self.subTest(config=config, tactic="win"):
                ai = GomokuAI(1, n, k).configure(config)
                self.assertEqual(ai.get_move(win_board, None, 0.05), (0, 14))
            with self.subTest(config=config, tactic="block"):
                ai = GomokuAI(1, n, k).configure(config)
                self.assertEqual(ai.get_move(block_board, None, 0.05), (1, 14))

    def test_progressive_neighborhood_r1_and_r2_sets(self):
        n, k = 7, 4
        board = blank(n)
        board[3][3] = 1
        ai = GomokuAI(1, n, k).configure("B3")
        position = _Position(ai, board)
        expected_r1 = {r * n + c for r in range(n) for c in range(n)
                       if max(abs(r - 3), abs(c - 3)) == 1}
        expected_r2 = {r * n + c for r in range(n) for c in range(n)
                       if 1 <= max(abs(r - 3), abs(c - 3)) <= 2}
        actual_r1 = {cell for cell, count in enumerate(position.neighbors_r1) if count}
        actual_r2 = {cell for cell, count in enumerate(position.neighbors) if count}
        saved_r1 = position.neighbors_r1[:]
        saved_r2 = position.neighbors[:]
        self.assertEqual(actual_r1, expected_r1)
        self.assertEqual(actual_r2, expected_r2)
        self.assertEqual(len(actual_r2 - actual_r1), 16)
        candidates = ai.generate_candidates(position, 1, expanded=False)
        inner_order = [i for i, cell in enumerate(candidates) if cell in actual_r1]
        outer_order = [i for i, cell in enumerate(candidates) if cell in actual_r2 - actual_r1]
        self.assertTrue(inner_order and outer_order)
        self.assertLess(max(inner_order), min(outer_order))
        cell = 0
        position.put(cell, 2)
        fresh = _Position(ai, [position.cells[r * n:(r + 1) * n] for r in range(n)])
        self.assertEqual(position.neighbors_r1, fresh.neighbors_r1)
        self.assertEqual(position.neighbors, fresh.neighbors)
        position.undo(cell, 2)
        self.assertEqual(position.neighbors_r1, saved_r1)
        self.assertEqual(position.neighbors, saved_r2)

    def test_progressive_neighborhood_keeps_forced_moves_uncapped(self):
        n = k = 15
        for player, row in ((1, 0), (2, 1)):
            board = blank(n)
            board[row][:14] = [player] * 14
            ai = GomokuAI(1, n, k).configure("B3")
            ai.candidate_limit = 1
            position = _Position(ai, board)
            target = row, 14
            candidates = ai.generate_candidates(position, 1, expanded=False)
            self.assertIn(target[0] * n + target[1], candidates)
            self.assertGreaterEqual(ai.stats["pn_tier0_candidates"], 1)

    def test_pn_shared_budget_caps_ordinary_moves_and_covers_both_rings(self):
        n, k = 7, 4
        board = blank(n)
        board[3][3] = 1
        ai = GomokuAI(1, n, k).configure("B3")
        ai.use_pn_shared_budget = True
        ai.candidate_limit = 8
        position = _Position(ai, board)
        r1 = {cell for cell, count in enumerate(position.neighbors_r1) if count}
        r2 = {cell for cell, count in enumerate(position.neighbors) if count} - r1
        self.assertEqual(len(r1), 8)
        self.assertEqual(len(r2), 16)
        shallow, counts_shallow, _ = ai._generate_progressive_candidates(
            position, 1, expanded=False, pn_strategy=("shared", "shallow"))
        shallow_time_hint, _, was_expanded = ai._generate_progressive_candidates(
            position, 1, expanded=True, pn_strategy=("shared", "shallow"))
        deep, counts_deep, _ = ai._generate_progressive_candidates(
            position, 1, expanded=True, pn_strategy=("shared", "deep"))
        shallow_set, deep_set = set(shallow), set(deep)
        self.assertEqual(set(shallow_time_hint), shallow_set)
        self.assertTrue(was_expanded)
        self.assertEqual(counts_shallow[1:], (4, 4))
        self.assertEqual(counts_deep[1:], (6, 2))
        self.assertLessEqual(counts_shallow[1] + counts_shallow[2], ai.candidate_limit)
        self.assertLessEqual(counts_deep[1] + counts_deep[2], ai.candidate_limit)
        self.assertTrue(shallow_set & r1 and shallow_set & r2)
        self.assertTrue(deep_set & r1 and deep_set & r2)

        # Legacy B3 still keeps separate per-ring caps when the option is off.
        legacy = GomokuAI(1, n, k).configure("B3")
        legacy.candidate_limit = 8
        legacy_position = _Position(legacy, board)
        legacy_moves, legacy_counts, _ = legacy._generate_progressive_candidates(
            legacy_position, 1, expanded=True)
        self.assertEqual(legacy_counts[1:], (8, 8))
        self.assertNotEqual(set(legacy_moves), shallow_set)

    def test_pn_shared_budget_preserves_tier0_and_k_equals_n(self):
        n = k = 15
        for row, player, stone in ((0, 1, 1), (1, 1, 2)):
            board = blank(n)
            board[row][:14] = [stone] * 14
            ai = GomokuAI(player, n, k).configure("B3")
            ai.use_pn_shared_budget = True
            ai.candidate_limit = 1
            position = _Position(ai, board)
            candidates = ai.generate_candidates(position, player, expanded=False)
            self.assertIn(row * n + 14, candidates)
        board = blank(7)
        board[3][1] = board[3][2] = 1
        board[1][3] = board[2][3] = 1
        board[3][0] = board[0][3] = 2
        board[6][6] = board[6][5] = 2
        ai = GomokuAI(1, 7, 4).configure("B3")
        ai.use_pn_shared_budget = True
        position = _Position(ai, board)
        center = 3 * 7 + 3
        self.assertIn(center, ai.generate_candidates(position, 1))

    def test_pn_shared_budget_is_inert_when_pn_is_disabled(self):
        board = blank(9)
        board[4][4] = 1
        board[3][4] = 2
        ordinary = GomokuAI(1, 9, 4).configure("B2")
        option_on = GomokuAI(1, 9, 4).configure("B2")
        option_on.use_pn_shared_budget = True
        self.assertFalse(ordinary.enable_progressive_neighborhood)
        self.assertEqual(ordinary.generate_candidates(_Position(ordinary, board), 1),
                         option_on.generate_candidates(_Position(option_on, board), 1))
        ordinary.max_depth = 2
        option_on.max_depth = 2
        self.assertEqual(ordinary.get_move(board, (3, 4), 1.0),
                         option_on.get_move(board, (3, 4), 1.0))

    def test_pn_shared_budget_is_root_depth_stable_and_tt_isolated(self):
        board = blank(7)
        board[3][3] = 1
        node_counts = []
        for shared in (False, True):
            ai = GomokuAI(2, 7, 4).configure("B3")
            ai.use_pn_shared_budget = shared
            ai.candidate_limit = 8
            ai.max_depth = 1
            ai._deadline = float("inf")
            ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                        "pn_tier0_candidates": 0, "pn_tier1_candidates": 0,
                        "pn_tier2_candidates": 0}
            position = _Position(ai, board)
            moves = ai.generate_candidates(position, 2)
            ai._iterative_deepening(position, moves, moves[0])
            node_counts.append(ai.stats["nodes"])
        self.assertNotEqual(node_counts[0], node_counts[1])

        ai = GomokuAI(2, 7, 4).configure("B3")
        ai.use_pn_shared_budget = True
        ai.candidate_limit = 4
        ai.max_depth = 3
        ai._deadline = float("inf")
        ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0}
        position = _Position(ai, board)
        moves = ai.generate_candidates(position, 2)
        ai._iterative_deepening(position, moves, moves[0])
        strategies = {key[-1] for key in ai._tt}
        self.assertIn(("shared", "shallow"), strategies)
        self.assertIn(("shared", "deep"), strategies)

        ai._tt.clear()
        ai._pn_strategy_id = ("shared", "shallow")
        position = _Position(ai, board)
        shallow_key = (position.bits[1], position.bits[2], 2, 0, 0,
                       ("shared", "shallow"))
        ai._tt[shallow_key] = (10, 123.0, "EXACT", 0)
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._pn_strategy_id = ("shared", "deep")
        ai._alphabeta(position, 1, -float("inf"), float("inf"), 2, None, 0, 0)
        self.assertEqual(ai.stats.get("tt_found", 0), 0)

    def test_pn_shared_budget_short_time_is_legal_and_nonmutating(self):
        board = blank(9)
        board[4][4] = 1
        board[3][4] = 2
        saved = [row[:] for row in board]
        ai = GomokuAI(1, 9, 4).configure("B3")
        ai.use_pn_shared_budget = True
        move = ai.get_move(board, (3, 4), 0.001)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, saved)

    def test_lmr_reduces_late_quiet_moves_and_researches_fail_high(self):
        class TrackRootReplies(GomokuAI):
            def __init__(self, *args):
                super().__init__(*args)
                self.root_reply_depths = {}

            def _alphabeta(self, position, depth, alpha, beta, player, last_cell, ply,
                           extension_left=None):
                if ply == 1:
                    self.root_reply_depths.setdefault(last_cell, []).append(depth)
                return super()._alphabeta(position, depth, alpha, beta, player,
                                          last_cell, ply, extension_left)

        quiet_board = blank(7)
        quiet_board[3][3] = 1
        self.assertFalse(GomokuAI(2, 7, 4).use_lmr)
        shallow_ai = GomokuAI(2, 7, 4).configure("baseline")
        shallow_ai.use_lmr = True
        shallow_ai._deadline = float("inf")
        shallow_ai.stats = {"nodes": 0, "cutoffs": 0, "lmr_reductions": 0,
                            "lmr_researches": 0}
        shallow_position = _Position(shallow_ai, quiet_board)
        shallow_ai._alphabeta(shallow_position, 3, -float("inf"), float("inf"),
                              2, None, 0, 0)
        self.assertEqual(shallow_ai.stats["lmr_reductions"], 0)

        quiet_ai = TrackRootReplies(2, 7, 4).configure("baseline")
        quiet_ai.use_lmr = True
        quiet_ai.use_pvs = True
        quiet_ai._deadline = float("inf")
        quiet_ai.stats = {"nodes": 0, "cutoffs": 0, "lmr_reductions": 0,
                          "lmr_researches": 0}
        quiet_position = _Position(quiet_ai, quiet_board)
        quiet_saved = fingerprint(quiet_position)
        quiet_moves = quiet_ai.generate_candidates(quiet_position, 2)
        quiet_ai._alphabeta(quiet_position, 4, -float("inf"), float("inf"),
                            2, None, 0, 0)
        self.assertGreater(quiet_ai.stats["lmr_reductions"], 0)
        self.assertGreater(quiet_ai.stats["lmr_researches"], 0)
        self.assertTrue(all(quiet_ai.root_reply_depths[cell][0] == 3
                            for cell in quiet_moves[:4]))
        self.assertTrue(any(quiet_ai.root_reply_depths[cell][0] == 2
                            for cell in quiet_moves[4:]))
        self.assertEqual(fingerprint(quiet_position), quiet_saved)

        board = blank(7)
        board[3][2] = board[3][3] = 1  # K-2 threats must remain full-depth.
        board[0][0] = board[6][6] = 2
        ai = TrackRootReplies(1, 7, 4).configure("baseline")
        ai.use_lmr = True
        ai._deadline = float("inf")
        ai.stats = {"nodes": 0, "cutoffs": 0, "lmr_reductions": 0,
                    "lmr_researches": 0}
        position = _Position(ai, board)
        saved = fingerprint(position)
        moves = ai.generate_candidates(position, 1)
        tactical = {cell for cell in moves if any(
            (position.counts[wid][1] == 2 and not position.counts[wid][2])
            or (position.counts[wid][2] == 2 and not position.counts[wid][1])
            for wid in ai.cell_windows[cell])}
        self.assertTrue(tactical)
        ai._alphabeta(position, 4, -float("inf"), float("inf"), 1, None, 0, 0)
        self.assertGreater(ai.stats["lmr_reductions"], 0)
        for cell in tactical:
            self.assertTrue(ai.root_reply_depths.get(cell))
            self.assertTrue(all(depth == 3 for depth in ai.root_reply_depths[cell]),
                            (cell, ai.root_reply_depths[cell]))
        self.assertEqual(fingerprint(position), saved)

    def test_lmr_disabled_forced_tactics_and_combined_tt_pn(self):
        win = blank(7)
        win[3][1:4] = [1] * 3
        block = blank(7)
        block[3][1:4] = [2] * 3
        for board in (win, block):
            ai = GomokuAI(1, 7, 4).configure("B3")
            ai.use_pn_shared_budget = True
            ai.use_lmr = True
            ai.candidate_limit = 6
            before = [row[:] for row in board]
            position = _Position(ai, board)
            ai.stats = {"nodes": 0, "cutoffs": 0, "lmr_reductions": 0,
                        "lmr_researches": 0}
            ai._alphabeta(position, 4, -float("inf"), float("inf"),
                          1, None, 0, 0)
            self.assertEqual(ai.stats["lmr_reductions"], 0)
            self.assertEqual(board, before)

        n = k = 15
        board = blank(n)
        board[7][7] = 1
        ai = GomokuAI(2, n, k).configure("B3")
        ai.use_pn_shared_budget = True
        ai.use_lmr = True
        ai.candidate_limit = 6
        ai._deadline = float("inf")
        ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                    "lmr_reductions": 0, "lmr_researches": 0}
        position = _Position(ai, board)
        saved = fingerprint(position)
        ai._pn_strategy_id = ("shared", "deep")
        ai._alphabeta(position, 4, -float("inf"), float("inf"), 2, None, 0, 0)
        self.assertGreater(ai.stats["lmr_reductions"], 0)
        self.assertTrue(any(key[-1] == ("shared", "deep") for key in ai._tt))
        self.assertEqual(fingerprint(position), saved)

    def test_lmr_timeout_restores_board_and_short_budget_is_legal(self):
        class CheckTimeout(GomokuAI):
            checks_left = None

            def _check_time(self):
                if self.checks_left is not None:
                    self.checks_left -= 1
                    if self.checks_left <= 0:
                        raise SearchTimeout

        board = blank(7)
        board[3][3] = 1
        for cutoff in (25, 60, 100):
            ai = CheckTimeout(2, 7, 4).configure("tt")
            ai.use_lmr = True
            ai._deadline = float("inf")
            ai.stats = {"nodes": 0, "cutoffs": 0, "lmr_reductions": 0,
                        "lmr_researches": 0}
            position = _Position(ai, board)
            saved = fingerprint(position)
            moves = ai.generate_candidates(position, 2)
            ai.checks_left = cutoff
            try:
                ai._alphabeta(position, 4, -float("inf"), float("inf"), 2, None, 0, 0)
            except SearchTimeout:
                pass
            self.assertEqual(fingerprint(position), saved)

        short = GomokuAI(2, 7, 4).configure("B2")
        short.use_lmr = True
        before = [row[:] for row in board]
        move = short.get_move(board, (3, 3), 0.001)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, before)
        self.assertEqual(short.stats["lmr_reductions"], 0)

    def test_progressive_neighborhood_disabled_aliases_preserve_moves(self):
        n = k = 15
        board = blank(n)
        board[0][:14] = [1] * 14
        for old, new in (("baseline", "B0"), ("tt", "B1"),
                         ("tt_extension", "B2")):
            old_ai = GomokuAI(1, n, k).configure(old)
            new_ai = GomokuAI(1, n, k).configure(new)
            self.assertFalse(new_ai.enable_progressive_neighborhood)
            self.assertEqual(old_ai.generate_candidates(_Position(old_ai, board), 1),
                             new_ai.generate_candidates(_Position(new_ai, board), 1))
            self.assertEqual(old_ai.get_move(board, None, 0.05),
                             new_ai.get_move(board, None, 0.05))

    def test_module_presets_and_independent_switches(self):
        expected = {
            "B0": (False, False, False),
            "B1": (True, False, False),
            "B2": (True, True, False),
            "B3": (True, True, True),
        }
        for name, flags in expected.items():
            ai = GomokuAI(1, 9, 5).configure(name)
            self.assertEqual((ai.enable_tt, ai.enable_threat_extension,
                              ai.enable_progressive_neighborhood), flags)
        ai = GomokuAI(1, 9, 5).configure("B3")
        ai.enable_tt = False
        ai.enable_threat_extension = False
        ai.enable_progressive_neighborhood = False
        self.assertEqual((ai.use_tt, ai.use_threat_extension,
                          ai.enable_progressive_neighborhood), (False, False, False))

    def test_history_ordering_is_opt_in_stable_and_keeps_candidates(self):
        n, k = 7, 4
        board = blank(n)
        board[3][1:3] = [1, 1]
        board[1][3] = board[2][3] = 1
        ai = GomokuAI(1, n, k)
        self.assertFalse(ai.use_history_ordering)
        position = _Position(ai, board)
        original = ai.generate_candidates(position, 1)
        ai.use_history_ordering = True
        # Calculate the PN Tier0 threat points independently from the ordering helper.
        tier0 = set(position.wins[1]) | set(position.wins[2])
        for cell in original:
            if any((position.counts[wid][1] == k - 2 and not position.counts[wid][2])
                   or (position.counts[wid][2] == k - 2 and not position.counts[wid][1])
                   for wid in ai.cell_windows[cell]):
                tier0.add(cell)
        ordered = ai._search_ordered_moves(position, original, 1, 0,
                                           pv_move=original[-1], tt_move=original[-2])
        self.assertEqual(set(ordered), set(original))
        self.assertEqual(len(ordered), len(original))
        self.assertTrue(tier0)
        self.assertTrue(tier0.issubset(set(ordered[:len(tier0)])))
        # A PV hint cannot move ahead of a retained forced/PN Tier0 move.
        if original[-1] not in tier0:
            self.assertLess(max(ordered.index(cell) for cell in tier0), ordered.index(original[-1]))

    def test_history_ordering_preserves_fixed_depth_value_and_board(self):
        n, k = 7, 4
        board = blank(n)
        board[3][2] = 1
        board[3][3] = 2
        board[2][3] = 1
        snapshot = [row[:] for row in board]
        results = []
        for enabled in (False, True):
            ai = GomokuAI(1, n, k).configure("B2")
            ai.use_history_ordering = enabled
            ai.max_depth = 2
            ai._deadline = float("inf")
            ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                        "tt_hits": 0, "tt_stores": 0, "extensions": 0}
            position = _Position(ai, board)
            moves = ai.generate_candidates(position, 1)
            cell = ai._iterative_deepening(position, moves, moves[0])
            results.append(ai.stats["score"])
            self.assertIn(divmod(cell, n), [(r, c) for r in range(n) for c in range(n)
                                            if board[r][c] == 0])
            self.assertEqual(board, snapshot)
        self.assertAlmostEqual(results[0], results[1], delta=1e-6)

    def test_history_ordering_handles_tactics_pn_and_timeout(self):
        n = k = 5
        win_board = blank(n)
        win_board[2][:4] = [1] * 4
        block_board = blank(n)
        block_board[1][:4] = [2] * 4
        for board, expected in ((win_board, (2, 4)), (block_board, (1, 4))):
            ai = GomokuAI(1, n, k)
            ai.use_history_ordering = True
            self.assertEqual(ai.get_move(board, None, 0.05), expected)
        ai = GomokuAI(1, 7, 4).configure("B3")
        ai.use_history_ordering = True
        board = blank(7)
        board[3][3] = 1
        before = [row[:] for row in board]
        position = _Position(ai, board)
        ai.stats = {"nodes": 0, "cutoffs": 0, "pn_tier0_candidates": 0,
                    "pn_tier1_candidates": 0, "pn_tier2_candidates": 0}
        moves = ai.generate_candidates(position, 1, expanded=False)
        ordered = ai._search_ordered_moves(position, moves, 1, 0)
        self.assertEqual(set(ordered), set(moves))
        ai._record_search_cutoff(ordered[0], 1, 1, 2)
        self.assertTrue(ai._killer_moves[1])
        ai.get_move(board, None, 0.001)
        self.assertFalse(ai._killer_moves)
        self.assertFalse(ai._history_scores)
        self.assertEqual(board, before)

    def test_progressive_neighborhood_shallow_search_includes_outer_ring(self):
        class CaptureRoot(GomokuAI):
            def _search_root(self, position, depth, moves):
                self.root_moves = list(moves)
                return moves[0], MATE

        n, k = 7, 4
        board = blank(n)
        board[3][3] = 1
        ai = CaptureRoot(1, n, k).configure("B3")
        position = _Position(ai, board)
        initial = ai.generate_candidates(position, 1, expanded=False)
        ai._deadline = 0.001
        with patch("gomoku_ai.perf_counter", return_value=0.0):
            ai._iterative_deepening(position, initial, initial[0])
        outer = {cell for cell, value in enumerate(position.cells)
                 if value == 0 and position.neighbors[cell] and not position.neighbors_r1[cell]}
        self.assertTrue(set(ai.root_moves) & outer)
        self.assertLessEqual(len(set(ai.root_moves) & outer), 2)

    def test_own_win_precedes_block(self):
        board = blank(7)
        board[0][:3] = [1] * 3
        board[1][:3] = [2] * 3
        self.assertEqual(GomokuAI(1, 7, 4).get_move(board, None, 0.1), (0, 3))

    def test_candidate_threats_against_exhaustive_oracle(self):
        rng = random.Random(179)
        for n in range(3, 10):
            for k in range(3, n + 1):
                for _ in range(3):
                    board = legal_random_board(n, k, rng, n * n // 2)
                    ai = GomokuAI(1, n, k)
                    p = _Position(ai, board)
                    forced = set()
                    for player in (1, 2):
                        expected = oracle_moves(board, player, k)
                        self.assertEqual(set(p.wins[player]), expected, (n, k, player))
                        forced |= expected
                    for player in (1, 2):
                        moves = ai.generate_candidates(p, player)
                        self.assertTrue(forced.issubset(moves))
                        self.assertEqual(len(moves), len(set(moves)))
                        self.assertTrue(all(p.cells[cell] == 0 for cell in moves))
                        self.assertLessEqual(len(moves), ai.candidate_limit + len(forced))
                        if any(p.cells):
                            self.assertTrue(all(p.neighbors[cell] for cell in moves))

    def test_incremental_put_undo_and_scores(self):
        rng = random.Random(281)
        for n, k in ((3, 3), (5, 3), (8, 4), (9, 6), (15, 5), (15, 15)):
            ai = GomokuAI(1, n, k)
            board = legal_random_board(n, k, rng, n * n // 3)
            p = _Position(ai, board)
            before = fingerprint(p)
            score = ai.evaluate(p, 1)
            self.assertAlmostEqual(score, -ai.evaluate(p, 2))
            for cell in [c for c, v in enumerate(p.cells) if v == 0][:15]:
                for player in (1, 2):
                    p.put(cell, player)
                    copy = [p.cells[r * n:(r + 1) * n] for r in range(n)]
                    fresh = _Position(ai, copy)
                    self.assertEqual(fingerprint(p), fingerprint(fresh))
                    self.assertAlmostEqual(ai.evaluate(p, 1), ai.evaluate(fresh, 1), delta=1e-6)
                    p.undo(cell, player)
                    self.assertEqual(fingerprint(p), before)
                    self.assertAlmostEqual(ai.evaluate(p, 1), score, delta=1e-6)
            swapped = [[3 - x if x else 0 for x in row] for row in board]
            self.assertAlmostEqual(score, -ai.evaluate(_Position(ai, swapped), 1), delta=1e-6)

    def test_projected_move_features_match_simulation_on_all_fixed_fixtures(self):
        self.assertTrue(GomokuAI(1, 5, 3).use_fast_move_features)

        def state(position):
            return (position.cells[:], [counts[:] for counts in position.counts],
                    dict(position.wins[1]), dict(position.wins[2]), position.bits[:],
                    position.neighbors[:],
                    position.neighbors_r1[:] if position.neighbors_r1 is not None else None,
                    position.empty_count, position.window_score)

        fixtures = build_fixtures()
        self.assertEqual(len(fixtures), 61)
        for fixture in fixtures:
            n, k, board = fixture["N"], fixture["K"], fixture["board"]
            for config in ("B0", "B3"):
                ai = GomokuAI(fixture["player"], n, k).configure(config)
                self.assertFalse(ai.use_fast_move_features, (fixture["id"], config))
                self.assertFalse(ai.use_pn_shared_budget, (fixture["id"], config))
                ai._deadline = float("inf")
                ai.stats = {"nodes": 0, "cutoffs": 0}
                position = _Position(ai, board)
                empty_cells = [cell for cell, value in enumerate(position.cells) if not value]

                for player in (1, 2):
                    for cell in empty_cells:
                        before = state(position)
                        simulated = ai._move_features_simulated(position, cell, player)
                        self.assertEqual(state(position), before, (fixture["id"], config, player, cell, "simulated"))
                        projected = ai._move_features_projected(position, cell, player)
                        self.assertEqual(state(position), before, (fixture["id"], config, player, cell, "projected"))
                        self.assertEqual(simulated[:2], projected[:2], (fixture["id"], config, player, cell))
                        self.assertAlmostEqual(simulated[2], projected[2], delta=1e-9,
                                               msg=(fixture["id"], config, player, cell))

                    before = state(position)
                    ai.use_fast_move_features = False
                    moves = ai.generate_candidates(position, player)
                    old_order = ai.order_moves(position, moves, player)
                    self.assertEqual(state(position), before, (fixture["id"], config, player, "old order"))
                    ai.use_fast_move_features = True
                    projected_order = ai.order_moves(position, moves, player)
                    self.assertEqual(projected_order, old_order, (fixture["id"], config, player, "order"))
                    self.assertEqual(state(position), before, (fixture["id"], config, player, "fast order"))

        # The bypass path at a sub-2ms budget remains legal and non-mutating.
        short = next(f for f in fixtures if (f["N"], f["K"]) == (15, 15))
        ai = GomokuAI(short["player"], short["N"], short["K"]).configure("B0")
        ai.use_fast_move_features = True
        original = [row[:] for row in short["board"]]
        submitted = [row[:] for row in original]
        move = ai.get_move(submitted, short["last_opponent_move"], 0.001)
        self.assertIsNone(arena.validate_move(move, original))
        self.assertEqual(submitted, original)

    def test_historical_presets_force_fast_and_shared_budget_off(self):
        for name in ("baseline", "tt", "tt_extension", "B0", "B1", "B2", "B3"):
            ai = GomokuAI(1, 9, 5)
            self.assertTrue(ai.use_fast_move_features)
            self.assertFalse(ai.use_pn_shared_budget)
            ai.use_fast_move_features = False
            ai.use_pn_shared_budget = True
            ai._history_scores[(1, 7)] = 10
            ai._killer_moves[(3, 0)] = 7
            ai._root_pv_hint = 4
            ai._tt[(1, 2)] = (1, 0.0, "EXACT", 4)
            ai.configure(name)
            self.assertFalse(ai.use_fast_move_features, name)
            self.assertFalse(ai.use_pn_shared_budget, name)
            self.assertEqual(ai._history_scores, {}, name)
            self.assertEqual(ai._killer_moves, {}, name)
            self.assertIsNone(ai._root_pv_hint, name)
            self.assertEqual(ai._tt, {}, name)
            # Reconfiguring after toggling experimental defaults cannot leak them.
            ai.use_fast_move_features = True
            ai.use_pn_shared_budget = True
            ai.configure(name)
            self.assertFalse(ai.use_fast_move_features, name)
            self.assertFalse(ai.use_pn_shared_budget, name)

    def test_double_threat_is_distinct_winning_cells(self):
        for k in (3, 4, 5, 7):
            n = k + 4
            board = blank(n)
            board[2][2:k] = [1] * (k - 2)
            ai = GomokuAI(1, n, k)
            p = _Position(ai, board)
            p.put(2 * n + k, 1)
            self.assertEqual(set(p.wins[1]), {2 * n + 1, 2 * n + k + 1})
            self.assertGreater(ai.evaluate(p, 1), 500000)
            p.undo(2 * n + k, 1)

    def test_search_creates_cross_double_threat(self):
        board = blank(7)
        board[3][1] = board[3][2] = 1
        board[1][3] = board[2][3] = 1
        board[3][0] = board[0][3] = 2
        board[6][6] = board[6][5] = 2
        ai = GomokuAI(1, 7, 4)
        row, col = ai.get_move(board, None, 0.2)
        self.assertIsNone(arena.validate_move((row, col), board))
        board[row][col] = 1
        self.assertGreaterEqual(len(oracle_moves(board, 1, 4)), 2)

    def test_game_win_draw_and_invalid_moves(self):
        from gomoku_game import GomokuGame
        game = GomokuGame(5, 3)
        with self.assertRaises(ValueError):
            game.play((True, 0))
        for move in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
            game.play(move)
        self.assertEqual(game.winner, 1)
        with self.assertRaises(ValueError):
            game.play((4, 4))
        game = GomokuGame(3, 3)
        for move in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 0),
                     (1, 2), (2, 1), (2, 0), (2, 2)):
            game.play(move)
        self.assertEqual(game.winner, 0)

    def test_short_time_input_unchanged_and_legal(self):
        for n, k in ((5, 3), (9, 4), (15, 5), (21, 6)):
            ai = GomokuAI(2, n, k)
            board = blank(n)
            board[n // 2][n // 2] = 1
            snapshot = [row[:] for row in board]
            for limit in (0.0001, 0.001, 0.003, 0.01, 0.03):
                start = time.perf_counter()
                move = ai.get_move(board, (n // 2, n // 2), limit)
                elapsed = time.perf_counter() - start
                self.assertIsNone(arena.validate_move(move, board))
                self.assertEqual(board, snapshot)
                self.assertLess(elapsed, limit, (n, k, limit, elapsed))

    def test_near_full_and_full_board(self):
        board = [[1, 2, 1], [1, 2, 2], [2, 1, 0]]
        ai = GomokuAI(1, 3, 3)
        self.assertEqual(ai.get_move(board, (2, 1), 0.1), (2, 2))
        board[2][2] = 1
        self.assertFalse(oracle_win(board, 1, 3))
        self.assertFalse(oracle_win(board, 2, 3))
        self.assertEqual(ai.get_move(board, None, 0.1), (-1, -1))

    def test_timeout_retains_complete_iteration(self):
        class ForcedTimeout(GomokuAI):
            def _search_root(self, position, depth, moves):
                if depth == 1:
                    return moves[-1], 0.0
                raise SearchTimeout
        ai = ForcedTimeout(1, 5, 3)
        board = blank(5)
        board[2][2] = 2
        p = _Position(ai, board)
        moves = ai.generate_candidates(p, 1)
        ai.stats = {"depth": 0}
        self.assertEqual(ai._iterative_deepening(p, moves, moves[0]), moves[-1])
        self.assertEqual(ai.stats["depth"], 1)

    def test_timeout_restores_private_board(self):
        class ForcedTimeout(GomokuAI):
            def _alphabeta(self, *args, **kwargs):
                raise SearchTimeout
        ai = ForcedTimeout(1, 5, 3)
        board = blank(5)
        board[2][2] = 2
        p = _Position(ai, board)
        snapshot = fingerprint(p)
        with self.assertRaises(SearchTimeout):
            ai._search_root(p, 2, ai.generate_candidates(p, 1))
        self.assertEqual(fingerprint(p), snapshot)

    def test_small_board_negamax_matches_exact_minimax(self):
        @lru_cache(None)
        def solve(cells, player):
            board = [list(cells[r * 3:(r + 1) * 3]) for r in range(3)]
            if oracle_win(board, 3 - player, 3):
                return -1
            if 0 not in cells:
                return 0
            values = []
            for i, value in enumerate(cells):
                if value == 0:
                    new = list(cells)
                    new[i] = player
                    values.append(-solve(tuple(new), 3 - player))
            return max(values)
        rng = random.Random(30)
        ai = GomokuAI(1, 3, 3)
        for _ in range(30):
            board = legal_random_board(3, 3, rng, rng.randrange(2, 8))
            p = _Position(ai, board)
            player = 1 if p.cells.count(1) == p.cells.count(2) else 2
            ai.stats = {"nodes": 0, "cutoffs": 0}
            score = ai._alphabeta(p, p.empty_count, -float("inf"), float("inf"), player, None, 0)
            result = 1 if score > MATE / 2 else -1 if score < -MATE / 2 else 0
            self.assertEqual(result, solve(tuple(p.cells), player), board)

    def test_tt_preserves_fixed_depth_value_and_bounds(self):
        rng = random.Random(572)
        for _ in range(15):
            board = legal_random_board(5, 3, rng, rng.randrange(2, 9))
            results = []
            for config in ("baseline", "tt"):
                ai = GomokuAI(1, 5, 3).configure(config)
                p = _Position(ai, board)
                ai.stats = {"nodes": 0, "cutoffs": 0}
                score = ai._alphabeta(p, 3, -float("inf"), float("inf"), 1, None, 0)
                results.append(score)
                if config == "tt":
                    # Re-use exact and fail-high/fail-low entries under full windows.
                    repeat = ai._alphabeta(p, 3, -float("inf"), float("inf"), 1, None, 0)
                    self.assertAlmostEqual(score, repeat)
                    for alpha, beta in ((score - 2, score - 1), (score + 1, score + 2)):
                        ai._tt.clear()
                        ai._alphabeta(p, 3, alpha, beta, 1, None, 0)
                        full = ai._alphabeta(p, 3, -float("inf"), float("inf"), 1, None, 0)
                        self.assertAlmostEqual(score, full, delta=1e-6)
            self.assertAlmostEqual(*results, delta=1e-6)

    def test_tt_depth_replacement_and_capacity(self):
        board = blank(7)
        board[3][3] = 1
        ai = GomokuAI(2, 7, 4).configure("tt")
        ai.use_tt_depth_replacement = True
        ai._deadline = float("inf")
        position = _Position(ai, board)
        key = (position.bits[1], position.bits[2], 2, 0, 0, None)
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._tt[key] = (5, 123.0, "EXACT", 0)
        self.assertEqual(ai._alphabeta(position, 2, -float("inf"), float("inf"),
                                       2, None, 0, 0), 123.0)
        self.assertEqual(ai._tt[key][0], 5)  # A shallower request cannot replace it.

        for old_depth, requested_depth in ((0, 1), (1, 1), (1, 2)):
            ai._tt.clear()
            ai._tt[key] = (old_depth, 1e100, "UPPER", 0)
            ai.stats = {"nodes": 0, "cutoffs": 0}
            ai._alphabeta(position, requested_depth, -float("inf"), float("inf"),
                          2, None, 0, 0)
            self.assertEqual(ai._tt[key][0], requested_depth)

        ai.tt_limit = 1
        ai._tt.clear()
        other_key = (position.bits[1], position.bits[2], 2, 1, 0, None)
        ai._tt[other_key] = (9, 9.0, "EXACT", 0)
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._alphabeta(position, 1, -float("inf"), float("inf"), 2, None, 0, 0)
        self.assertEqual(set(ai._tt), {other_key})

    def test_tt_detailed_statistics_and_key_dimensions(self):
        board = blank(7)
        board[3][3] = 1
        ai = GomokuAI(2, 7, 4).configure("tt")
        ai.use_history_ordering = True
        ai._deadline = float("inf")
        position = _Position(ai, board)
        key = (position.bits[1], position.bits[2], 2, 0, 0, None)
        moves = ai.generate_candidates(position, 2)
        hint = next(cell for cell in moves
                    if cell not in position.wins[1] and cell not in position.wins[2]
                    and not any((position.counts[wid][1] == ai.win_length - 2 and not position.counts[wid][2])
                                or (position.counts[wid][2] == ai.win_length - 2 and not position.counts[wid][1])
                                for wid in ai.cell_windows[cell]))
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._tt[key] = (0, 0.0, "UPPER", hint)
        ai._alphabeta(position, 1, -float("inf"), float("inf"), 2, None, 0, 0)
        self.assertEqual(ai.stats.get("tt_found"), 1)
        self.assertEqual(ai.stats.get("tt_depth_qualified", 0), 0)
        self.assertEqual(ai.stats.get("tt_hits", 0), 0)
        self.assertGreaterEqual(ai.stats.get("tt_ordering", 0), 1)

        ai._tt.clear()
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._tt[key] = (2, 42.0, "EXACT", hint)
        self.assertEqual(ai._alphabeta(position, 1, -float("inf"), float("inf"),
                                       2, None, 0, 0), 42.0)
        self.assertEqual(ai.stats.get("tt_found"), 1)
        self.assertEqual(ai.stats.get("tt_depth_qualified"), 1)
        self.assertEqual(ai.stats.get("tt_hits"), 1)
        self.assertEqual(ai.stats.get("tt_cutoffs"), 1)

        ai._tt.clear()
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._tt[key] = (2, 2.0, "LOWER", hint)
        ai._alphabeta(position, 1, 0.0, 1.0, 2, None, 0, 0)
        self.assertEqual(ai.stats.get("tt_cutoffs"), 1)

        ai._tt.clear()
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._tt[key] = (2, 42.0, "EXACT", hint)
        ai._alphabeta(position, 1, -float("inf"), float("inf"), 2, None, 1, 0)
        self.assertEqual(ai.stats.get("tt_found", 0), 0)  # Different ply.
        ai.stats = {"nodes": 0, "cutoffs": 0}
        ai._alphabeta(position, 1, -float("inf"), float("inf"), 2, None, 0, 1)
        self.assertEqual(ai.stats.get("tt_found", 0), 0)  # Different extension budget.

    def test_tt_depth_replacement_short_budget_is_legal_and_nonmutating(self):
        ai = GomokuAI(1, 7, 4).configure("tt")
        ai.use_tt_depth_replacement = True
        board = blank(7)
        board[3][3] = 2
        before = [row[:] for row in board]
        move = ai.get_move(board, (3, 3), 0.001)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, before)
        for key in ("tt_found", "tt_ordering", "tt_depth_qualified", "tt_cutoffs"):
            self.assertIn(key, ai.stats)

    def test_pvs_matches_full_window_fixed_depth_across_board_sizes(self):
        fixtures = build_fixtures()
        selected = [
            next(f for f in fixtures if f["id"] == "n5_k3_open_sparse"),
            next(f for f in fixtures if f["id"] == "n9_k4_open_sparse"),
            next(f for f in fixtures if f["id"] == "n15_k5_open_sparse"),
            next(f for f in fixtures if f["id"] == "n15_k15_open_sparse"),
            next(f for f in fixtures if f["id"] == "n5_k5_near_full_01"),
        ]
        scouts = 0
        for fixture in selected:
            scores = []
            for enabled in (False, True):
                ai = GomokuAI(fixture["player"], fixture["N"], fixture["K"]).configure("baseline")
                ai.use_pvs = enabled
                ai.max_depth = 2
                ai._deadline = float("inf")
                ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                            "tt_hits": 0, "tt_stores": 0, "extensions": 0,
                            "pvs_scouts": 0, "pvs_researches": 0}
                position = _Position(ai, fixture["board"])
                saved = fingerprint(position)
                moves = ai.generate_candidates(position, fixture["player"])
                ai._iterative_deepening(position, moves, moves[0])
                scores.append(ai.stats["score"])
                scouts += ai.stats["pvs_scouts"]
                self.assertEqual(fingerprint(position), saved, fixture["id"])
            self.assertAlmostEqual(scores[0], scores[1], delta=1e-6, msg=fixture["id"])
        self.assertGreater(scouts, 0)

    def test_pvs_tactics_short_budget_and_timeout_restore(self):
        n, k = 7, 4
        own_win = blank(n)
        own_win[3][1:4] = [1] * 3
        opponent_win = blank(n)
        opponent_win[3][1:4] = [2] * 3
        for position_board, expected in ((own_win, (3, 0)), (opponent_win, (3, 0))):
            ai = GomokuAI(1, n, k)
            ai.use_pvs = True
            move = ai.get_move(position_board, None, 0.05)
            self.assertEqual(move, expected)

        cross = blank(7)
        cross[3][1] = cross[3][2] = 1
        cross[1][3] = cross[2][3] = 1
        cross[3][0] = cross[0][3] = 2
        cross[6][6] = cross[6][5] = 2
        ai = GomokuAI(1, 7, 4)
        ai.use_pvs = True
        cross_before = [row[:] for row in cross]
        move = ai.get_move(cross, None, 0.2)
        self.assertIsNone(arena.validate_move(move, cross))
        after = [row[:] for row in cross]
        after[move[0]][move[1]] = 1
        self.assertGreaterEqual(len(oracle_moves(after, 1, 4)), 2)
        self.assertEqual(cross, cross_before)

        board = blank(7)
        board[3][3] = 2
        before = [row[:] for row in board]
        ai = GomokuAI(1, 7, 4)
        ai.use_pvs = True
        move = ai.get_move(board, (3, 3), 0.001)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, before)
        self.assertIn("pvs_scouts", ai.stats)
        self.assertIn("pvs_researches", ai.stats)

        class TimeoutAfterFirstIteration(GomokuAI):
            def _alphabeta(self, position, depth, *args, **kwargs):
                if self.stats.get("depth", 0) >= 1 and depth == 0:
                    raise SearchTimeout
                return super()._alphabeta(position, depth, *args, **kwargs)

        timeout_ai = TimeoutAfterFirstIteration(1, 7, 4)
        timeout_ai.use_pvs = True
        timeout_ai.max_depth = 3
        timeout_ai._deadline = float("inf")
        timeout_ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                            "tt_hits": 0, "tt_stores": 0, "extensions": 0,
                            "pvs_scouts": 0, "pvs_researches": 0}
        timeout_position = _Position(timeout_ai, before)
        timeout_saved = fingerprint(timeout_position)
        timeout_moves = timeout_ai.generate_candidates(timeout_position, 1)
        chosen = timeout_ai._iterative_deepening(timeout_position, timeout_moves,
                                                 timeout_moves[0])
        self.assertEqual(timeout_ai.stats["depth"], 1)
        self.assertIn(chosen, timeout_moves)
        self.assertEqual(fingerprint(timeout_position), timeout_saved)

    def test_aspiration_matches_full_window_across_board_sizes(self):
        fixtures = build_fixtures()
        selected = [
            next(f for f in fixtures if f["id"] == "n5_k3_open_sparse"),
            next(f for f in fixtures if f["id"] == "n9_k4_open_sparse"),
            next(f for f in fixtures if f["id"] == "n15_k15_open_sparse"),
            next(f for f in fixtures if f["id"] == "n5_k5_near_full_01"),
        ]
        for fixture in selected:
            scores = []
            for aspiration, pvs in ((False, False), (True, False), (True, True)):
                ai = GomokuAI(fixture["player"], fixture["N"], fixture["K"]).configure("baseline")
                ai.use_aspiration = aspiration
                ai.use_pvs = pvs
                ai.max_depth = 2
                ai._deadline = float("inf")
                ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                            "aspiration_fail_low": 0, "aspiration_fail_high": 0,
                            "aspiration_researches": 0}
                position = _Position(ai, fixture["board"])
                saved = fingerprint(position)
                moves = ai.generate_candidates(position, fixture["player"])
                ai._iterative_deepening(position, moves, moves[0])
                scores.append(ai.stats["score"])
                self.assertEqual(fingerprint(position), saved, fixture["id"])
            self.assertAlmostEqual(scores[0], scores[1], delta=1e-6, msg=fixture["id"])

    def test_aspiration_researches_fail_low_and_high(self):
        board = blank(7)
        board[3][3] = 2
        baseline = GomokuAI(1, 7, 4).configure("baseline")
        baseline.max_depth = 2
        baseline._deadline = float("inf")
        baseline.stats = {"nodes": 0, "cutoffs": 0, "depth": 0}
        position = _Position(baseline, board)
        moves = baseline.generate_candidates(position, 1)
        baseline._iterative_deepening(position, moves, moves[0])
        expected_score = baseline.stats["score"]

        for seed, counter in ((5000.0, "aspiration_fail_low"),
                              (-100000.0, "aspiration_fail_high")):
            class SeededFirstLayer(GomokuAI):
                def _search_root(self, position, depth, moves,
                                 alpha=-float("inf"), beta=float("inf")):
                    if depth == 1:
                        return moves[0], seed
                    return super()._search_root(position, depth, moves, alpha, beta)

            ai = SeededFirstLayer(1, 7, 4).configure("baseline")
            ai.use_aspiration = True
            ai.max_depth = 2
            ai._deadline = float("inf")
            ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                        "aspiration_fail_low": 0, "aspiration_fail_high": 0,
                        "aspiration_researches": 0}
            p = _Position(ai, board)
            p_moves = ai.generate_candidates(p, 1)
            ai._iterative_deepening(p, p_moves, p_moves[0])
            self.assertGreater(ai.stats[counter], 0, (seed, dict(ai.stats)))
            self.assertGreater(ai.stats["aspiration_researches"], 0)
            self.assertEqual(ai.stats["depth"], 2)
            self.assertAlmostEqual(ai.stats["score"], expected_score, delta=1e-6)

    def test_aspiration_timeout_during_research_keeps_previous_layer(self):
        class TimeoutOnResearch(GomokuAI):
            def _search_root(self, position, depth, moves,
                             alpha=-float("inf"), beta=float("inf")):
                if depth == 1:
                    return super()._search_root(position, depth, moves, alpha, beta)
                if self._research_calls == 0:
                    self._research_calls += 1
                    return moves[0], alpha  # Force fail-low and start a wider search.
                raise SearchTimeout

        board = blank(7)
        board[3][3] = 2
        ai = TimeoutOnResearch(1, 7, 4).configure("baseline")
        ai.use_aspiration = True
        ai.max_depth = 3
        ai._research_calls = 0
        ai._deadline = float("inf")
        ai.stats = {"nodes": 0, "cutoffs": 0, "depth": 0,
                    "aspiration_fail_low": 0, "aspiration_fail_high": 0,
                    "aspiration_researches": 0}
        position = _Position(ai, board)
        saved = fingerprint(position)
        moves = ai.generate_candidates(position, 1)
        chosen = ai._iterative_deepening(position, moves, moves[0])
        self.assertEqual(ai.stats["depth"], 1)
        self.assertTrue(ai.stats["timed_out"])
        self.assertIn(chosen, moves)
        self.assertEqual(fingerprint(position), saved)

    def test_aspiration_forced_moves_and_short_budget(self):
        own_win = blank(7)
        own_win[3][1:4] = [1] * 3
        opponent_win = blank(7)
        opponent_win[3][1:4] = [2] * 3
        for board, expected in ((own_win, (3, 0)), (opponent_win, (3, 0))):
            ai = GomokuAI(1, 7, 4)
            ai.use_aspiration = True
            self.assertFalse(ai.use_pvs)
            self.assertEqual(ai.get_move(board, None, 0.05), expected)

        board = blank(7)
        board[3][3] = 2
        saved = [row[:] for row in board]
        ai = GomokuAI(1, 7, 4)
        ai.use_aspiration = True
        move = ai.get_move(board, (3, 3), 0.001)
        self.assertIsNone(arena.validate_move(move, board))
        self.assertEqual(board, saved)
        self.assertEqual(ai.stats["depth"], 0)

    def test_aspiration_tt_bound_regression_sparse_15x15(self):
        for black_cell, white_cell in (((0, 0), (14, 14)),
                                       ((0, 14), (14, 0))):
            board = blank(15)
            board[black_cell[0]][black_cell[1]] = 1
            board[white_cell[0]][white_cell[1]] = 2
            saved = [row[:] for row in board]
            results = []
            for aspiration in (False, True):
                ai = GomokuAI(1, 15, 5).configure("B2")
                ai.use_fast_move_features = True
                ai.use_aspiration = aspiration
                ai.max_depth = 3
                move = ai.get_move(board, white_cell, 3.0)
                self.assertEqual(ai.stats["depth"], 3)
                self.assertEqual(board, saved)
                results.append((ai.stats["score"], move))
            self.assertAlmostEqual(results[0][0], results[1][0], delta=1e-6)
            self.assertEqual(results[0][1], results[1][1])
            self.assertEqual(results[0][1], (1, 2) if black_cell == (0, 0) else (1, 12))

    def test_threat_extension_at_horizon_and_budget(self):
        board = blank(5)
        board[0][0:2] = [1, 1]
        ai = GomokuAI(2, 5, 3).configure("tt_extension")
        p = _Position(ai, board)
        ai.stats = {"nodes": 0, "cutoffs": 0}
        score = ai._alphabeta(p, 0, -float("inf"), float("inf"), 2, None, 0, 1)
        self.assertGreater(score, -MATE / 2)
        self.assertNotEqual(score, ai.evaluate(p, 2))
        self.assertEqual(ai.stats["extensions"], 1)
        ai.stats = {"nodes": 0, "cutoffs": 0}
        score = ai._alphabeta(p, 0, -float("inf"), float("inf"), 2, None, 0, 0)
        self.assertEqual(score, ai.evaluate(p, 2))
        self.assertEqual(ai.stats.get("extensions", 0), 0)

    def test_proven_tactics_before_depth_cutoff(self):
        board = blank(5)
        board[2][1:3] = [1, 1]
        for config in ("baseline", "tt", "tt_extension"):
            ai = GomokuAI(2, 5, 3).configure(config)
            ai.stats = {"nodes": 0, "cutoffs": 0}
            p = _Position(ai, board)
            score = ai._alphabeta(p, 0, -float("inf"), float("inf"), 2, None, 0, 0)
            self.assertLess(score, -MATE / 2)
            own = ai._alphabeta(p, 0, -float("inf"), float("inf"), 1, None, 0, 0)
            self.assertGreater(own, MATE / 2)

    def test_all_configs_safe_and_tt_bounded(self):
        board = blank(9)
        board[4][4] = 2
        for config in ("baseline", "tt", "tt_extension"):
            ai = GomokuAI(1, 9, 4).configure(config)
            ai.tt_limit = 10
            saved = [row[:] for row in board]
            move = ai.get_move(board, (4, 4), 0.05)
            self.assertIsNone(arena.validate_move(move, board))
            self.assertEqual(board, saved)
            self.assertLessEqual(len(ai._tt), 10)

    def test_assignment_parameter_matrix(self):
        rng = random.Random(20260928)
        for n in range(5, 16):
            for k in range(3, n + 1):
                board = legal_random_board(n, k, rng, n * n // 3)
                player = 1 if sum(row.count(1) for row in board) == sum(row.count(2) for row in board) else 2
                ai = GomokuAI(player, n, k)
                before = [row[:] for row in board]
                move = ai.get_move(board, None, 0.01)
                self.assertIsNone(arena.validate_move(move, board), (n, k, move))
                self.assertEqual(board, before)
                self.assertLess(ai.stats["elapsed"], 0.01)

    def test_multiple_nested_timeout_undo(self):
        class ForcedTimeout(GomokuAI):
            checks = None

            def _check_time(self):
                if self.checks is not None:
                    self.checks -= 1
                    if self.checks <= 0:
                        raise SearchTimeout
        ai = ForcedTimeout(1, 7, 4).configure("tt_extension")
        board = blank(7)
        board[3][3] = 1
        board[3][4] = 2
        p = _Position(ai, board)
        saved = fingerprint(p)
        moves = ai.generate_candidates(p, 1)
        for cutoff in (2, 5, 30, 70, 150):
            ai.stats = {"nodes": 0, "cutoffs": 0}
            ai.checks = cutoff
            with self.assertRaises(SearchTimeout):
                ai._search_root(p, 5, moves)
            self.assertEqual(fingerprint(p), saved)
            ai.checks = None

    def test_last_moves_are_independent_for_both_players(self):
        from gomoku_game import GomokuGame
        game = GomokuGame(7, 4)
        for move in ((3, 3), (3, 4), (2, 3), (4, 4)):
            game.play(move)
        self.assertEqual(game.last_moves, {1: (2, 3), 2: (4, 4)})
        game.play((2, 2))
        self.assertEqual(game.last_moves, {1: (2, 2), 2: (4, 4)})

    def test_root_move_selection_tolerance_n7_k5_depth4_stability(self):
        """Verify root move selection tolerance prevents even-depth horizon slips on (7, 5)."""
        # Game 19 ply 6: Black has (3, 3), (2, 2), (2, 4); White has (5, 5), (4, 4).
        # White (player 2) must defend against the anti-diagonal threat by choosing (4, 2).
        board19 = blank(7)
        for r, c, p in ((3, 3, 1), (5, 5, 2), (2, 2, 1), (4, 4, 2), (2, 4, 1)):
            board19[r][c] = p
        ai19 = GomokuAI(2, 7, 5)
        ai19.max_depth = 4
        ai19._deadline = float("inf")
        move19 = ai19.get_move(board19, (2, 4), 10.0)
        self.assertEqual(move19, (4, 2))

        # Game 21 ply 6 (symmetric mirror): Black has (3, 3), (2, 4), (2, 2); White has (5, 1), (4, 2).
        # White must defend against the main-diagonal threat by choosing (4, 4).
        board21 = blank(7)
        for r, c, p in ((3, 3, 1), (5, 1, 2), (2, 4, 1), (4, 2, 2), (2, 2, 1)):
            board21[r][c] = p
        ai21 = GomokuAI(2, 7, 5)
        ai21.max_depth = 4
        ai21._deadline = float("inf")
        move21 = ai21.get_move(board21, (2, 2), 10.0)
        self.assertEqual(move21, (4, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
