"""Independent rule oracle, protocol, tactical and search regression tests."""

import inspect
import random
import sys
import time
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arena
from gomoku_ai import GomokuAI, MATE, SearchTimeout, _Position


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
        cls, _ = arena.load_ai(Path(__file__).resolve().parents[1] / "gomoku_ai.py")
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
            "B0": (False, False, False, False),
            "B1": (True, False, False, False),
            "B2": (True, True, False, False),
            "B3": (True, True, True, False),
            "B4": (True, True, True, True),
        }
        for name, flags in expected.items():
            ai = GomokuAI(1, 9, 5).configure(name)
            self.assertEqual((ai.enable_tt, ai.enable_threat_extension,
                              ai.enable_progressive_neighborhood, ai.enable_opening_book), flags)
        ai = GomokuAI(1, 9, 5).configure("B4")
        ai.enable_tt = False
        ai.enable_threat_extension = False
        ai.enable_progressive_neighborhood = False
        ai.enable_opening_book = False
        self.assertEqual((ai.use_tt, ai.use_threat_extension,
                          ai.enable_progressive_neighborhood, ai.enable_opening_book),
                         (False, False, False, False))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
