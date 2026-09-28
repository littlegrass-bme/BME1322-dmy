"""Regression coverage for D4 and side-normalized offline opening books."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gomoku_ai import GomokuAI
from opening_book import (OpeningBook, canonical_key, inverse_transform_coord,
                          transform_coord)


def blank(n):
    return [[0] * n for _ in range(n)]


def transformed(board, transform_id):
    n = len(board)
    result = blank(n)
    for r in range(n):
        for c in range(n):
            tr, tc = transform_coord(r, c, n, transform_id)
            result[tr][tc] = board[r][c]
    return result


class OpeningBookTests(unittest.TestCase):
    def test_all_d4_transforms_have_correct_inverse(self):
        n = 15
        for transform_id in range(8):
            for r in range(n):
                for c in range(n):
                    transformed_coord = transform_coord(r, c, n, transform_id)
                    self.assertEqual(inverse_transform_coord(*transformed_coord, n, transform_id),
                                     (r, c))

    def test_symmetric_positions_share_key_and_move_is_inverse_mapped(self):
        n, k, center = 15, 5, 7
        board = blank(n)
        board[center][center] = 1
        board[center + 1][center] = 2
        board[center - 2][center + 1] = 1
        board[center + 2][center - 1] = 2
        move = center - 1, center + 1
        key = canonical_key(board, 1, n, k)
        book = OpeningBook()
        self.assertTrue(book.store(board, 1, n, k, move, 7.25))
        for transform_id in range(8):
            other = transformed(board, transform_id)
            self.assertEqual(canonical_key(other, 1, n, k), key)
            expected = transform_coord(*move, n, transform_id)
            self.assertEqual(book.lookup(other, 1, n, k), (expected, 7.25))

    def test_color_and_side_to_move_normalization(self):
        n, k = 9, 4
        board = blank(n)
        board[4][4], board[4][5], board[3][4] = 1, 2, 1
        swapped = [[3 - value if value else 0 for value in row] for row in board]
        self.assertEqual(canonical_key(board, 1, n, k), canonical_key(swapped, 2, n, k))
        self.assertNotEqual(canonical_key(board, 1, n, k), canonical_key(board, 2, n, k))

    def test_key_includes_n_and_k_and_rejects_out_of_book_positions(self):
        board = blank(9)
        board[4][4] = 1
        key = canonical_key(board, 1, 9, 4)
        self.assertNotEqual(key, canonical_key(board, 1, 9, 5))
        other = blank(11)
        other[5][5] = 1
        self.assertNotEqual(key, canonical_key(other, 1, 11, 4))
        self.assertIsNone(canonical_key(board, 1, 9, 2))
        outside = blank(9)
        outside[0][0] = 1
        self.assertIsNone(canonical_key(outside, 1, 9, 4))
        too_many = blank(9)
        for cell in range(7):
            too_many[4][cell + 1] = 1 if cell % 2 == 0 else 2
        self.assertIsNone(canonical_key(too_many, 1, 9, 4))

    def test_even_board_zone_is_d4_invariant(self):
        n, k = 8, 5
        board = blank(n)
        board[3][3] = 1
        board[4][3] = 2
        key = canonical_key(board, 1, n, k)
        for transform_id in range(8):
            self.assertEqual(canonical_key(transformed(board, transform_id), 1, n, k), key)

    def test_gzip_round_trip_and_missing_or_corrupt_file_are_misses(self):
        n, k = 7, 3
        board = blank(n)
        board[3][3] = 1
        book = OpeningBook()
        self.assertTrue(book.store(board, 2, n, k, (3, 4), 1.5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.json.gz"
            book.save(path)
            self.assertEqual(OpeningBook(path).lookup(board, 2, n, k), ((3, 4), 1.5))
            self.assertIsNone(OpeningBook(path.with_name("missing.gz")).lookup(board, 2, n, k))
            path.write_bytes(b"not a gzip")
            self.assertIsNone(OpeningBook(path).lookup(board, 2, n, k))

    def test_ai_book_hit_and_miss_fallback(self):
        n, k = 15, 5
        book_path = Path(__file__).resolve().parents[1] / "experiments" / "opening_book_15_5.json.gz"
        board = blank(n)
        board[7][7] = 1
        ai = GomokuAI(2, n, k).configure("B4")
        ai.opening_book_path = book_path
        move = ai.get_move(board, (7, 7), 0.1)
        self.assertEqual(ai.stats["book_lookups"], 1)
        self.assertEqual(ai.stats["book_hits"], 1)
        self.assertEqual(board[move[0]][move[1]], 0)

        ai = GomokuAI(2, n, k).configure("B4")
        ai.opening_book_path = book_path.with_name("absent-book.json.gz")
        move = ai.get_move(board, (7, 7), 0.05)
        self.assertEqual(ai.stats["book_lookups"], 1)
        self.assertEqual(ai.stats["book_hits"], 0)
        self.assertTrue(0 <= move[0] < n and 0 <= move[1] < n)

    def test_immediate_win_precedes_book(self):
        class BadBook:
            def lookup(self, *args):
                return (0, 0), 0

        n = k = 5
        board = blank(n)
        board[0][:4] = [1] * 4
        ai = GomokuAI(1, n, k).configure("B4")
        ai._opening_book = BadBook()
        self.assertEqual(ai.get_move(board, None, 0.05), (0, 4))
        self.assertEqual(ai.stats["book_lookups"], 0)


if __name__ == "__main__":
    unittest.main()
