"""Build a small deterministic local opening book with the project's B2 AI."""

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from gomoku_ai import GomokuAI
except Exception as exc:  # provide a direct diagnostic for standalone invocation
    raise SystemExit(f"Cannot import project GomokuAI from {PROJECT_ROOT}: {exc}") from exc

try:
    from opening_book import (LOCAL_RADIUS, OpeningBook, canonical_key,
                              in_local_zone, inverse_transform_coord, transform_coord)
except Exception as exc:
    raise SystemExit(f"Cannot import opening_book.py from {PROJECT_ROOT}: {exc}") from exc


def _blank(n):
    return [[0] * n for _ in range(n)]


def _occupied(board):
    return sum(value != 0 for row in board for value in row)


def _local_cells(n):
    return [(r, c) for r in range(n) for c in range(n) if in_local_zone(r, c, n)]


def _dedupe_add(frontier, board, n, k):
    occupied = _occupied(board)
    player = 1 if sum(row.count(1) for row in board) == sum(row.count(2) for row in board) else 2
    key = canonical_key(board, player, n, k)
    if key is not None and key not in frontier:
        frontier[key] = board


def _ordered_replies(board, last_move, n):
    empties = [cell for cell in _local_cells(n) if board[cell[0]][cell[1]] == 0]
    if last_move is None:
        center = n // 2, n // 2
        return sorted(empties, key=lambda p: (abs(p[0] - center[0]) + abs(p[1] - center[1]), p))
    lr, lc = last_move
    center = n // 2, n // 2
    return sorted(empties, key=lambda p: (max(abs(p[0] - lr), abs(p[1] - lc)),
                                          abs(p[0] - center[0]) + abs(p[1] - center[1]), p))


def build_book(board_size=15, win_length=5, max_plies=6, beam_width=8,
               branching_factor=4, time_limit=0.02):
    """Search bounded opening states; every stored move comes from B2 get_move."""
    if board_size < 5 or not 3 <= win_length <= board_size:
        raise ValueError("require board_size >= 5 and 3 <= win_length <= board_size")
    if not 1 <= max_plies <= 6:
        raise ValueError("max_plies must be in 1..6")
    if beam_width < 1 or branching_factor < 1:
        raise ValueError("beam_width and branching_factor must be positive")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and > 0")

    book = OpeningBook()
    frontiers = {0: {canonical_key(_blank(board_size), 1, board_size, win_length): _blank(board_size)}}
    for ply in range(max_plies):
        states = list(frontiers.get(ply, {}).values())[:beam_width]
        next_frontier = frontiers.setdefault(ply + 1, {})
        skip_frontier = frontiers.setdefault(ply + 2, {}) if ply + 2 < max_plies else None
        for board in states:
            stones1 = sum(row.count(1) for row in board)
            stones2 = sum(row.count(2) for row in board)
            player = 1 if stones1 == stones2 else 2
            ai = GomokuAI(player, board_size, win_length).configure("B2")
            move = ai.get_move(board, None, time_limit)
            if (not isinstance(move, (tuple, list)) or len(move) != 2
                    or not (0 <= move[0] < board_size and 0 <= move[1] < board_size)
                    or board[move[0]][move[1]] != 0):
                continue
            score = ai.stats.get("score", 0.0)
            # The empty-board center is fixed by the opening rule. Every other
            # stored answer must come from a fully completed AlphaBeta layer.
            if ply and ai.stats.get("depth", 0) < 1:
                continue
            book.store(board, player, board_size, win_length, move, score)

            after = [row[:] for row in board]
            r, c = move
            after[r][c] = player
            if ply + 1 < max_plies and not ai.check_win(after, r, c, player):
                _dedupe_add(next_frontier, after, board_size, win_length)
                if skip_frontier is not None:
                    opponent = 3 - player
                    for rr, cc in _ordered_replies(after, move, board_size)[:branching_factor]:
                        response = [row[:] for row in after]
                        response[rr][cc] = opponent
                        opponent_ai = GomokuAI(opponent, board_size, win_length).configure("B2")
                        if not opponent_ai.check_win(response, rr, cc, opponent):
                            _dedupe_add(skip_frontier, response, board_size, win_length)
    return book


def verify_d4_and_lookup():
    """Fast invariants for all D4 maps, canonical keys, and move round trips."""
    n, k, center = 15, 5, 7
    for transform_id in range(8):
        for r in range(n):
            for c in range(n):
                tr, tc = transform_coord(r, c, n, transform_id)
                if inverse_transform_coord(tr, tc, n, transform_id) != (r, c):
                    raise RuntimeError(f"D4 inverse mismatch for transform {transform_id}")

    board = _blank(n)
    board[center - 2][center - 1] = 1
    board[center - 1][center + 2] = 1
    board[center + 1][center - 2] = 2
    board[center + 2][center] = 1
    best_move = center + 2, center + 1
    key = canonical_key(board, 1, n, k)
    book = OpeningBook()
    if not book.store(board, 1, n, k, best_move, 12.5):
        raise RuntimeError("failed to store D4 verification entry")
    if canonical_key(board, 1, n, k + 1) == key:
        raise RuntimeError("canonical key omitted K")
    other_n = 13
    other_board = _blank(other_n)
    other_center = other_n // 2
    other_board[other_center - 2][other_center - 1] = 1
    other_board[other_center - 1][other_center + 2] = 1
    other_board[other_center + 1][other_center - 2] = 2
    other_board[other_center + 2][other_center] = 1
    if canonical_key(other_board, 1, other_n, k) == key:
        raise RuntimeError("canonical key omitted N")
    for transform_id in range(8):
        transformed = _blank(n)
        for r in range(n):
            for c in range(n):
                tr, tc = transform_coord(r, c, n, transform_id)
                transformed[tr][tc] = board[r][c]
        if canonical_key(transformed, 1, n, k) != key:
            raise RuntimeError(f"canonical key mismatch for D4 transform {transform_id}")
        result = book.lookup(transformed, 1, n, k)
        expected = transform_coord(*best_move, n, transform_id)
        if result is None or result[0] != expected or result[1] != 12.5:
            raise RuntimeError(f"lookup move round trip failed for D4 transform {transform_id}")
    return True


def build_parser():
    parser = argparse.ArgumentParser(description="Build a bounded local opening book with the B2 searcher")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("opening_book_15_5.json.gz"))
    parser.add_argument("--board-size", type=int, default=15)
    parser.add_argument("--win-length", type=int, default=5)
    parser.add_argument("--max-plies", type=int, default=6)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--branching-factor", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=0.02)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        verify_d4_and_lookup()
        book = build_book(args.board_size, args.win_length, args.max_plies,
                          args.beam_width, args.branching_factor, args.time_limit)
        book.save(args.output)
        loaded = OpeningBook(args.output)
        empty = _blank(args.board_size)
        opening_move = loaded.lookup(empty, 1, args.board_size, args.win_length)
        if opening_move is None:
            raise RuntimeError("saved book failed its empty-board lookup check")
        size = args.output.stat().st_size
        print(f"saved: {args.output}")
        print(f"states: {len(loaded.entries)}")
        print(f"bytes: {size}")
        print(f"empty-board lookup: move={opening_move[0]}, score={opening_move[1]:.6g}")
        print("D4 round-trip and N/K key checks: passed")
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"opening book build failed: {exc}") from exc


if __name__ == "__main__":
    main()
