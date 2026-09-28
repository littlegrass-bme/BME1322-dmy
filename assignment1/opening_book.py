"""Compact, symmetry-canonical opening book storage for Gomoku."""

import gzip
import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
MAX_BOOK_PLIES = 6
LOCAL_RADIUS = 2
LOCAL_SIZE = LOCAL_RADIUS * 2 + 1
INVERSE_TRANSFORM = (0, 3, 2, 1, 4, 5, 6, 7)


def transform_coord(row, col, n, transform_id):
    """Map a board coordinate through one of the eight D4 symmetries."""
    if not 0 <= transform_id < 8:
        raise ValueError("transform_id must be in 0..7")
    return (
        (row, col),
        (col, n - 1 - row),
        (n - 1 - row, n - 1 - col),
        (n - 1 - col, row),
        (n - 1 - row, col),
        (row, n - 1 - col),
        (col, row),
        (n - 1 - col, n - 1 - row),
    )[transform_id]


def inverse_transform_coord(row, col, n, transform_id):
    """Map a transformed coordinate back to the original board."""
    return transform_coord(row, col, n, INVERSE_TRANSFORM[transform_id])


def _validated_board(board, player_id, n, k):
    try:
        n = int(n)
        k = int(k)
        if player_id not in (1, 2) or n < 1 or not 3 <= k <= n:
            return None
        if len(board) != n or any(len(row) != n for row in board):
            return None
        flat = [value for row in board for value in row]
        if any(value not in (0, 1, 2) for value in flat):
            return None
        if sum(value != 0 for value in flat) > MAX_BOOK_PLIES:
            return None
        for r, row in enumerate(board):
            for c, value in enumerate(row):
                if value and not in_local_zone(r, c, n):
                    return None
        return n, k, flat
    except (TypeError, ValueError, AttributeError):
        return None


def in_local_zone(row, col, n):
    """D4-invariant center zone with a maximum side length of five cells.

    Odd boards use exactly 5x5; even boards use the largest centered square
    whose cells remain within radius two of the geometric board center.
    """
    return (abs(2 * row - (n - 1)) <= 2 * LOCAL_RADIUS
            and abs(2 * col - (n - 1)) <= 2 * LOCAL_RADIUS)


def canonicalize(board, player_id, n, k):
    """Return ``(key, transform_id)`` for the lexicographically least D4 form."""
    validated = _validated_board(board, player_id, n, k)
    if validated is None:
        return None
    n, k, flat = validated
    local_origin = max(0, (n - 4) // 2)
    best = None
    best_transform = 0
    for transform_id in range(8):
        local = [0] * (LOCAL_SIZE * LOCAL_SIZE)
        for cell, value in enumerate(flat):
            if not value:
                continue
            r, c = divmod(cell, n)
            tr, tc = transform_coord(r, c, n, transform_id)
            lr, lc = tr - local_origin, tc - local_origin
            if not (0 <= lr < LOCAL_SIZE and 0 <= lc < LOCAL_SIZE):
                return None
            local[lr * LOCAL_SIZE + lc] = 1 if value == player_id else 2
        pattern = "".join(str(value) for value in local)
        if best is None or pattern < best:
            best, best_transform = pattern, transform_id
    return f"{n}:{k}:{best}", best_transform


def canonical_key(board, player_id, n, k):
    """Return the canonical position key, or ``None`` for unsupported states."""
    result = canonicalize(board, player_id, n, k)
    return result[0] if result is not None else None


class OpeningBook:
    """In-memory opening book persisted as compact deterministic JSON.gz."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.entries = {}
        if self.path is not None:
            self.load(self.path)

    def lookup(self, board, player_id, n, k):
        result = canonicalize(board, player_id, n, k)
        if result is None:
            return None
        key, transform_id = result
        record = self.entries.get(key)
        if not isinstance(record, dict):
            return None
        move, score = record.get("move"), record.get("score")
        try:
            if not isinstance(move, (list, tuple)) or len(move) != 2:
                return None
            cr, cc = int(move[0]), int(move[1])
            if not (0 <= cr < n and 0 <= cc < n):
                return None
            original = inverse_transform_coord(cr, cc, n, transform_id)
            r, c = original
            if board[r][c] != 0 or not in_local_zone(r, c, n):
                return None
            score = float(score)
            if not math.isfinite(score):
                return None
            return (r, c), score
        except (TypeError, ValueError, IndexError):
            return None

    def store(self, board, player_id, n, k, move, score):
        """Store a supported position and its best move in canonical coordinates."""
        result = canonicalize(board, player_id, n, k)
        if result is None:
            return False
        key, transform_id = result
        try:
            if not isinstance(move, (list, tuple)) or len(move) != 2:
                return False
            r, c = int(move[0]), int(move[1])
            score = float(score)
            if not (0 <= r < n and 0 <= c < n) or board[r][c] != 0:
                return False
            if not in_local_zone(r, c, n):
                return False
            if not math.isfinite(score):
                return False
            canonical_move = transform_coord(r, c, n, transform_id)
        except (TypeError, ValueError, IndexError):
            return False
        self.entries[key] = {"move": list(canonical_move), "score": score}
        return True

    def save(self, path=None):
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("an output path is required")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"schema_version": SCHEMA_VERSION, "entries": self.entries},
                             ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        with target.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                compressed.write(payload)
        self.path = target

    def load(self, path=None):
        target = Path(path) if path is not None else self.path
        self.entries = {}
        if target is None:
            return False
        self.path = target
        try:
            with gzip.open(target, "rt", encoding="utf-8") as stream:
                payload = json.load(stream)
            if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
                return False
            entries = payload.get("entries")
            if not isinstance(entries, dict):
                return False
            self.entries = entries
            return True
        except (OSError, EOFError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            self.entries = {}
            return False
