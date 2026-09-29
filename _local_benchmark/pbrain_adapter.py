"""Minimal Gomocup protocol adapter kept outside the coursework submission.

It maps Gomocup's (x=column, y=row) coordinates to the course AI's
(row, column) moves. This module is an isolated process adapter; the course AI
does not import or call an external engine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "assignment1"))
from gomoku_ai import GomokuAI  # noqa: E402

CONFIGS = ("B0", "B1", "B2", "B3")
WIN_LENGTH = 5
MAX_BOARD_SIZE = 22  # c-gomoku-cli's documented square-board limit


class ProtocolError(ValueError):
    """Invalid protocol command or game state."""


class Brain:
    def __init__(self, config: str = "B2", ai_factory: Callable = GomokuAI):
        if config not in CONFIGS:
            raise ValueError(f"unknown config {config!r}; choose {', '.join(CONFIGS)}")
        self.config = config
        self.ai_factory = ai_factory
        self.board_size: Optional[int] = None
        self.player_id: Optional[int] = None
        self.board = []
        self.last_opponent_move = None
        self.timeout_turn_ms: Optional[int] = None
        self.time_left_ms: Optional[int] = None
        self.ai = None

    def _reset_game(self):
        if self.board_size is None:
            raise ProtocolError("START must be called first")
        self.player_id = None
        self.board = [[0] * self.board_size for _ in range(self.board_size)]
        self.last_opponent_move = None
        self.ai = None

    def _init_board(self, size: int):
        if not WIN_LENGTH <= size <= MAX_BOARD_SIZE:
            raise ProtocolError(f"board size must be between {WIN_LENGTH} and {MAX_BOARD_SIZE}")
        self.board_size = size
        self._reset_game()

    def _ensure_ai(self):
        if self.player_id not in (1, 2):
            raise ProtocolError("cannot determine this engine's color")
        if self.ai is None:
            self.ai = self.ai_factory(self.player_id, self.board_size, WIN_LENGTH).configure(self.config)

    def _time_limit_seconds(self) -> float:
        limits = [v for v in (self.timeout_turn_ms, self.time_left_ms) if v is not None and v > 0]
        if not limits:
            return 0.0 if self.timeout_turn_ms == 0 else 5.0
        available = min(limits) / 1000.0
        # Reserve at least 10 ms for protocol/manager overhead, while leaving
        # the AI its own internal deadline margin.
        return max(0.001, available - max(0.01, available * 0.10))

    def _make_move(self):
        self._ensure_ai()
        limit = self._time_limit_seconds()
        move = self.ai.get_move(self.board, self.last_opponent_move, limit)
        if (not isinstance(move, (tuple, list)) or len(move) != 2 or
                any(not isinstance(v, int) for v in move)):
            raise ProtocolError(f"AI returned invalid move {move!r}")
        row, col = move
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ProtocolError(f"AI returned out-of-range move {move!r}")
        if self.board[row][col] != 0:
            raise ProtocolError(f"AI returned occupied move {move!r}")
        self.board[row][col] = self.player_id
        return f"{col},{row}"

    def _parse_xy(self, x_text: str, y_text: str):
        try:
            x, y = int(x_text), int(y_text)
        except ValueError as exc:
            raise ProtocolError("coordinates must be integers") from exc
        if self.board_size is None or not (0 <= x < self.board_size and 0 <= y < self.board_size):
            raise ProtocolError("coordinate out of range")
        return y, x

    def _handle_board(self, lines):
        if self.board_size is None:
            raise ProtocolError("START must be called first")
        relative = [[0] * self.board_size for _ in range(self.board_size)]
        for line in lines:
            fields = line.replace(",", " ").split()
            if len(fields) != 3:
                raise ProtocolError("BOARD rows must be: x,y,field")
            row, col = self._parse_xy(fields[0], fields[1])
            try:
                value = int(fields[2])
            except ValueError as exc:
                raise ProtocolError("BOARD field must be an integer") from exc
            if value not in (1, 2):
                raise ProtocolError("only freestyle fields 1 and 2 are supported")
            if relative[row][col]:
                raise ProtocolError("duplicate BOARD coordinate")
            relative[row][col] = value
        own = sum(cell == 1 for row in relative for cell in row)
        opp = sum(cell == 2 for row in relative for cell in row)
        if own == opp:
            self.player_id = 1
        elif own + 1 == opp:
            self.player_id = 2
        else:
            raise ProtocolError("BOARD stone counts do not identify a legal side to move")
        opponent_id = 3 - self.player_id
        self.board = [[self.player_id if cell == 1 else opponent_id if cell == 2 else 0
                       for cell in row] for row in relative]
        self.last_opponent_move = None
        self.ai = None
        return self._make_move()

    def handle(self, command: str, following_lines=()):
        parts = command.split()
        if not parts:
            raise ProtocolError("empty command")
        op = parts[0].upper()
        if op == "START":
            if len(parts) != 2:
                raise ProtocolError("START requires a board size")
            try:
                self._init_board(int(parts[1]))
            except ValueError as exc:
                raise ProtocolError("invalid board size") from exc
            return "OK"
        if op == "RECTSTART":
            if len(parts) != 3 or parts[1] != parts[2]:
                return "ERROR rectangular boards are unsupported"
            self._init_board(int(parts[1]))
            return "OK"
        if op == "RESTART":
            self._reset_game()
            return "OK"
        if op == "ABOUT":
            return 'name="Course Gomoku B0-B3 adapter", version="1.0", author="Local"'
        if op == "INFO":
            if len(parts) != 3:
                raise ProtocolError("INFO requires a key and integer value")
            try:
                value = max(0, int(parts[2]))
            except ValueError as exc:
                raise ProtocolError("INFO value must be an integer") from exc
            key = parts[1].lower()
            if key == "timeout_turn":
                self.timeout_turn_ms = value
            elif key == "time_left":
                self.time_left_ms = value
            return None
        if op == "BEGIN":
            if parts[1:]:
                raise ProtocolError("BEGIN takes no arguments")
            self._reset_game()
            self.player_id = 1
            return self._make_move()
        if op == "TURN":
            if len(parts) != 2 or "," not in parts[1]:
                raise ProtocolError("TURN requires x,y")
            x, y = parts[1].split(",", 1)
            row, col = self._parse_xy(x, y)
            if self.player_id is None:
                self.player_id = 2
            if self.board[row][col] != 0:
                raise ProtocolError("opponent move is on an occupied point")
            self.board[row][col] = 3 - self.player_id
            self.last_opponent_move = (row, col)
            return self._make_move()
        if op == "BOARD":
            rows = []
            for line in following_lines:
                if line.strip().upper() == "DONE":
                    break
                rows.append(line.strip())
            else:
                raise ProtocolError("BOARD is missing DONE")
            return self._handle_board(rows)
        if op == "END":
            return "__END__"
        return "UNKNOWN"

    def serve(self, source: TextIO, sink: TextIO):
        lines = iter(source)
        for raw in lines:
            command = raw.strip()
            if not command:
                continue
            try:
                result = self.handle(command, lines)
            except Exception as exc:  # protocol process must survive malformed input
                result = f"ERROR {str(exc).replace(chr(10), ' ')}"
            if result == "__END__":
                return
            if result is not None:
                sink.write(str(result) + "\n")
                sink.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gomocup protocol adapter for the course Gomoku AI")
    parser.add_argument("--config", choices=CONFIGS, default="B2")
    args = parser.parse_args(argv)
    Brain(args.config).serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
