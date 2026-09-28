"""Configurable connect-K game state for all three play modes."""

from arena import check_win, validate_move


class GomokuGame:
    def __init__(self, board_size=15, win_length=5):
        if not (3 <= win_length <= board_size):
            raise ValueError("Require 3 <= K <= N")
        self.board_size = board_size
        self.win_length = win_length
        self.board = [[0] * board_size for _ in range(board_size)]
        self.current_player = 1
        self.last_moves = {1: None, 2: None}
        self.moves = 0
        self.winner = None  # None=ongoing, 0=draw, 1/2=winner

    def play(self, move):
        if self.winner is not None:
            raise ValueError("Game already finished")
        error = validate_move(move, self.board)
        if error:
            raise ValueError(error)
        r, c = move
        player = self.current_player
        self.board[r][c] = player
        self.last_moves[player] = (r, c)
        self.moves += 1
        if check_win(self.board, r, c, player, self.win_length):
            self.winner = player
        elif self.moves == self.board_size ** 2:
            self.winner = 0
        else:
            self.current_player = 3 - player
        return self.winner
