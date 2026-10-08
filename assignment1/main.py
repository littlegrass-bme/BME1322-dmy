"""CLI entry point: human/human, human/AI, and AI/AI."""

import argparse
import random
from pathlib import Path

from arena import call_get_move, format_board, load_ai, validate_move
from gomoku_game import GomokuGame


def human_move(game):
    while True:
        text = input(f"Player {game.current_player} row col (0-based; q to quit): ")
        if text.strip().lower() in ("q", "quit", "exit"):
            return None
        try:
            row, col = map(int, text.split())
            move = (row, col)
            error = validate_move(move, game.board)
            if error:
                print(error)
            else:
                return move
        except ValueError:
            print("Enter two integers separated by a space.")


def run_game(args, classes, game_no):
    game = GomokuGame(args.board, args.win)
    players = {}
    for player in (1, 2):
        is_human = args.mode == "pvp" or (args.mode == "pve" and args.human == player)
        if not is_human:
            cls, name = classes[player]
            players[player] = (cls(player, args.board, args.win), name)
    if not args.quiet:
        print(format_board(game.board))
    reason = ""
    while game.winner is None:
        player = game.current_player
        if player not in players:
            try:
                move = human_move(game)
            except (EOFError, KeyboardInterrupt):
                print("\nGame stopped.")
                return
            if move is None:
                print("Game stopped.")
                return
        else:
            ai, name = players[player]
            move, elapsed, error = call_get_move(
                ai, game.board, game.last_moves[3 - player], args.time)
            error = error or validate_move(move, game.board)
            if error:
                game.winner = 3 - player
                reason = f"forfeit: {name}: {error}"
                break
            if not args.quiet:
                print(f"Player {player} ({name}): {move}, {elapsed:.4f}s")
        game.play(move)
        if not args.quiet:
            print(format_board(game.board))
    result = "Draw" if game.winner == 0 else f"Player {game.winner} wins"
    print(f"Game {game_no}: {result}; {game.moves} moves; {reason or 'normal finish'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generalized connect-K game")
    parser.add_argument("--mode", choices=("pvp", "pve", "eve"), default="pve")
    parser.add_argument("--board", type=int, default=15)
    parser.add_argument("--win", type=int, default=5)
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--human", type=int, choices=(1, 2), default=1)
    default_ai = str(Path(__file__).with_name("gomoku_ai.py"))
    parser.add_argument("--ai-black", default=default_ai)
    parser.add_argument("--ai-white", default=default_ai)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--gui", action="store_true", help="Open the optional tkinter interface")
    args = parser.parse_args(argv)
    if not (3 <= args.win <= args.board) or args.time <= 0 or args.games < 1:
        parser.error("Require 3 <= K <= N, time > 0, games >= 1")
    if args.gui:
        try:
            from gui import launch
        except ImportError as exc:
            parser.exit(1, f"GUI unavailable: {exc}. The CLI remains available.\n")
        code = launch(args.board, args.win)
        if code:
            parser.exit(code)
        return
    random.seed(args.seed)
    classes = {}
    try:
        if args.mode == "eve" or (args.mode == "pve" and args.human == 2):
            classes[1] = load_ai(Path(args.ai_black))
        if args.mode == "eve" or (args.mode == "pve" and args.human == 1):
            classes[2] = load_ai(Path(args.ai_white))
        for game_no in range(1, args.games + 1):
            current = classes if args.mode != "eve" or game_no % 2 else {1: classes[2], 2: classes[1]}
            run_game(args, current, game_no)
    except (OSError, ImportError, AttributeError, ValueError) as exc:
        parser.exit(1, f"Unable to run game: {exc}\n")


if __name__ == "__main__":
    main()
