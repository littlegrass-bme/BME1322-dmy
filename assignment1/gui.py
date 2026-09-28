"""Optional Tk GUI. No GUI library is imported by the evaluation AI module."""

import argparse
import sys
from time import perf_counter

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except (ImportError, OSError) as exc:
    tk = ttk = messagebox = None
    TK_IMPORT_ERROR = str(exc)
else:
    TK_IMPORT_ERROR = ""

from gui_controller import PLAYBACK_MODES, PLAYER_CHOICES, TurnController


class GomokuGUI:
    def __init__(self, root, board_size=15, win_length=5):
        self.root = root
        self.controller = TurnController()
        self._closed = False
        self._tick_id = None
        self._board_revision = None
        self._grid_revision = None
        self._drawn_game_id = None
        self._drawn_stones = {}
        self._drawn_last = {1: None, 2: None}
        self._text_cache = {}
        self._button_state = None
        root.title("广义五子棋 | Connect-K")
        root.geometry("1060x820")
        root.minsize(850, 620)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Return>", self._next_step)

        self.n_var = tk.StringVar(value=str(board_size))
        self.k_var = tk.StringVar(value=str(win_length))
        self.black_var = tk.StringVar(value="Human")
        self.white_var = tk.StringVar(value="Baseline+TT+Threat Extension")
        self.mode_var = tk.StringVar(value="Real-time")
        self.turn_var = tk.StringVar(value="尚未开局")
        self.count_var = tk.StringVar(value="剩余时间：--")
        self.match_var = tk.StringVar()
        self.elapsed_var = tk.StringVar(value="最近落子耗时：--")
        self.result_var = tk.StringVar(value="选择 N、K 和双方类型，然后点击“新对局”。")

        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="广义五子棋", font=("Microsoft YaHei UI", 20, "bold")).pack(anchor="w")
        setup = ttk.LabelFrame(outer, text="开局设置", padding=10)
        setup.pack(fill="x", pady=(8, 10))
        ttk.Label(setup, text="棋盘 N").grid(row=0, column=0, padx=(0, 6))
        ttk.Spinbox(setup, from_=3, to=99, width=5, textvariable=self.n_var).grid(row=0, column=1)
        ttk.Label(setup, text="连珠 K").grid(row=0, column=2, padx=(18, 6))
        ttk.Spinbox(setup, from_=3, to=99, width=5, textvariable=self.k_var).grid(row=0, column=3)
        ttk.Label(setup, text="3 <= K <= N；人类每步 15s，AI 每步 5s").grid(row=0, column=4, padx=18, sticky="w")
        ttk.Button(setup, text="新对局", command=self.start_game).grid(row=0, column=5, padx=5, sticky="e")
        ttk.Label(setup, text="黑方").grid(row=1, column=0, pady=10, sticky="w")
        ttk.Combobox(setup, values=PLAYER_CHOICES, state="readonly", width=34,
                     textvariable=self.black_var).grid(row=1, column=1, columnspan=3, sticky="w")
        ttk.Label(setup, text="白方").grid(row=1, column=4, sticky="w")
        ttk.Combobox(setup, values=PLAYER_CHOICES, state="readonly", width=34,
                     textvariable=self.white_var).grid(row=1, column=4, columnspan=2, padx=(34, 0), sticky="e")
        setup.columnconfigure(4, weight=1)

        playback = ttk.Frame(outer)
        playback.pack(fill="x")
        ttk.Label(playback, text="AI 对战播放").pack(side="left")
        self.mode_box = ttk.Combobox(playback, values=PLAYBACK_MODES, state="readonly", width=12,
                                     textvariable=self.mode_var)
        self.mode_box.pack(side="left", padx=8)
        self.mode_box.bind("<<ComboboxSelected>>", self._mode_changed)
        self.step_button = ttk.Button(playback, text="下一步 (Enter)", command=self._next_step)
        self.step_button.pack(side="left")
        ttk.Label(playback, text="Real-time：即时  |  Step：逐步  |  Watch：快步至少间隔 2s").pack(side="left", padx=12)

        status = ttk.Frame(outer, padding=(0, 10, 0, 5))
        status.pack(fill="x")
        ttk.Label(status, textvariable=self.turn_var, font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")
        ttk.Label(status, textvariable=self.count_var).pack(side="right")
        ttk.Label(outer, textvariable=self.match_var, wraplength=1000).pack(anchor="w")
        ttk.Label(outer, textvariable=self.elapsed_var).pack(anchor="w", pady=3)
        ttk.Label(outer, textvariable=self.result_var, wraplength=1000).pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(outer, background="#e6c183", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self._draw_board())
        self.canvas.bind("<Button-1>", self._board_click)
        legend = ttk.Frame(outer)
        legend.pack(fill="x", pady=(7, 0))
        ttk.Label(legend, text="橙色圆环：黑方最近一步", foreground="#c9670c").pack(side="left")
        ttk.Label(legend, text="蓝色菱形：白方最近一步", foreground="#1e65ce").pack(side="left", padx=20)
        ttk.Label(legend, text="坐标从 0 开始；开局设置改变后点击“新对局”生效。").pack(side="right")
        self._refresh()
        self._tick_id = root.after(20, self._tick)

    def start_game(self):
        try:
            self.controller.start(int(self.n_var.get()), int(self.k_var.get()),
                                  self.black_var.get(), self.white_var.get(), self.mode_var.get())
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("无法开局", str(exc), parent=self.root)
            return
        self._refresh()

    def _mode_changed(self, event=None):
        self.controller.set_mode(self.mode_var.get())
        self.controller.tick()
        self._refresh()

    def _next_step(self, event=None):
        self.controller.next_step()
        self._refresh()

    def _geometry(self, n):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        size = max(1.0, min(width, height) - 72.0)
        step = size / (n - 1)
        return (width - size) / 2, (height - size) / 2, step

    def _draw_board(self):
        if self._closed:
            return
        game = self.controller.game
        n = game.board_size if game else 15
        left, top, step = self._geometry(n)
        canvas = self.canvas
        grid_revision = (n, left, top, step)
        rebuild = grid_revision != self._grid_revision
        if rebuild:
            canvas.delete("all")
            self._grid_revision = grid_revision
            right, bottom = left + (n - 1) * step, top + (n - 1) * step
            for i in range(n):
                x, y = left + i * step, top + i * step
                canvas.create_line(left, y, right, y, fill="#795932", tags=("grid",))
                canvas.create_line(x, top, x, bottom, fill="#795932", tags=("grid",))
                if i % max(1, n // 20) == 0:
                    canvas.create_text(x, top - 16, text=str(i), fill="#604727",
                                       font=("Segoe UI", 9), tags=("grid",))
                    canvas.create_text(left - 18, y, text=str(i), fill="#604727",
                                       font=("Segoe UI", 9), tags=("grid",))
        if rebuild or self._drawn_game_id != id(game):
            canvas.delete("stone", "shadow", "last_black", "last_white")
            self._drawn_game_id = id(game)
            self._drawn_stones = {}
            self._drawn_last = {1: None, 2: None}
        if not game:
            return
        radius = min(22, step * 0.40)
        for r in range(n):
            for c in range(n):
                player = game.board[r][c]
                if not player or self._drawn_stones.get((r, c)) == player:
                    continue
                x, y = left + c * step, top + r * step
                canvas.create_oval(x - radius + 1, y - radius + 2, x + radius + 1, y + radius + 2,
                                   fill="#ae8a58", outline="", tags=("shadow",))
                canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                   fill="#24262c" if player == 1 else "#fafafa",
                                   outline="#111111" if player == 1 else "#777777", width=1,
                                   tags=("stone",))
                self._drawn_stones[(r, c)] = player
        # Each colour owns one marker, derived from the game engine's last_moves.
        for player in (1, 2):
            move = game.last_moves[player]
            if move is None or move == self._drawn_last[player]:
                continue
            canvas.delete("last_black" if player == 1 else "last_white")
            r, c = move
            x, y = left + c * step, top + r * step
            mark = radius + min(4, step * 0.08)
            if player == 1:
                canvas.create_oval(x - mark, y - mark, x + mark, y + mark,
                                   outline="#df7815", width=3, tags=("last_black",))
            else:
                canvas.create_polygon(x, y - mark, x + mark, y, x, y + mark, x - mark, y,
                                      fill="", outline="#1e65ce", width=3, tags=("last_white",))
            self._drawn_last[player] = move

    def _board_click(self, event):
        game = self.controller.game
        if game is None or self.controller.phase != "human":
            return
        left, top, step = self._geometry(game.board_size)
        c, r = round((event.x - left) / step), round((event.y - top) / step)
        if (not 0 <= r < game.board_size or not 0 <= c < game.board_size
                or abs(event.x - (left + c * step)) > step * 0.48
                or abs(event.y - (top + r * step)) > step * 0.48):
            return
        success, error = self.controller.human_move((r, c))
        self._refresh()
        if not success:
            self._set_text(self.result_var, error)

    def _set_text(self, variable, text):
        key = str(variable)
        if self._text_cache.get(key) != text:
            variable.set(text)
            self._text_cache[key] = text

    def _set_step_state(self, state):
        if self._button_state != state:
            self.step_button.configure(state=state)
            self._button_state = state

    def _refresh(self):
        ctl, game = self.controller, self.controller.game
        if game is None:
            self._set_step_state("disabled")
            return
        colour = {1: "黑方", 2: "白方"}
        match_mode = "机机" if ctl.ai_vs_ai else "人人" if all(v == "Human" for v in ctl.kinds.values()) else "人机"
        self._set_text(self.match_var, f"{game.board_size} x {game.board_size} / K={game.win_length}  |  {match_mode}  |  "
                           f"黑方：{ctl.kinds[1]}  |  白方：{ctl.kinds[2]}  |  播放：{ctl.mode}")
        self._set_step_state("normal" if ctl.ai_vs_ai and ctl.mode == "Step"
                             and ctl.phase in ("thinking", "ready") else "disabled")
        if game.winner is None:
            self._set_text(self.turn_var, f"当前：{colour[game.current_player]}  |  第 {game.moves + 1} 步")
        else:
            self._set_text(self.turn_var, "对局结束：和棋" if game.winner == 0 else f"对局结束：{colour[game.winner]}获胜")
        remaining = ctl.remaining()
        self._set_text(self.count_var, "剩余时间：--" if remaining is None else f"剩余时间：{remaining:.1f}s")
        def duration(player):
            value = ctl.last_elapsed[player]
            return "--" if value is None else f"{value:.3f}s"
        self._set_text(self.elapsed_var, f"最近落子耗时：黑方 {duration(1)}  |  白方 {duration(2)}")
        if ctl.phase == "ready":
            pending_time = ctl.pending[1]
            state = "等待 Enter / 下一步" if ctl.mode == "Step" else "等待 Watch 显示间隔"
            self._set_text(self.result_var, f"本步计算完成（{pending_time:.3f}s），{state}；播放等待不计入思考时限。")
        else:
            phase_text = "AI 思考中，界面仍可操作" if ctl.phase == "thinking" else "请点击空交叉点落子" if ctl.phase == "human" else ""
            self._set_text(self.result_var, f"{ctl.reason}  {phase_text}")
        revision = (id(game), game.moves, game.winner)
        if revision != self._board_revision:
            self._board_revision = revision
            self._draw_board()

    def _tick(self):
        if self._closed:
            return
        self.controller.tick()
        self._refresh()
        self._tick_id = self.root.after(20, self._tick)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.controller.close()
        if self._tick_id is not None:
            try:
                self.root.after_cancel(self._tick_id)
            except tk.TclError:
                pass
        self.root.destroy()


def run_smoke(root):
    """Real Tk/after/worker smoke; hidden window, no automated mouse clicks."""
    root.withdraw()
    app = GomokuGUI(root, 5, 3)
    app.black_var.set("Random")
    app.white_var.set("Random")
    app.mode_var.set("Step")
    app.start_game()
    state = {"stage": 0, "error": None, "started": perf_counter(), "white": None, "shown_at": None}

    def probe():
        try:
            ctl, game = app.controller, app.controller.game
            assert len(app.canvas.find_withtag("last_black")) <= 1
            assert len(app.canvas.find_withtag("last_white")) <= 1
            if state["stage"] == 0 and ctl.phase == "ready" and game.moves == 1:
                app._next_step()
                assert game.moves == 2
                state["white"] = game.last_moves[2]
                state["shown_at"] = ctl.last_displayed_at
                app.mode_var.set("Watch")
                app._mode_changed()
                state["stage"] = 1
            elif state["stage"] == 1 and game.moves >= 3:
                assert ctl.last_displayed_at - state["shown_at"] >= 2.0
                assert game.last_moves[2] == state["white"]
                assert len(app.canvas.find_withtag("last_black")) == 1
                assert len(app.canvas.find_withtag("last_white")) == 1
                app.mode_var.set("Real-time")
                app._mode_changed()
                state["stage"] = 2
            elif state["stage"] == 2 and game.winner is not None:
                print(f"GUI smoke passed: {game.moves} moves, winner={game.winner}, Step/Watch/Real-time, two markers")
                app.close()
                return
            if perf_counter() - state["started"] > 12:
                raise AssertionError("GUI smoke timeout")
        except Exception as exc:
            state["error"] = repr(exc)
            app.close()
            return
        root.after(20, probe)

    root.after(20, probe)
    root.mainloop()
    if state["error"]:
        print("GUI smoke failed:", state["error"], file=sys.stderr)
        return 1
    return 0


def launch(board_size=15, win_length=5, smoke=False):
    if tk is None:
        print(f"GUI 不可用：tkinter 导入失败（{TK_IMPORT_ERROR}）。可继续使用 python main.py 的 CLI；"
              "请用 python -m tkinter 检查 Python 的 Tcl/Tk 安装。", file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
    except (tk.TclError, OSError, RuntimeError) as exc:
        print(f"GUI 不可用：无法创建 Tk 窗口（{exc}）。AI 和 CLI 不受影响。", file=sys.stderr)
        return 1
    if smoke:
        return run_smoke(root)
    GomokuGUI(root, board_size, win_length)
    root.mainloop()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Optional generalized Gomoku Tk GUI")
    parser.add_argument("--board", type=int, default=15)
    parser.add_argument("--win", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if not 3 <= args.win <= args.board:
        parser.error("Require 3 <= K <= N")
    return launch(args.board, args.win, args.smoke_test)


if __name__ == "__main__":
    raise SystemExit(main())
