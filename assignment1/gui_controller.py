"""Headless turn/playback controller; worker threads never touch Tk widgets."""

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter

from arena import validate_move
from gomoku_ai import GomokuAI, SearchTimeout
from gomoku_game import GomokuGame
from random_ai import GomokuAI as RandomAI

PLAYER_CHOICES = (
    "Human", "Random", "Baseline", "Baseline+TT", "Baseline+TT+Threat Extension")
PLAYBACK_MODES = ("Real-time", "Step", "Watch")
AI_CONFIGS = {"Baseline": "baseline", "Baseline+TT": "tt",
              "Baseline+TT+Threat Extension": "tt_extension"}


class _CancellableAI(GomokuAI):
    """Add cooperative cancellation at existing clock checkpoints only."""

    def _check_time(self):
        if self.cancel_event.is_set():
            raise SearchTimeout
        super()._check_time()


@dataclass
class MoveResult:
    move: object
    finished_at: float
    error: str = ""
    actor: object = None


class AIJob:
    """One daemon worker with a private board, deadline and result queue."""

    def __init__(self, *, kind, player, n, k, board, last_move, deadline, actor=None):
        self.cancel_event = Event()
        self.results = Queue(maxsize=1)

        def run():
            ai = actor
            try:
                if self.cancel_event.is_set():
                    return
                if ai is None:
                    if kind == "Random":
                        ai = RandomAI(player, n, k)
                    else:
                        ai = _CancellableAI(player, n, k).configure(AI_CONFIGS[kind])
                if isinstance(ai, _CancellableAI):
                    ai.cancel_event = self.cancel_event
                remaining = deadline - perf_counter()
                if remaining <= 0 or self.cancel_event.is_set():
                    result = MoveResult(None, perf_counter(), "timeout", ai)
                else:
                    move = ai.get_move(board, last_move, remaining)
                    result = MoveResult(move, perf_counter(), actor=ai)
            except BaseException as exc:
                result = MoveResult(None, perf_counter(), f"{type(exc).__name__}: {exc}", ai)
            if not self.cancel_event.is_set():
                self.results.put_nowait(result)

        self.thread = Thread(target=run, name=f"gomoku-player-{player}", daemon=True)
        self.thread.start()

    def poll(self):
        try:
            return self.results.get_nowait()
        except Empty:
            return None

    def cancel(self):
        self.cancel_event.set()


class TurnController:
    """All methods run on the UI thread; injectable clock/jobs allow regressions."""

    def __init__(self, clock=perf_counter, job_factory=AIJob):
        self.clock = clock
        self.job_factory = job_factory
        self.game = None
        self.kinds = {}
        self.mode = "Real-time"
        self.phase = "idle"
        self.reason = "请选择参数并开局"
        self.last_elapsed = {1: None, 2: None}
        self.job = None
        self.pending = None
        self.actors = {}
        self.closed = False
        self.step_credit = True
        self.last_displayed_at = None
        self.turn_started = 0.0
        self.deadline = 0.0

    @property
    def ai_vs_ai(self):
        return bool(self.kinds) and all(kind != "Human" for kind in self.kinds.values())

    def start(self, n, k, black, white, mode="Real-time"):
        if self.closed:
            raise ValueError("Controller is closed")
        if isinstance(n, bool) or isinstance(k, bool) or not isinstance(n, int) or not isinstance(k, int):
            raise ValueError("N、K 必须是整数")
        if not 3 <= k <= n:
            raise ValueError("必须满足 3 <= K <= N")
        if black not in PLAYER_CHOICES or white not in PLAYER_CHOICES or mode not in PLAYBACK_MODES:
            raise ValueError("无效玩家类型或播放模式")
        if self.job:
            self.job.cancel()
        self.game = GomokuGame(n, k)
        self.kinds = {1: black, 2: white}
        self.mode = mode
        self.actors = {}
        self.last_elapsed = {1: None, 2: None}
        self.last_displayed_at = None
        self.step_credit = True  # the first step is shown automatically
        self.pending = None
        self.reason = "对局进行中"
        self._begin_turn()

    def _begin_turn(self):
        self.turn_started = self.clock()
        player = self.game.current_player
        human = self.kinds[player] == "Human"
        self.deadline = self.turn_started + (15.0 if human else 5.0)
        self.phase = "human" if human else "thinking"
        self.job = None
        if not human:
            try:
                self.job = self.job_factory(
                    kind=self.kinds[player], player=player,
                    n=self.game.board_size, k=self.game.win_length,
                    board=[row[:] for row in self.game.board],
                    last_move=self.game.last_moves[3 - player],
                    deadline=self.deadline, actor=self.actors.get(player))
            except Exception as exc:
                self._finish(f"AI任务启动失败：{type(exc).__name__}: {exc}")

    def set_mode(self, mode):
        if mode not in PLAYBACK_MODES:
            raise ValueError("无效播放模式")
        if mode != self.mode and mode == "Step":
            self.step_credit = self.game is None or self.game.moves == 0
        self.mode = mode

    def next_step(self):
        if self.ai_vs_ai and self.mode == "Step" and self.phase in ("thinking", "ready"):
            self.step_credit = True  # one credit, never accumulate multiple presses
            self.tick()

    def remaining(self):
        if self.phase not in ("human", "thinking"):
            return None
        return max(0.0, self.deadline - self.clock())

    def _finish(self, reason):
        if self.job:
            self.job.cancel()
        self.job = None
        self.pending = None
        self.game.winner = 3 - self.game.current_player
        self.phase = "finished"
        self.reason = reason

    def human_move(self, move):
        if self.phase != "human" or self.closed:
            return False, "当前不是人类落子回合"
        now = self.clock()
        if now >= self.deadline:
            self._finish("人类超时（15 秒），对方获胜")
            return False, self.reason
        error = validate_move(move, self.game.board)
        if error:
            return False, error
        self._commit(move, now - self.turn_started, now)
        return True, ""

    def _commit(self, move, elapsed, now):
        player = self.game.current_player
        self.game.play(move)
        self.last_elapsed[player] = elapsed
        self.last_displayed_at = now
        self.step_credit = False
        self.pending = None
        self.job = None
        if self.game.winner is not None:
            self.phase = "finished"
            self.reason = "棋盘已满：和棋" if self.game.winner == 0 else f"达成 {self.game.win_length} 连"
        else:
            self._begin_turn()

    def tick(self):
        if self.closed or self.phase not in ("human", "thinking", "ready"):
            return
        now = self.clock()
        if self.phase == "human":
            if now >= self.deadline:
                self._finish("人类超时（15 秒），对方获胜")
            return
        if self.phase == "thinking":
            result = self.job.poll()
            if result is None:
                if now >= self.deadline:
                    self._finish("AI 超时（5 秒），对方获胜")
                return
            if result.finished_at > self.deadline:
                self._finish("AI 超时（5 秒），对方获胜")
                return
            error = result.error or validate_move(result.move, self.game.board)
            if error:
                self._finish(f"AI 异常或非法落子：{error}，对方获胜")
                return
            player = self.game.current_player
            self.actors[player] = result.actor
            self.pending = (tuple(result.move), max(0.0, result.finished_at - self.turn_started))
            self.phase = "ready"  # playback delay does not consume search time
        if self.phase == "ready":
            move, elapsed = self.pending
            if self.ai_vs_ai:
                if self.mode == "Step" and not self.step_credit:
                    return
                if (self.mode == "Watch" and elapsed < 2.0 and self.last_displayed_at is not None
                        and now < self.last_displayed_at + 2.0):
                    return
            self._commit(move, elapsed, now)

    def close(self):
        self.closed = True
        if self.job:
            self.job.cancel()
        self.job = None
        self.pending = None
        self.phase = "closed"
