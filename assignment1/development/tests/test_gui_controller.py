"""No mouse automation: deterministic scheduling and real worker regressions."""

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gui_controller import AIJob, MoveResult, PLAYER_CHOICES, TurnController


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class FakeJob:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.result = None
        self.cancelled = False

    def poll(self):
        result, self.result = self.result, None
        return result

    def cancel(self):
        self.cancelled = True


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.clock.now = 0.0
        self.controller = TurnController(self.clock, FakeJob)

    def start(self, mode="Real-time", black="Random", white="Random"):
        self.controller.start(5, 3, black, white, mode)

    def complete(self, move, now, finished=None, error="", actor=None):
        self.clock.now = now
        self.controller.job.result = MoveResult(move, now if finished is None else finished, error, actor)
        self.controller.tick()

    def test_human_fifteen_seconds_and_invalid_move_does_not_reset(self):
        self.start(black="Human", white="Human")
        self.assertEqual(self.controller.remaining(), 15)
        self.clock.now = 3.0
        self.assertFalse(self.controller.human_move((9, 9))[0])
        self.assertEqual(self.controller.remaining(), 12)
        self.assertTrue(self.controller.human_move((0, 0))[0])
        self.assertEqual(self.controller.last_elapsed[1], 3)
        self.clock.now = 18.0
        self.assertFalse(self.controller.human_move((0, 1))[0])
        self.assertEqual(self.controller.game.winner, 1)

    def test_five_second_ai_deadline_and_private_board(self):
        self.start()
        job = self.controller.job
        self.assertEqual(job.kwargs["deadline"], 5.0)
        job.kwargs["board"][0][0] = 2
        self.assertEqual(self.controller.game.board[0][0], 0)
        self.clock.now = 5.0
        self.controller.tick()
        self.assertEqual(self.controller.game.winner, 2)
        self.assertTrue(job.cancelled)

    def test_step_one_credit_and_two_last_moves(self):
        self.start("Step")
        self.complete((0, 0), 0.1)
        self.complete((1, 0), 0.2)
        self.assertEqual(self.controller.game.moves, 1)
        self.assertEqual(self.controller.phase, "ready")
        self.clock.now = 30
        self.controller.tick()
        self.assertEqual(self.controller.game.moves, 1)
        self.assertIsNone(self.controller.remaining())
        self.controller.next_step()
        self.assertEqual(self.controller.game.moves, 2)
        self.complete((0, 1), 30.1)
        self.assertEqual(self.controller.game.moves, 2)
        self.controller.next_step()
        self.assertEqual(self.controller.game.last_moves, {1: (0, 1), 2: (1, 0)})

    def test_watch_fast_move_two_second_interval(self):
        self.start("Watch")
        self.complete((0, 0), 0.1)
        self.complete((1, 0), 0.2)
        self.assertEqual(self.controller.phase, "ready")
        self.clock.now = 2.09
        self.controller.tick()
        self.assertEqual(self.controller.game.moves, 1)
        self.clock.now = 2.1
        self.controller.tick()
        self.assertEqual(self.controller.game.moves, 2)
        self.assertAlmostEqual(self.controller.last_elapsed[2], 0.1)

    def test_watch_slow_move_has_no_extra_delay(self):
        self.start("Watch")
        self.complete((0, 0), 0.1)
        self.complete((1, 0), 2.3)
        self.assertEqual(self.controller.game.moves, 2)
        self.assertAlmostEqual(self.controller.last_elapsed[2], 2.2)

    def test_mode_switch_preserves_game_and_pending_move(self):
        self.start("Step")
        self.complete((0, 0), 0.1)
        self.complete((1, 0), 0.2)
        game = self.controller.game
        pending = self.controller.pending
        self.controller.set_mode("Watch")
        self.controller.tick()
        self.assertIs(self.controller.game, game)
        self.assertEqual(self.controller.pending, pending)
        self.controller.set_mode("Real-time")
        self.controller.tick()
        self.assertEqual(game.moves, 2)
        self.controller.set_mode("Step")
        self.complete((0, 1), 0.3)
        self.assertEqual(game.moves, 2)
        self.controller.next_step()
        self.assertEqual(game.moves, 3)

    def test_playback_only_applies_to_ai_vs_ai(self):
        self.start("Step", white="Human")
        self.complete((0, 0), 0.1)
        self.assertTrue(self.controller.human_move((1, 0))[0])
        self.complete((0, 1), 0.2)
        self.assertEqual(self.controller.game.moves, 3)

    def test_late_poll_does_not_penalize_timely_result(self):
        self.start()
        self.complete((0, 0), 6.0, finished=4.9)
        self.assertEqual(self.controller.game.moves, 1)
        self.assertIsNone(self.controller.game.winner)
        self.assertEqual(self.controller.deadline, 11.0)

    def test_late_result_error_and_illegal_forfeit(self):
        for move, finished, error in (((0, 0), 5.01, ""), ((9, 9), 1, ""), (None, 1, "test error")):
            with self.subTest(move=move, error=error):
                self.controller.start(5, 3, "Random", "Random")
                self.complete(move, finished, error=error)
                self.assertEqual(self.controller.game.winner, 2)
                self.assertEqual(self.controller.game.moves, 0)
                self.clock.now = 0.0

    def test_restart_and_close_discard_old_jobs(self):
        self.start()
        old = self.controller.job
        self.start(black="Human", white="Human")
        self.assertTrue(old.cancelled)
        old.result = MoveResult((0, 0), 0.1)
        self.clock.now = 0.2
        self.controller.tick()
        self.assertEqual(self.controller.game.moves, 0)
        self.start()
        old = self.controller.job
        self.controller.close()
        self.assertTrue(old.cancelled)
        self.controller.tick()
        self.assertEqual(self.controller.phase, "closed")

    def test_validation_does_not_destroy_existing_game(self):
        self.start()
        game, job = self.controller.game, self.controller.job
        for n, k in ((5, 6), (2, 2), (True, 3), (5.0, 3)):
            with self.assertRaises(ValueError):
                self.controller.start(n, k, "Human", "Random")
        self.assertIs(self.controller.game, game)
        self.assertFalse(job.cancelled)

    def test_each_player_reuses_own_actor(self):
        self.start()
        black, white = object(), object()
        self.complete((0, 0), 0.1, actor=black)
        self.complete((1, 0), 0.2, actor=white)
        self.assertIs(self.controller.job.kwargs["actor"], black)
        self.assertEqual(self.controller.job.kwargs["last_move"], (1, 0))

    def test_worker_start_failure_does_not_break_ui_tick(self):
        def unavailable(**kwargs):
            raise RuntimeError("cannot start new thread")
        for black, white, winner in (("Random", "Human", 2), ("Human", "Random", 1)):
            ctl = TurnController(self.clock, unavailable)
            ctl.start(5, 3, black, white)
            if ctl.phase == "human":
                ctl.human_move((0, 0))
            self.assertEqual(ctl.phase, "finished")
            self.assertEqual(ctl.game.winner, winner)
            self.assertIn("cannot start new thread", ctl.reason)
            ctl.tick()


class WorkerTests(unittest.TestCase):
    def test_remaining_budget_excludes_constructor_time(self):
        import gui_controller
        class Recorder:
            limit = None

            def __init__(self, player, n, k):
                time.sleep(0.02)

            def get_move(self, board, last_move, limit):
                self.limit = limit
                return (0, 0)
        with patch.object(gui_controller, "RandomAI", Recorder):
            job = AIJob(kind="Random", player=1, n=5, k=3, board=[[0] * 5 for _ in range(5)],
                        last_move=None, deadline=time.perf_counter() + 0.5)
            job.thread.join(1)
        result = job.poll()
        self.assertFalse(result.error)
        self.assertGreater(result.actor.limit, 0)
        self.assertLess(result.actor.limit, 0.49)

    def test_real_jobs_reuse_all_machine_choices(self):
        for kind in PLAYER_CHOICES[1:]:
            with self.subTest(kind=kind):
                board = [[0] * 5 for _ in range(5)]
                job = AIJob(kind=kind, player=1, n=5, k=3, board=board,
                            last_move=None, deadline=time.perf_counter() + 0.5)
                job.thread.join(1)
                result = job.poll()
                self.assertFalse(job.thread.is_alive())
                self.assertIsNotNone(result)
                self.assertFalse(result.error)
                r, c = result.move
                self.assertTrue(0 <= r < 5 and 0 <= c < 5)
                self.assertEqual(board, [[0] * 5 for _ in range(5)])

    def test_search_cancellation_finishes_without_gui_join(self):
        board = [[0] * 15 for _ in range(15)]
        board[7][7] = 1
        job = AIJob(kind="Baseline+TT+Threat Extension", player=2, n=15, k=5,
                    board=board, last_move=(7, 7), deadline=time.perf_counter() + 5)
        time.sleep(0.02)
        job.cancel()
        job.thread.join(1)
        self.assertFalse(job.thread.is_alive())
        self.assertIsNone(job.poll())


if __name__ == "__main__":
    unittest.main(verbosity=2)
