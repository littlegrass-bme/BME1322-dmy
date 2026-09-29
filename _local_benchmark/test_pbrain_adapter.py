import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbrain_adapter import Brain, ProtocolError


class FakeAI:
    instances = []

    def __init__(self, player_id, board_size, win_length):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.calls = []
        self.move = (1, 2)
        self.__class__.instances.append(self)

    def configure(self, config):
        self.config = config
        return self

    def get_move(self, board, last_opponent_move, time_limit):
        self.calls.append((board, last_opponent_move, time_limit))
        return self.move


class AdapterTests(unittest.TestCase):
    def setUp(self):
        FakeAI.instances.clear()

    def test_start_begin_and_xy_to_row_col(self):
        brain = Brain("B3", FakeAI)
        self.assertEqual(brain.handle("START 15"), "OK")
        self.assertEqual(brain.handle("BEGIN"), "2,1")
        ai = FakeAI.instances[-1]
        self.assertEqual((ai.player_id, ai.config), (1, "B3"))
        self.assertEqual(brain.board[1][2], 1)

    def test_first_turn_identifies_white_and_passes_opponent_move(self):
        brain = Brain("B0", FakeAI)
        brain.handle("START 15")
        self.assertEqual(brain.handle("TURN 4,6"), "2,1")
        ai = FakeAI.instances[-1]
        self.assertEqual(ai.player_id, 2)
        self.assertEqual(brain.board[6][4], 1)
        self.assertEqual(ai.calls[-1][1], (6, 4))

    def test_board_normalizes_own_and_opponent_and_side_to_move(self):
        brain = Brain("B1", FakeAI)
        brain.handle("START 7")
        result = brain.handle("BOARD", ["3,3,1", "4,3,2", "5,3,2", "DONE"])
        self.assertEqual(result, "2,1")
        self.assertEqual(brain.player_id, 2)
        self.assertEqual(brain.board[3][3], 2)
        self.assertEqual(brain.board[3][4], 1)

    def test_board_equal_counts_identify_black_to_move(self):
        brain = Brain("B1", FakeAI)
        brain.handle("START 7")
        result = brain.handle("BOARD", ["3,3,1", "4,3,2", "DONE"])
        self.assertEqual(result, "2,1")
        self.assertEqual(brain.player_id, 1)
        self.assertEqual(brain.board[3][3], 1)
        self.assertEqual(brain.board[3][4], 2)

    def test_time_info_uses_milliseconds_and_safety_margin(self):
        brain = Brain("B2", FakeAI)
        brain.handle("START 15")
        brain.handle("INFO timeout_turn 200")
        brain.handle("INFO time_left 5000")
        self.assertEqual(brain.handle("BEGIN"), "2,1")
        self.assertAlmostEqual(FakeAI.instances[-1].calls[-1][2], 0.18)

    def test_restart_resets_board_but_keeps_size(self):
        brain = Brain("B2", FakeAI)
        brain.handle("START 15")
        brain.handle("BEGIN")
        self.assertEqual(brain.handle("RESTART"), "OK")
        self.assertEqual(brain.board_size, 15)
        self.assertEqual(sum(map(sum, brain.board)), 0)
        self.assertIsNone(brain.player_id)

    def test_rectstart_accepts_square_only(self):
        brain = Brain("B2", FakeAI)
        self.assertEqual(brain.handle("RECTSTART 15 15"), "OK")
        self.assertEqual(brain.handle("RECTSTART 15 10"), "ERROR rectangular boards are unsupported")

    def test_invalid_turn_and_ai_move_are_reported(self):
        brain = Brain("B2", FakeAI)
        brain.handle("START 15")
        with self.assertRaises(ProtocolError):
            brain.handle("TURN 99,99")
        fake = FakeAI(1, 15, 5)
        fake.move = (15, 0)
        brain.player_id = 1
        brain.ai = fake
        with self.assertRaises(ProtocolError):
            brain._make_move()

    def test_serve_survives_bad_state_and_honors_end(self):
        source = io.StringIO("BEGIN\nSTART 15\nABOUT\nEND\n")
        sink = io.StringIO()
        Brain("B2", FakeAI).serve(source, sink)
        lines = sink.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("ERROR"))
        self.assertEqual(lines[1], "OK")
        self.assertIn('name="Course Gomoku', lines[2])
        self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
