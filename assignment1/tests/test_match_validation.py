"""Tests for match_validation experiment suite runner."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import match_validation as mv  # noqa: E402


class MatchValidationTests(unittest.TestCase):
    def test_openings_generation(self):
        openings = mv.opening_set(5, 4, seed=20260929)
        self.assertEqual(len(openings), 4)
        for black, white in openings:
            self.assertEqual(black, (2, 2))
            self.assertNotEqual(black, white)
            self.assertTrue(0 <= white[0] < 5 and 0 <= white[1] < 5)

    def test_play_game_one_move_each(self):
        # 5x3 fast smoke game
        opening = ((2, 2), (1, 1))
        res = mv.play_game(5, 3, 0.05, opening, "submitted_default", "random")
        self.assertIn(res["winner"], (0, 1, 2))
        self.assertGreater(res["plies"], 2)
        self.assertIsInstance(res["stats_black"]["elapsed_total"], float)
        self.assertIsInstance(res["stats_white"]["elapsed_total"], float)

    def test_run_paired_match_with_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ck = Path(tmpdir) / "test_ck.json"
            res = mv.run_paired_match(5, 3, pairs=1, limit=0.05, seed=20260929,
                                      profile_a="New", profile_b="Old", checkpoint_path=ck)
            self.assertEqual(res["pairs"], 1)
            self.assertEqual(res["total_games"], 2)
            self.assertTrue(ck.is_file())
            # Re-read checkpoint
            res2 = mv.run_paired_match(5, 3, pairs=1, limit=0.05, seed=20260929,
                                       profile_a="New", profile_b="Old", checkpoint_path=ck)
            self.assertEqual(res["score_rate_a"], res2["score_rate_a"])


if __name__ == "__main__":
    unittest.main()
