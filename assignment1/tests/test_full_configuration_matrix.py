import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import full_configuration_matrix as fm


class FullMatrixTests(unittest.TestCase):
    def test_all_legal_configs(self):
        values = fm.configs()
        self.assertEqual(len(values), 88)
        self.assertTrue(all(5 <= n <= 15 and 3 <= k <= n for n, k in values))

    def test_pair_score(self):
        self.assertEqual(fm.score_pair(2, 0, 0), 1)
        self.assertEqual(fm.score_pair(0, 2, 0), 0.5)
        self.assertEqual(fm.score_pair(0, 0, 2), 0)
        self.assertIsNone(fm.score_pair(0, 0, 0))

    def test_cli_accepts_time_limit_and_rejects_nonpositive_or_nonfinite(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(fm, "run_config", return_value={"N": 5, "K": 3}), \
                 patch.object(fm, "render_matrix", return_value=True) as render:
                fm.main(["--n-values", "5", "--k-values", "3", "--pairs", "1",
                         "--time-limit", "0.2", "--output", temp_dir])
                render.assert_called()
        for value in ("nan", "inf", "0"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                fm.main(["--n-values", "5", "--k-values", "3", "--time-limit", value])

    def test_two_color_scale_keeps_white_center(self):
        self.assertEqual(fm.delta_color(0), "#ffffff")
        positive = fm.delta_color(0.1)
        negative = fm.delta_color(-0.1)
        self.assertGreater(int(positive[5:7], 16), int(positive[1:3], 16))
        self.assertGreater(int(negative[1:3], 16), int(negative[5:7], 16))
        self.assertLess(int(positive[1:3], 16), 256)

    def test_checkpoint_rejects_source_mismatch(self):
        expected = {
            "schema": fm.SCHEMA, "N": 5, "K": 3, "pairs": 1,
            "limit": 0.2, "seed": 1, "profiles": fm.PROFILES,
            "source_lf_sha256": {"matrix": "new"},
        }
        data = {**expected, "completed_pairs": 0, "games": []}
        self.assertEqual(fm.validate_checkpoint(data, expected), [])
        with self.assertRaisesRegex(ValueError, "source_lf_sha256"):
            fm.validate_checkpoint(data, {**expected, "source_lf_sha256": {"matrix": "old"}})

    def test_atomic_json_replaces_without_temp_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "checkpoint.json"
            fm.atomic_json(path, {"value": 1})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"value": 1})
            self.assertEqual(list(Path(temp_dir).glob("*.tmp")), [])

    def test_summary_win_draw_loss_and_weighted_call_averages(self):
        games = []
        for winner, black, white, new_stats in (
            (1, "New", "Old", {"moves": 2, "nodes_total": 8, "elapsed_total": 0.2}),
            (0, "Old", "New", {"moves": 1, "nodes_total": 9, "elapsed_total": 0.3}),
            (1, "Old", "New", {"moves": 3, "nodes_total": 12, "elapsed_total": 0.6}),
        ):
            common = {"depths": [2], "max_elapsed": 0.2}
            new_stats = {**common, **new_stats}
            old_stats = {"depths": [1], "nodes_total": 1, "moves": 1, "elapsed_total": 0.1, "max_elapsed": 0.1}
            games.append({
                "winner": winner, "black_profile": black, "white_profile": white,
                "reason": "win", "plies": 4,
                "stats_black": new_stats if black == "New" else old_stats,
                "stats_white": new_stats if white == "New" else old_stats,
            })
        row = fm.summarize(5, 3, 1, 0.2, 1, games)
        self.assertEqual((row["W"], row["D"], row["L"]), (1, 1, 1))
        self.assertAlmostEqual(row["score_rate"], 0.5)
        self.assertAlmostEqual(row["mean_nodes"], 29 / 6)
        self.assertAlmostEqual(row["mean_time"], 1.1 / 6)

    def test_render_marks_invalid_and_unfinished_cells(self):
        try:
            import matplotlib.pyplot  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib unavailable")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "matrix.png"
            self.assertTrue(fm.render_matrix([], path, [5], [3, 6]))
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
