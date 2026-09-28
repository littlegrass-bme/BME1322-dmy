"""Batch export, balanced colors and optional-dependency regressions."""

import builtins
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import batch_benchmark as batch


def fake_game(n, k, labels, limit, seed):
    player = next(p for p in (1, 2) if labels[p] != "random")
    return {"N": n, "K": k, "seed": seed, "time_limit": limit,
            "black": labels[1], "white": labels[2], "winner": player,
            "plies": 2, "failure": None,
            "moves": [{"player": p, "config": labels[p], "move": (0, p - 1),
                       "elapsed": 0.01 if p == player else 0.002, "stats": {}, "error": None}
                      for p in (1, 2)]}


class BatchTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        args = batch.build_parser().parse_args([])
        self.assertEqual(args.games, 40)
        self.assertEqual(args.time, 5)
        for field, value in (("games", 3), ("games", 0), ("boards", [4]),
                             ("wins", [2]), ("time", float("nan")),
                             ("time", -1), ("configs", ["unknown"])):
            args = batch.build_parser().parse_args([])
            setattr(args, field, value)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                batch.validate_args(args)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            batch.main(["--games", "3"])
        self.assertEqual(exc.exception.code, 2)

    def test_default_forty_is_twenty_each_color_and_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            args = batch.build_parser().parse_args([
                "--boards", "5", "--wins", "3", "6", "--configs", "baseline",
                "--output-dir", folder])
            with patch.object(batch, "play_game", side_effect=fake_game) as play, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(batch.run(args), 0)
            colors = Counter(call.args[2][1] for call in play.call_args_list)
            self.assertEqual(colors, {"baseline": 20, "random": 20})
            path = Path(folder)
            data = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            row = data["summary"][0]
            self.assertEqual((row["W"], row["D"], row["L"]), (40, 0, 0))
            self.assertEqual(row["win_rate"], 1)
            self.assertAlmostEqual(row["avg_move_time"], 0.01)
            self.assertAlmostEqual(row["max_move_time"], 0.01)
            matrix = (path / "win_rate_matrix.md").read_text(encoding="utf-8")
            self.assertIn("| 5 | 100.0% | — |", matrix)
            self.assertTrue((path / "summary.csv").is_file())

    def test_matrix_distinguishes_invalid_and_unrun(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matrix.md"
            batch.write_matrix_markdown(path, [5, 7], [3, 6], ["tt"], [])
            text = path.read_text(encoding="utf-8")
            self.assertIn("| 5 | 未运行 | — |", text)
            self.assertIn("| 7 | 未运行 | 未运行 |", text)

    def test_failure_is_saved_and_nonzero(self):
        def failed_game(*args):
            game = fake_game(*args)
            game["winner"] = 3 - game["winner"]
            game["failure"] = "test injected exception"
            return game
        with tempfile.TemporaryDirectory() as folder:
            args = batch.build_parser().parse_args([
                "--boards", "5", "--wins", "3", "--configs", "tt", "--games", "2",
                "--output-dir", folder])
            with patch.object(batch, "play_game", side_effect=failed_game), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(batch.run(args), 1)
            data = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["metadata"]["failed_games"], 2)
            self.assertEqual(data["summary"][0]["L"], 2)

    def test_missing_plotting_library_does_not_lose_outputs(self):
        original_import = builtins.__import__
        def no_matplotlib(name, *args, **kwargs):
            if name == "matplotlib" or name.startswith("matplotlib."):
                raise ImportError("test: matplotlib unavailable")
            return original_import(name, *args, **kwargs)
        with tempfile.TemporaryDirectory() as folder:
            args = batch.build_parser().parse_args([
                "--boards", "5", "--wins", "3", "--configs", "tt_extension", "--games", "2",
                "--heatmap", "--output-dir", folder])
            with patch("builtins.__import__", side_effect=no_matplotlib), \
                    patch.object(batch, "play_game", side_effect=fake_game), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(batch.run(args), 0)
            self.assertIn("heatmap skipped", err.getvalue())
            self.assertTrue(all((Path(folder) / name).is_file()
                                for name in ("summary.csv", "summary.json", "win_rate_matrix.md")))

    def test_all_invalid_combinations_do_not_run_or_invent_results(self):
        with tempfile.TemporaryDirectory() as folder:
            args = batch.build_parser().parse_args([
                "--boards", "5", "--wins", "6", "--games", "2", "--output-dir", folder])
            with patch.object(batch, "play_game") as play, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(batch.run(args), 0)
            play.assert_not_called()
            data = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["summary"], [])
            self.assertEqual(data["games"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
