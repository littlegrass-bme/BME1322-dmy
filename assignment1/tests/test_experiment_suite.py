import csv
import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import experiment_suite as suite


def game(n, k, labels, limit, seed, winner=1):
    return {"N": n, "K": k, "seed": seed, "time_limit": limit,
            "black": labels[1], "white": labels[2], "winner": winner, "plies": 2,
            "failure": None, "moves": [
                {"player": 1, "config": labels[1], "move": [0, 0], "elapsed": .01,
                 "stats": {"depth": 2, "nodes": 8}, "error": None},
                {"player": 2, "config": labels[2], "move": [0, 1], "elapsed": .02,
                 "stats": {"depth": 1, "nodes": 3}, "error": None}],
            "colors": {"black": labels[1], "white": labels[2]}}


class ExperimentSuiteTests(unittest.TestCase):
    def test_argument_validation_and_parser(self):
        defaults = suite.build_parser().parse_args(["random"])
        self.assertIn(15, defaults.wins)
        args = suite.build_parser().parse_args(["random", "--boards", "5", "7", "--wins", "3", "4"])
        self.assertEqual(args.boards, [5, 7])
        self.assertEqual(args.games, 100)
        with self.assertRaises(ValueError):
            suite.validate_common(5, 6, 1)
        for bad_limit in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                suite.validate_common(5, 3, bad_limit)
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "even"):
                suite.run_random(Namespace(games=3, time_limit=1, boards=[5], wins=[3], output_dir=Path(td), seed=1))

    def test_default_maximum_pair_is_first_and_large_k_matrix_marker(self):
        args = suite.build_parser().parse_args(["random", "--games", "2", "--time-limit", ".1"])
        with TemporaryDirectory() as td:
            args.output_dir = Path(td)
            with patch.object(suite, "play_game", side_effect=lambda n, k, labels, limit, seed:
                              game(n, k, labels, limit, seed, winner=0)) as play:
                suite.run_random(args)
            first_call = play.call_args_list[0]
            self.assertEqual(first_call.args[:2], (15, 15))
            self.assertEqual(sorted(((n, k) for n in args.boards for k in args.wins if k <= n), reverse=True)[0], (15, 15))
            path = Path(td) / "invalid.csv"
            suite._write_matrix(path, [5], [15], {})
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["N \\ K", "15"])
            self.assertEqual(rows[1], ["5", "—"])

    def test_non_square_matrix_coordinates_and_invalid_marker(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "matrix.csv"
            suite._write_matrix(path, [5, 7], [3, 4, 6], {"5x3": {"status": "completed", "win_rate": .5,
                "wins": 2, "draws": 0, "losses": 2}, "7x6": {"status": "skipped_after_hardest_100pct"}})
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[1], ["5", "50%", "", "—"])
            self.assertEqual(rows[2], ["7", "", "", "SKIP*"])

    def test_random_sides_seeds_reproducibility_and_exact_pruning(self):
        with TemporaryDirectory() as td:
            def perfect(n, k, labels, limit, seed):
                return game(n, k, labels, limit, seed, winner=1 if labels[1] != "random" else 2)
            args = Namespace(games=100, time_limit=.1, boards=[5, 7], wins=[3], output_dir=Path(td), seed=40)
            with patch.object(suite, "play_game", side_effect=perfect) as play:
                first = suite.run_random(args)
            pair = first["random"]["pairs"]["baseline"]
            self.assertEqual(pair["7x3"]["wins"], 100)
            self.assertEqual(pair["5x3"]["status"], "skipped_after_hardest_100pct")
            with (Path(td) / "random_baseline_matrix.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[2][1], "100%")
            self.assertEqual(rows[1][1], "SKIP*")
            with (Path(td) / "random_baseline_details.csv").open(encoding="utf-8-sig") as stream:
                detail_rows = list(csv.DictReader(stream))
            skipped = next(row for row in detail_rows if row["status"] == "skipped_after_hardest_100pct")
            self.assertEqual(skipped["wins"], "")
            completed = next(row for row in detail_rows if row["status"] == "completed")
            self.assertEqual(completed["games"], "100")
            self.assertEqual(completed["wins"], "100")
            self.assertEqual(completed["total_plies"], "200")
            summary = (Path(td) / "summary.md").read_text(encoding="utf-8")
            self.assertLess(summary.index("## Baseline vs Random"), summary.index("## TT vs Random"))
            self.assertLess(summary.index("## TT vs Random"), summary.index("## TT+Extension vs Random"))
            self.assertIn(r"| N \ K | 3 |", summary)
            self.assertIn("| 5 | SKIP* |", summary)
            self.assertIn("每个配置对局 100 局，AI 执黑与执白各 50 局", summary)
            self.assertIn("seed 决定可复现的对局序列", summary)
            self.assertIn("100W/0D/0L", summary)
            self.assertIn("跳过项不生成对局，也不填造胜负数据", summary)
            self.assertIn("mean plies 是每局步数的算术平均，total plies 是所有已完成对局步数之和", summary)
            first_calls = play.call_args_list[:100]
            self.assertEqual([c.args[2][1] for c in first_calls].count("baseline"), 50)
            self.assertEqual([c.args[2][2] for c in first_calls].count("baseline"), 50)
            seeds = [c.args[4] for c in first_calls]
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertEqual(seeds, list(range(40, 140)))
            args2 = Namespace(games=4, time_limit=.1, boards=[5], wins=[3], output_dir=Path(td) / "smoke", seed=10)
            with patch.object(suite, "play_game", side_effect=lambda n,k,l,t,s: game(n,k,l,t,s)) as p1:
                suite.run_random(args2)
            seeds1 = [c.args[4] for c in p1.call_args_list]
            with patch.object(suite, "play_game", side_effect=lambda n,k,l,t,s: game(n,k,l,t,s)) as p2:
                suite.run_random(args2)
            self.assertEqual(seeds1, [c.args[4] for c in p2.call_args_list])
            self.assertTrue(all(v["status"] == "completed" for v in json.loads((Path(td) / "smoke" / "results.json").read_text())["random"]["pairs"]["baseline"].values()))

    def test_head_to_head_directed_results_timing_and_merge(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            existing = {"schema_version": 1, "metadata": {"old": True}, "random": {"preserve": 1}, "head_to_head": {}}
            (out / "results.json").write_text(json.dumps(existing))
            args = Namespace(board=5, win=3, time_limit=.1, seed=100, output_dir=out)
            with patch.object(suite, "play_game", side_effect=lambda n,k,l,t,s: game(n,k,l,t,s, winner=1 if s % 2 == 0 else 2)) as play:
                data = suite.run_head_to_head(args)
            self.assertEqual(play.call_count, 6)
            self.assertEqual(len({c.args[4] for c in play.call_args_list}), 6)
            result = data["head_to_head"]["5x3"]
            self.assertEqual(len(result["games"]), 6)
            for config in suite.CONFIGS:
                self.assertEqual(result["matrix"][config][config], "—")
            self.assertEqual(set(result["matrix"]["baseline"][c] for c in suite.CONFIGS if c != "baseline"), {"Black win", "White win"})
            self.assertEqual(result["games"][0]["black_timing"]["total_move_time"], .01)
            self.assertEqual(result["games"][0]["black_timing"]["mean_depth"], 2)
            self.assertEqual(result["games"][0]["white_timing"]["mean_nodes"], 3)
            self.assertEqual(data["random"], {"preserve": 1})
            summary = (out / "summary.md").read_text(encoding="utf-8")
            self.assertLess(summary.index("## TT+Extension vs Random"), summary.index("## Head-to-head 5x3"))
            with (out / "mode_vs_mode_5x3.csv").open(encoding="utf-8-sig") as stream:
                csv_rows = list(csv.reader(stream))
            self.assertEqual(csv_rows[1][1], "—")
            self.assertEqual({csv_rows[1][2], csv_rows[1][3]}, {"Black win", "White win"})


if __name__ == "__main__":
    unittest.main()
