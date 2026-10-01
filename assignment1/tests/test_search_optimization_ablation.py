"""Tests for deterministic fixed-position search instrumentation fixtures."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import search_optimization_ablation as soa


class SearchOptimizationAblationTests(unittest.TestCase):
    def test_fixture_panel_has_required_coverage_and_is_deterministic(self):
        first = soa.build_fixtures()
        second = soa.build_fixtures()
        self.assertGreaterEqual(len(first), 30)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual({(f["N"], f["K"]) for f in first}, set(soa.BOARD_K_PAIRS))
        self.assertTrue(soa.validate_fixtures(first))
        for fixture in first:
            self.assertFalse(soa.has_win(fixture["board"], 1, fixture["K"]), fixture["id"])
            self.assertFalse(soa.has_win(fixture["board"], 2, fixture["K"]), fixture["id"])
            self.assertEqual(soa._turn_from_counts(fixture["board"]), fixture["player"])
        open_fixtures = [f for f in first if f["strategy"] == "open_position"]
        self.assertGreaterEqual(len(open_fixtures), 30)
        self.assertTrue(all(not soa.winning_cells(f["board"], 1, f["K"])
                            and not soa.winning_cells(f["board"], 2, f["K"])
                            for f in open_fixtures))

    def test_at_least_30_open_fixtures_enter_ordering_features(self):
        open_fixtures = [f for f in soa.build_fixtures() if f["strategy"] == "open_position"]
        self.assertGreaterEqual(len(open_fixtures), 30)
        rows = [soa.run_case(f, "B0", "fixed_depth", fixed_depth=1,
                             fixed_time=0.01, depth_time_limit=1.0) for f in open_fixtures]
        self.assertEqual(len(rows), len(open_fixtures))
        self.assertTrue(all(row["stable"] and row["board_unchanged"] for row in rows))
        self.assertTrue(all(row["feature_calls"] > 0 for row in rows))

    def test_forced_action_and_near_full_expectations_are_proven(self):
        fixtures = soa.build_fixtures()
        wins = [f for f in fixtures if f["strategy"] == "immediate_win"]
        blocks = [f for f in fixtures if f["strategy"] == "forced_block"]
        forks = [f for f in fixtures if f["strategy"] == "create_double_threat"]
        near_full = [f for f in fixtures if f["strategy"] == "only_empty_cell"]
        self.assertEqual(len(wins), 10)
        self.assertEqual(len(blocks), 10)
        self.assertEqual(len(forks), 5)
        self.assertEqual(len(near_full), 6)
        for fixture in wins:
            self.assertTrue(fixture["expected_moves"])
            self.assertEqual({tuple(p) for p in fixture["expected_moves"]},
                             set(soa.winning_cells(fixture["board"], fixture["player"], fixture["K"])))
        for fixture in blocks:
            self.assertFalse(fixture["own_winning_cells"])
            self.assertEqual({tuple(p) for p in fixture["expected_moves"]},
                             set(soa.winning_cells(fixture["board"], 3 - fixture["player"], fixture["K"])))
        for fixture in forks:
            after = [row[:] for row in fixture["board"]]
            r, c = fixture["expected_move"]
            after[r][c] = fixture["player"]
            self.assertGreaterEqual(len(soa.winning_cells(after, fixture["player"], fixture["K"])), 2)
        for fixture in near_full:
            self.assertEqual(sum(cell == 0 for row in fixture["board"] for cell in row), 1)

    def test_instrumented_fixed_depth_and_fixed_time_cases_preserve_board(self):
        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k3_open_sparse")
        depth_row = soa.run_case(fixture, "B0", "fixed_depth", fixed_depth=1,
                                 fixed_time=0.01, depth_time_limit=0.5)
        repeated_depth_row = soa.run_case(fixture, "B0", "fixed_depth", fixed_depth=1,
                                          fixed_time=0.01, depth_time_limit=0.5)
        time_row = soa.run_case(fixture, "B0", "fixed_time", fixed_depth=1,
                                fixed_time=0.01, depth_time_limit=0.5)
        required = {"move", "depth", "nodes", "order_seconds", "feature_calls", "elapsed", "timed_out"}
        self.assertTrue(required.issubset(depth_row))
        self.assertTrue(required.issubset(time_row))
        self.assertTrue(depth_row["legal"] and depth_row["board_unchanged"])
        self.assertTrue(repeated_depth_row["legal"] and repeated_depth_row["board_unchanged"])
        self.assertTrue(time_row["legal"] and time_row["board_unchanged"])
        self.assertGreater(depth_row["feature_calls"], 0)
        self.assertGreaterEqual(depth_row["order_seconds"], 0.0)
        for key in ("move", "depth", "nodes", "feature_calls", "timed_out"):
            self.assertEqual(depth_row[key], repeated_depth_row[key], key)

    def test_cli_subset_fixture_is_accepted_and_written(self):
        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k5_near_full_01")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "subset.json"
            soa.main(["--fixture-ids", fixture["id"], "--configs", "B0",
                      "--fixed-depth", "1", "--fixed-time", "0.01",
                      "--depth-time-limit", "0.5", "--output", str(output)])
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["fixture_count"], 1)
            self.assertEqual(len(data["records"]), 2)
            self.assertIn("git_commit_at_run", data)
            self.assertIn("config_flags", data)
            self.assertFalse(data["fast_features"])
            self.assertFalse(data["records"][0]["fast_features"])
            self.assertEqual(data["records"][0]["config_flags"],
                             {**soa.CONFIG_FLAGS["B0"], "fast_move_features": False,
                              "history_ordering": False, "tt_depth_replacement": False,
                              "pvs": False, "aspiration": False,
                              "pn_shared_budget": False, "lmr": False})
            self.assertTrue(output.with_suffix(".csv").is_file())

    def test_cli_fast_features_flag_is_recorded_explicitly(self):
        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k5_near_full_01")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "fast.json"
            soa.main(["--fixture-ids", fixture["id"], "--configs", "B0",
                      "--fast-features", "--fixed-depth", "1",
                      "--depth-time-limit", "0.5", "--output", str(output)])
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(data["fast_features"])
            for record in data["records"]:
                self.assertTrue(record["fast_features"])
                self.assertIs(record["config_flags"]["fast_move_features"], True)


if __name__ == "__main__":
    unittest.main()
