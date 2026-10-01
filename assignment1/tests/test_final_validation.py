"""Tests for the isolated Fast Move Features OFF/ON validation runner."""

import hashlib
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import final_validation as fv
import search_optimization_ablation as soa


class FinalValidationTests(unittest.TestCase):
    def test_feature_order_alternates_and_does_not_change_ai_defaults(self):
        fixture = next(f for f in soa.build_fixtures() if f["strategy"] == "open_position")
        args = Namespace(rounds=2, fixed_depth=1, fixed_time=0.01, depth_budget=0.5)
        calls = []

        def fake_run(_fixture, _config, mode, **kwargs):
            calls.append((mode, kwargs["fast_features"]))
            return {"feature_calls": 1, "stable": True}

        with patch.object(fv.soa, "run_case", side_effect=fake_run):
            fv._run_paired(fixture, "fixed_depth", args, 0)
            fv._run_paired(fixture, "fixed_depth", args, 1)
        self.assertEqual(calls, [("fixed_depth", False), ("fixed_depth", True),
                                 ("fixed_depth", True), ("fixed_depth", False)])
        self.assertTrue(soa.GomokuAI(1, 5, 3).use_fast_move_features)

    def test_manifest_has_hashes_version_and_dirty_state(self):
        args = Namespace(fixture_ids=None, rounds=1, fixed_depth=1, fixed_time=0.01,
                         depth_budget=0.5)
        manifest = fv.build_manifest(args)
        self.assertTrue(manifest["git_commit"] is None or isinstance(manifest["git_commit"], str))
        self.assertTrue(manifest["git_dirty"] is None or isinstance(manifest["git_dirty"], bool))
        source = Path(fv.__file__)
        self.assertEqual(manifest["sha256"]["final_validation.py"],
                         hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertIn("python_version", manifest)
        self.assertFalse(manifest["parameters"]["feature_modes"][0])
        self.assertTrue(manifest["parameters"]["feature_modes"][1])

    def test_open_fixture_is_not_tactical_failure_and_gate_stays_independent(self):
        fixture = next(f for f in soa.build_fixtures() if f["strategy"] == "open_position")
        rows = []
        for fast in (False, True):
            rows.append({"fixture_id": fixture["id"], "round": 1, "mode": "fixed_depth",
                         "fast_features": fast, "feature_calls": 1,
                         "elapsed": 0.1 if not fast else 0.095,
                         "depth": 1, "score": 100.0, "stable": True,
                         "tactical_correct": None, "oracle_status": "not_applicable"})
            rows.append({"fixture_id": fixture["id"], "round": 1, "mode": "fixed_time",
                         "fast_features": fast, "feature_calls": 1,
                         "elapsed": 0.1 if not fast else 0.001,
                         "depth": 1, "score": 100.0, "stable": True,
                         "tactical_correct": None, "oracle_status": "not_applicable"})
        args = Namespace(fixed_depth=1)
        equivalence = {"equivalence_pass": True, "comparisons": 10,
                       "order_comparisons": 2, "max_error": 0.0, "failures": []}
        summary = fv.summarize(rows, [fixture], args, equivalence)
        self.assertIsNone(fixture.get("tactical_correct"))
        self.assertFalse(summary["gate_pass"])  # no >=10% speedup
        self.assertAlmostEqual(summary["median_elapsed_reduction"], 0.05)
        self.assertEqual(summary["stable_failures"], [])
        self.assertEqual(summary["fixed_depth_incomplete_records"], [])
        self.assertTrue(soa.GomokuAI(1, 5, 3).use_fast_move_features)

    def test_real_fixture_feature_equivalence_and_both_search_paths(self):
        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k5_near_full_01")
        result = fv.compare_feature_equivalence([fixture])
        self.assertTrue(result["equivalence_pass"], result["failures"][:2])
        self.assertGreater(result["comparisons"], 0)
        old = soa.run_case(fixture, "B3", "fixed_depth", fixed_depth=1,
                           depth_time_limit=0.5, fast_features=False)
        new = soa.run_case(fixture, "B3", "fixed_depth", fixed_depth=1,
                           depth_time_limit=0.5, fast_features=True)
        self.assertTrue(old["stable"] and new["stable"])
        self.assertEqual(old["depth"], new["depth"])
        self.assertLessEqual(abs(old["score"] - new["score"]), 1e-9)

    def test_input_snapshot_check_detects_fixture_mutation(self):
        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k5_near_full_01")
        original = [row[:] for row in fixture["board"]]
        position_type = fv._Position

        def mutating_position(ai, board):
            position = position_type(ai, board)
            fixture["board"][0][0] = 9 if fixture["board"][0][0] != 9 else 8
            return position

        try:
            with patch.object(fv, "_Position", side_effect=mutating_position):
                result = fv.compare_feature_equivalence([fixture])
            self.assertIn("input_mutation", {failure["kind"] for failure in result["failures"]})
        finally:
            fixture["board"] = original

    def test_search_mate_early_exit_uses_rule_verified_fork_for_three_open_fixtures(self):
        expected = {
            "n5_k3_open_sparse_03": (0, 1),
            "n5_k3_open_sparse_04": (1, 0),
            "n5_k3_open_sparse_05": (1, 2),
        }
        fixtures = {f["id"]: f for f in soa.build_fixtures()}
        for fixture_id, move in expected.items():
            fixture = fixtures[fixture_id]
            before = [row[:] for row in fixture["board"]]
            proof = fv.prove_search_early_win(fixture, {"move": move, "score": 1e12 - 3})
            self.assertIsNotNone(proof, fixture_id)
            self.assertTrue(proof["forced_win_boolean"])
            self.assertFalse(proof["own_win_now"])
            self.assertGreaterEqual(len(proof["own_immediate_winning_cells_after_move"]), 2)
            self.assertEqual(proof["opponent_immediate_winning_cells_after_move"], [])
            self.assertEqual(fixture["board"], before)
            self.assertEqual(fixture["oracle_status"], "not_applicable")
            self.assertIsNone(fixture.get("tactical_correct"))
            args = Namespace(fixed_depth=2, fixed_time=0.05, depth_budget=2.0)
            fake_row = {"move": list(move), "score": 1e12 - 3, "depth": 1,
                        "feature_calls": 1, "stable": True, "legal": True,
                        "tactical_correct": None}
            with patch.object(fv.soa, "run_case", return_value=fake_row.copy()):
                paired = fv._run_paired(fixture, "fixed_depth", args, 0)
            for result in paired.values():
                self.assertEqual(result["early_exit"], "proven_search_win")
                self.assertTrue(fv._has_valid_early_exit_proof(result))

    def test_fake_mate_score_without_rule_fork_or_with_opponent_win_is_rejected(self):
        board = soa.blank(5)
        board[0][0:2] = [2, 2]
        fixture = {"N": 5, "K": 3, "player": 1, "board": board}
        self.assertIsNone(fv.prove_search_early_win(fixture, {"move": (4, 4), "score": 1e12 - 3}))
        self.assertIsNone(fv.prove_search_early_win(fixture, {"move": (0, 2), "score": 1e12 - 3}))
        rows = soa.winning_cells(board, 2, 3)
        self.assertEqual(rows, [(0, 2)])

    def test_missing_off_on_pair_forces_gate_failure(self):
        fixture = next(f for f in soa.build_fixtures() if f["strategy"] == "open_position")
        rows = [
            {"fixture_id": fixture["id"], "round": 1, "mode": "fixed_depth",
             "fast_features": False, "feature_calls": 1, "elapsed": 0.2, "depth": 1,
             "score": 12.0, "stable": True},
            {"fixture_id": fixture["id"], "round": 1, "mode": "fixed_depth",
             "fast_features": True, "feature_calls": 1, "elapsed": 0.1, "depth": 1,
             "score": 12.0, "stable": True},
            {"fixture_id": fixture["id"], "round": 1, "mode": "fixed_time",
             "fast_features": False, "feature_calls": 1, "elapsed": 0.2, "depth": 1,
             "score": 12.0, "stable": True},
        ]
        args = Namespace(fixed_depth=1)
        equivalence = {"equivalence_pass": True, "comparisons": 1,
                       "order_comparisons": 1, "max_error": 0.0, "failures": []}
        summary = fv.summarize(rows, [fixture], args, equivalence)
        self.assertFalse(summary["gate_pass"])
        self.assertEqual(len(summary["missing_pairs"]), 1)

    def test_unverified_early_exit_label_does_not_hide_incomplete_depth(self):
        fixture = next(f for f in soa.build_fixtures() if f["strategy"] == "open_position")
        rows = []
        for fast in (False, True):
            for mode in ("fixed_depth", "fixed_time"):
                rows.append({"fixture_id": fixture["id"], "round": 1, "mode": mode,
                             "fast_features": fast, "feature_calls": 1, "elapsed": 0.01,
                             "depth": 1 if mode == "fixed_depth" else 2,
                             "effective_depth_target": 2, "requested_depth": 2,
                             "score": 1e12 - 3, "stable": True,
                             "early_exit": "proven_search_win"})
        equivalence = {"equivalence_pass": True, "comparisons": 1,
                       "order_comparisons": 1, "max_error": 0.0, "failures": []}
        summary = fv.summarize(rows, [fixture], Namespace(fixed_depth=2), equivalence)
        self.assertEqual(len(summary["fixed_depth_incomplete_records"]), 2)

    def test_profiles_freeze_historical_and_distinguish_final_from_submitted(self):
        for profile in ("B0", "B1", "B2", "B3"):
            flags = fv.profile_flags(profile)
            self.assertFalse(flags["fast_move_features"])
            self.assertFalse(flags["pn_shared_budget"])
            self.assertFalse(any(flags[name] for name in
                                 ("history_ordering", "tt_depth_replacement", "pvs",
                                  "aspiration", "lmr")))
        candidate_flags = fv.profile_flags("Final candidate")
        submitted_flags = fv.profile_flags("submitted_default")
        self.assertTrue(candidate_flags["fast_move_features"])
        self.assertTrue(candidate_flags["pn_shared_budget"])
        self.assertTrue(submitted_flags["fast_move_features"])
        self.assertFalse(submitted_flags["pn_shared_budget"])
        self.assertEqual((submitted_flags["tt"], submitted_flags["threat_extension"],
                          submitted_flags["progressive_neighborhood"]), (True, True, False))
        submitted = fv.make_ai_profile(1, 9, 5, "submitted_default")
        b2 = fv.make_ai_profile(1, 9, 5, "B2")
        self.assertEqual((submitted.use_tt, submitted.use_threat_extension,
                          submitted.enable_progressive_neighborhood,
                          submitted.use_fast_move_features, submitted.use_pn_shared_budget),
                         (True, True, False, True, False))
        self.assertFalse(b2.use_fast_move_features)
        self.assertNotEqual((submitted.use_fast_move_features, submitted.use_pn_shared_budget),
                            (b2.use_fast_move_features, b2.use_pn_shared_budget))

    def test_fixed_metrics_keep_incomplete_tactical_sample_in_overall_denominator(self):
        base = {"profile": "B0", "requested_depth": 2, "N": 5, "K": 3,
                "expected_strategy": "immediate_win", "legal": True, "stable": True,
                "nodes": 10, "elapsed": 0.1, "actual_depth": 1, "target_completed": False,
                "stable_failure": False, "internal_budget_exhaustion": False,
                "early_solved": False, "early_tactical_return": False,
                "tactical_correct": True, "oracle_status": "proven"}
        completed_wrong = {**base, "actual_depth": 2, "target_completed": True,
                           "tactical_correct": False}
        open_row = {**base, "oracle_status": "not_applicable", "tactical_correct": None}
        unknown_row = {**base, "oracle_status": "unknown", "tactical_correct": None}
        summary = fv.summarize_fixed([base, completed_wrong, open_row, unknown_row])
        overall = next(row for row in summary["by_profile_depth"]
                       if row["profile"] == "B0" and row["requested_depth"] == 2)
        self.assertEqual(overall["samples_all"], 4)
        self.assertEqual(overall["target_completed_count"], 1)
        self.assertEqual(overall["completion_rate"], 0.25)
        self.assertEqual(overall["proven_tactical_total"], 2)
        self.assertEqual(overall["proven_tactical_completed"], 1)
        self.assertEqual(overall["accuracy_among_completed"], 0.0)
        self.assertEqual(overall["time_capped_overall_accuracy"], 0.5)
        self.assertEqual(overall["not_applicable_count"], 1)
        self.assertEqual(overall["unknown_count"], 1)

    def test_proven_early_search_win_does_not_forge_depth_completion(self):
        fixture = next(f for f in soa.build_fixtures()
                       if f["id"] == "n5_k3_open_sparse_03")
        fake = {"move": [0, 1], "depth": 1, "score": 1e12 - 3,
                "nodes": 4, "elapsed": 0.01, "feature_calls": 1,
                "legal": True, "board_unchanged": True, "stable": True,
                "tactical_correct": None, "oracle_status": "not_applicable",
                "timed_out": False, "stats_snapshot": {"nodes": 4}}
        with patch.object(fv.soa, "run_case", return_value=fake.copy()):
            row = fv.run_fixed_case(fixture, "B0", 2, 0.25)
        self.assertTrue(row["early_solved"])
        self.assertFalse(row["target_completed"])
        self.assertEqual(row["requested_depth"], 2)
        self.assertEqual(row["actual_depth"], 1)
        self.assertEqual(row["reason"], "MATE_proven")
        self.assertTrue(row["early_exit_proof"]["forced_win_boolean"])

    def test_fixed_one_fixture_profile_writes_machine_readable_results(self):
        with tempfile.TemporaryDirectory() as temp:
            args = Namespace(command="fixed", fixture_ids=["n5_k5_near_full_01"],
                             profiles=["B0"], depths=[1], time_cap=0.5,
                             output_root=temp)
            payload = fv.run_fixed(args)
            self.assertEqual(payload["record_count"], 1)
            row = payload["records"][0]
            self.assertEqual(row["profile"], "B0")
            self.assertFalse(row["profile_flags"]["fast_move_features"])
            self.assertFalse(row["profile_flags"]["pn_shared_budget"])
            directory = next(Path(temp).glob("fixed_*"))
            saved = json.loads((directory / "fixed_validation.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["records"][0]["requested_depth"], 1)
            self.assertIn("stats_snapshot", saved["records"][0])

        fixture = next(f for f in soa.build_fixtures() if f["id"] == "n5_k5_near_full_01")
        submitted = fv.run_fixed_case(fixture, "submitted_default", 1, 0.5)
        self.assertEqual(submitted["config"], "submitted_default")
        self.assertTrue(submitted["profile_flags"]["fast_move_features"])
        self.assertFalse(submitted["profile_flags"]["pn_shared_budget"])
        self.assertEqual(submitted["config_flags"]["tt"], True)
        self.assertEqual(submitted["config_flags"]["threat_extension"], True)
        self.assertEqual(submitted["config_flags"]["progressive_neighborhood"], False)

    def test_fixed_cli_accepts_quoted_final_candidate_profile_name(self):
        args = fv.build_parser().parse_args(["fixed", "--profiles", "Final candidate",
                                             "--depths", "1", "--time-cap", "0.1"])
        self.assertEqual(args.command, "fixed")
        self.assertEqual(args.profiles, ["Final candidate"])
        self.assertEqual(args.depths, [1])


if __name__ == "__main__":
    unittest.main()
