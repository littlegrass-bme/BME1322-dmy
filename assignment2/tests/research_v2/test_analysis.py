"""Artifact-only tests for the V2 report generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from assignment2.research_v2.analysis import (  # noqa: E402
    ArtifactValidationError,
    EXPECTED_ARCHITECTURES,
    EXPECTED_FOLDS,
    EXPECTED_ROWS,
    EXPECTED_ROW_COLUMNS,
    current_source_hashes,
    load_run,
    render_report,
    sha256_file,
    sha256_json,
)
from assignment2.research_v2.evaluation import metrics  # noqa: E402


class AnalysisArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        (self.source_dir / "model.py").write_text("# fixture source\n", encoding="utf-8")
        self.y_true = np.arange(10, dtype=np.int64)
        self.y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _config(self, *, final=False):
        config = {
            "seed": 2026,
            "alpha": 1,
            "rows": {row: list(columns) for row, columns in EXPECTED_ROW_COLUMNS.items()},
            "data_protocol": "teacher-only",
            "data_sha256": {"train-images-fixture": "b" * 64},
            "source_sha256": current_source_hashes(self.source_dir),
            "protocol_sha256": "a" * 64,
        }
        if final:
            config["prior_official_test_use"] = (
                "frozen v1 already used official test; not historically unseen blind data"
            )
        else:
            config.update(optional_gq=False, optional_hstar=False)
        config["config_sha256"] = sha256_json(config)
        return config

    def _write_prediction(self, run_dir: Path, filename: str, *, indices=None):
        path = run_dir / filename
        args = {"y_true": self.y_true, "y_pred": self.y_pred}
        if indices is not None:
            args["indices"] = np.asarray(indices, dtype=np.int64)
        np.savez_compressed(path, **args)
        return path

    def _write_teacher_run(self, *, wrong_metrics=False, wrong_hash=False):
        run_dir = self.root / "assignment2/runs/v2/teacher-dev-20261013T120000Z-fixture01"
        run_dir.mkdir(parents=True)
        entries = []
        selections = []
        for fold in EXPECTED_FOLDS:
            selections.append({"fold": fold, "chosen": 0.20, "fit_n": 40, "validation_n": 10})
            indices = np.arange(fold * 10, (fold + 1) * 10, dtype=np.int64)
            archive = self._write_prediction(run_dir, f"fold-{fold}.npz", indices=indices)
            for row in EXPECTED_ROWS:
                for architecture in EXPECTED_ARCHITECTURES:
                    saved_metrics = metrics(self.y_true, self.y_pred)
                    if wrong_metrics and fold == 0 and row == "N0" and architecture == "NB":
                        saved_metrics["accuracy"] = 0.9
                    entry = {
                        "fold": fold,
                        "row": row,
                        "architecture": architecture,
                        "domain": "teacher",
                        "role": "outer development validation",
                        "cut": 0.20,
                        "fit_n": 40,
                        "validation_n": 10,
                        "fit_seconds": 0.01,
                        "predict_seconds": 0.002,
                        "metrics": saved_metrics,
                        "predictions": archive.name,
                        "predictions_sha256": sha256_file(archive),
                    }
                    if row == "N1+G+Q":
                        drops = [0.0, 0.1, 0.0, 0.0, 0.0]
                        entry["permutation"] = {
                            "baseline_accuracy": saved_metrics["accuracy"],
                            "seed": 2026,
                            "repeats": 5,
                            "groups": {
                                name: {
                                    "accuracy_drop_mean": float(np.mean(drops)),
                                    "accuracy_drop_std": float(np.std(drops, ddof=0)),
                                    "drops": drops,
                                }
                                for name in ("C+E", "H+J", "G", "Q")
                            },
                            "interpretation": "predictive dependence, not causal importance",
                        }
                    if wrong_hash and fold == 0 and row == "N0" and architecture == "NB":
                        entry["predictions_sha256"] = "0" * 64
                    entries.append(entry)

        config = self._config()
        payload = {
            "config": config,
            "selections": selections,
            "results": entries,
            "timing": {"normalization_seconds": 1.25, "features_0.2_seconds": 3.5},
            "validity": {
                "0.2": {
                    "G": {"valid": 54, "unavailable": 6},
                    "Q": {"valid": 48, "unavailable": 12},
                },
                "0.35": {
                    "G": {"valid": 50, "unavailable": 10},
                    "Q": {"valid": 47, "unavailable": 13},
                },
            },
            "smoke": False,
        }
        path = run_dir / "results.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _write_final_run(self):
        run_dir = self.root / "assignment2/runs/v2/teacher-dev-20261013T120000Z-finalfixture"
        test_dir = run_dir / "official_test"
        test_dir.mkdir(parents=True)
        archive = self._write_prediction(test_dir, "final.npz")
        entries = [
            {
                "row": row,
                "architecture": architecture,
                "domain": "teacher",
                "role": "locked official final",
                "fit_seconds": 0.02,
                "predict_seconds": 0.003,
                "metrics": metrics(self.y_true, self.y_pred),
                "predictions": archive.name,
                "predictions_sha256": sha256_file(archive),
            }
            for row in EXPECTED_ROWS
            for architecture in EXPECTED_ARCHITECTURES
        ]
        config = self._config(final=True)
        config.update(cut=0.35, selection={"chosen": 0.35, "scores": {"0.20": {"nb_accuracy": 0.8, "bn_accuracy": 0.9, "mean_accuracy": 0.85}}})
        config["models"] = {
            f"{row}__{architecture}": {
                "row": row,
                "architecture": architecture,
                "fit_seconds": 0.02,
            }
            for row in EXPECTED_ROWS
            for architecture in EXPECTED_ARCHITECTURES
        }
        # Update the config digest after adding the final-selection fields.
        config.pop("config_sha256")
        config["config_sha256"] = sha256_json(config)
        lock_path = run_dir / "final_lock.json"
        lock_path.write_text(json.dumps(config), encoding="utf-8")
        payload = {
            "config": config,
            "results": entries,
            "timing": {"normalization_seconds": 0.4},
            "validity": {"0.2": {"G": {"valid": 8, "unavailable": 2}, "Q": {"valid": 7, "unavailable": 3}}},
            "lock_sha256": sha256_file(lock_path),
        }
        path = test_dir / "results.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_recomputes_and_checks_metrics_and_archive_hash(self):
        path = self._write_teacher_run()
        loaded = load_run(
            path,
            stage="teacher_development",
            source_root=self.source_dir,
            require_full_splits=False,
        )
        self.assertEqual(len(loaded["records"]), 60)
        self.assertEqual(loaded["records"][0]["metrics"]["accuracy"], 1.0)
        self.assertTrue(loaded["records"][0]["hash_recorded"])

    def test_metric_or_npz_hash_mismatch_is_rejected(self):
        for options in ({"wrong_metrics": True}, {"wrong_hash": True}):
            with self.subTest(options=options):
                # Build an isolated run path for each mutation check.
                self.tearDown()
                self.setUp()
                path = self._write_teacher_run(**options)
                with self.assertRaises(ArtifactValidationError):
                    load_run(
                        path,
                        stage="teacher_development",
                        source_root=self.source_dir,
                        require_full_splits=False,
                    )

    def test_grouped_permutation_schema_and_repeat_summary_are_required(self):
        path = self._write_teacher_run()
        raw = json.loads(path.read_text(encoding="utf-8"))
        target = next(
            item
            for item in raw["results"]
            if item["fold"] == 0
            and item["row"] == "N1+G+Q"
            and item["architecture"] == "NB"
        )
        target["permutation"]["groups"].pop("Q")
        path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaisesRegex(ArtifactValidationError, "C\\+E, H\\+J, G and Q"):
            load_run(
                path,
                stage="teacher_development",
                source_root=self.source_dir,
                require_full_splits=False,
            )

        self.tearDown()
        self.setUp()
        path = self._write_teacher_run()
        raw = json.loads(path.read_text(encoding="utf-8"))
        target = next(
            item
            for item in raw["results"]
            if item["fold"] == 0
            and item["row"] == "N1+G+Q"
            and item["architecture"] == "NB"
        )
        target["permutation"]["groups"]["G"]["accuracy_drop_mean"] = 0.5
        path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaisesRegex(ArtifactValidationError, "differs from its five saved drops"):
            load_run(
                path,
                stage="teacher_development",
                source_root=self.source_dir,
                require_full_splits=False,
            )

    def test_current_source_hash_must_match_recorded_source(self):
        path = self._write_teacher_run()
        (self.source_dir / "model.py").write_text("# changed source\n", encoding="utf-8")
        with self.assertRaisesRegex(ArtifactValidationError, "source hashes differ"):
            load_run(
                path,
                stage="teacher_development",
                source_root=self.source_dir,
                require_full_splits=False,
            )

    def test_final_run_requires_historical_test_use_disclosure(self):
        path = self._write_final_run()
        loaded = load_run(
            path,
            stage="official_final",
            source_root=self.source_dir,
            require_full_splits=False,
        )
        self.assertEqual(len(loaded["records"]), 10)
        self.assertEqual(loaded["config"]["cut"], 0.35)
        self.assertEqual(loaded["run_dir"], path.parent.parent)
        self.assertTrue(all(item["artifact"].parent == path.parent for item in loaded["records"]))

    def test_final_run_fit_time_is_bound_to_unique_run_lock(self):
        path = self._write_final_run()
        lock_path = path.parent.parent / "final_lock.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        lock["models"]["N0__NB"]["fit_seconds"] = 0.0
        lock_path.write_text(json.dumps(lock), encoding="utf-8")
        with self.assertRaisesRegex(ArtifactValidationError, "final lock hash"):
            load_run(
                path,
                stage="official_final",
                source_root=self.source_dir,
                require_full_splits=False,
            )

    def test_report_states_missing_runs_without_metrics(self):
        report = render_report(self.root)
        self.assertIn("Teacher six-fold development: **not run yet**", report)
        self.assertIn("Locked official-test evaluation: **not run yet**", report)
        self.assertIn("pending real future collection", report)
        self.assertIn("about 55 samples", report)
        self.assertIn("optional BN G→Q edge ablation and H* repair branch are **not run**", report)
        self.assertNotIn("Accuracy | 6 |", report)

    def test_report_renders_only_recomputed_fixture_results_and_artifact_links(self):
        development_path = self._write_teacher_run()
        final_path = self._write_final_run()
        report_path = self.root / "assignment2/research_v2_report.md"
        report = render_report(
            self.root,
            output_path=report_path,
            source_root=self.source_dir,
            require_full_splits=False,
            development_run=development_path.parent,
            final_run=final_path.parent.parent,
        )
        self.assertTrue(report_path.is_file())
        self.assertIn("six registered stratified outer folds", report)
        self.assertIn("N0 is a new-run reference adapter", report)
        self.assertIn("fold-0.npz", report)
        self.assertIn("final.npz", report)
        self.assertIn("Pooled out-of-fold confusion matrices", report)
        self.assertIn("true labels are rows, predictions are columns", report)
        self.assertIn("not causal importance", report)
        self.assertIn("Δ Accuracy", report)
        self.assertIn("Grouped permutation", report)
        self.assertIn("had already used the official test", report)
        self.assertIn("NB:C+E", report)
        self.assertIn("https://yann.lecun.org/exdb/mnist/", report)
        self.assertIn("teacher-plus-historical-manual", report)
        self.assertIn("teacher-dev-20261013T120000Z-fixture01/results.json", report)
        self.assertIn("teacher-dev-20261013T120000Z-finalfixture/official_test/results.json", report)

    def test_report_does_not_guess_legacy_fixed_run_paths(self):
        old_path = self.root / "assignment2/runs/v2/teacher_development"
        old_path.mkdir(parents=True)
        (old_path / "results.json").write_text('{"results":[]}', encoding="utf-8")
        report = render_report(self.root)
        self.assertIn("Teacher six-fold development: **not run yet**", report)
        self.assertIn("Locked official-test evaluation: **not run yet**", report)

    def test_unique_run_arguments_must_exist_and_stay_inside_repository(self):
        with self.assertRaises(FileNotFoundError):
            render_report(self.root, development_run="assignment2/runs/v2/teacher-dev-missing")
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaisesRegex(ValueError, "inside repository_root"):
                render_report(self.root, development_run=outside)

    def test_metrics_marks_zero_support_classes_na(self):
        measured = metrics(np.array([0, 0]), np.array([0, 1]))
        self.assertFalse(measured["complete_class_support"])
        self.assertIsNone(measured["macro_precision"])
        self.assertIsNone(measured["macro_recall"])
        self.assertIsNone(measured["macro_f1"])
        self.assertIsNone(measured["per_class"][1]["precision"])
        self.assertIsNone(measured["per_class"][1]["recall"])
        self.assertIsNone(measured["per_class"][1]["f1"])
        self.assertIsInstance(measured["observed_class_macro_f1"], float)


if __name__ == "__main__":
    unittest.main()
