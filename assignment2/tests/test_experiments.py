"""Focused unit tests for the frozen experiment runner."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assignment2 import experiments
from assignment2.data_pipeline import OfficialTestData, ValidationData


def _toy_validation_data(n_samples: int = 30) -> ValidationData:
    original_X = (
        np.arange(n_samples * 784, dtype=np.uint32).reshape(n_samples, 784) % 256
    ).astype(np.uint8)
    original_y = (np.arange(n_samples, dtype=np.int64) % 10).astype(np.int64)
    fit_indices = np.arange(0, n_samples, 3, dtype=np.int64)
    validation_indices = np.asarray(
        [index for index in range(n_samples) if index % 3], dtype=np.int64
    )
    return ValidationData(
        X_fit=original_X[fit_indices],
        y_fit=original_y[fit_indices],
        X_validation=original_X[validation_indices],
        y_validation=original_y[validation_indices],
        fit_indices=fit_indices,
        validation_indices=validation_indices,
        metadata={
            "train_samples": n_samples,
            "seed": 2026,
            "data_dir": "toy",
            "manifest_sha256": "a" * 64,
            "verified_file_sha256": {
                "train-images-idx3-ubyte.gz": "b" * 64,
                "train-labels-idx1-ubyte.gz": "c" * 64,
            },
            "fit_indices_sha256": "d" * 64,
            "validation_indices_sha256": "e" * 64,
            "fit_samples": int(fit_indices.size),
            "validation_samples": int(validation_indices.size),
            "fit_class_counts": {},
            "validation_class_counts": {},
            "validation_quotas": {},
            "split_rule": "test-only deterministic toy split",
        },
    )


class FrozenConfigurationTests(unittest.TestCase):
    def test_exact_six_configurations_and_fixed_pixel_encodings(self):
        configs = experiments.frozen_experiment_configurations()
        self.assertEqual(
            tuple(config["id"] for config in configs), experiments.EXPERIMENT_IDS
        )
        self.assertEqual({config["alpha"] for config in configs}, {1.0})
        by_id = {config["id"]: config for config in configs}
        self.assertEqual(
            by_id["P-B"]["pixel_encoding"],
            "binary, foreground iff pixel > 128",
        )
        self.assertEqual(by_id["P-C"]["pixel_bin_boundaries"], [0, 64, 160])
        self.assertEqual(by_id["F-S"]["feature_count"], 6)
        self.assertEqual(by_id["F-ST"]["feature_count"], 8)
        self.assertEqual(by_id["F-STSk"]["feature_count"], 10)
        self.assertEqual(
            by_id["BN-STSk"]["model_class"], "LegacyBayesNetClassifier"
        )
        self.assertEqual(
            by_id["BN-STSk"]["feature_parent_map"],
            [None, None, None, None, None, None, None, None, 7, 6],
        )

    def test_run_document_disables_feature_cache(self):
        metadata = _toy_validation_data().metadata
        identity = {
            "train_data_sha256": "f" * 64,
            "fit_indices_sha256": metadata["fit_indices_sha256"],
            "validation_indices_sha256": metadata["validation_indices_sha256"],
            "source_sha256": {},
        }
        document = experiments._new_config_document(identity, metadata)
        self.assertFalse(document["cache_policy"]["feature_cache_enabled"])
        self.assertFalse(document["cache_policy"]["feature_cache_read"])
        self.assertFalse(document["cache_policy"]["feature_cache_write"])
        self.assertIn("> 128", by_id := document["experiment_configurations"][0]["pixel_encoding"])
        self.assertEqual(by_id, "binary, foreground iff pixel > 128")


class DataFlowTests(unittest.TestCase):
    def test_reconstruction_restores_canonical_order_and_checks_coverage(self):
        data = _toy_validation_data(30)
        X, y = experiments.reconstruct_full_training_arrays(data)
        combined = np.concatenate((data.fit_indices, data.validation_indices))
        expected_X = np.empty_like(X)
        expected_y = np.empty_like(y)
        expected_X[data.fit_indices] = data.X_fit
        expected_X[data.validation_indices] = data.X_validation
        expected_y[data.fit_indices] = data.y_fit
        expected_y[data.validation_indices] = data.y_validation
        self.assertEqual(np.unique(combined).size, 30)
        np.testing.assert_array_equal(X, expected_X)
        np.testing.assert_array_equal(y, expected_y)
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(y.dtype, np.int64)

    def test_validation_input_loader_never_calls_official_test_loader(self):
        fake_data = object()
        with (
            mock.patch.object(
                experiments.data_pipeline,
                "load_validation_data",
                return_value=fake_data,
            ) as load_validation,
            mock.patch.object(
                experiments.data_pipeline,
                "load_official_test",
                side_effect=AssertionError("official test must stay closed"),
            ) as load_test,
        ):
            loaded = experiments._load_stage_inputs("validation")
        self.assertIs(loaded["validation_data"], fake_data)
        load_validation.assert_called_once_with(None)
        load_test.assert_not_called()

    def test_final_test_input_loader_reconstructs_training_before_loading_test(self):
        fake_data = _toy_validation_data(30)
        test_X = np.zeros((10, 784), dtype=np.uint8)
        test_y = np.arange(10, dtype=np.int64)
        fake_test = OfficialTestData(
            X_test=test_X,
            y_test=test_y,
            metadata={"split": "official_test"},
        )
        with (
            mock.patch.object(
                experiments.data_pipeline,
                "load_validation_data",
                return_value=fake_data,
            ) as load_validation,
            mock.patch.object(
                experiments.data_pipeline,
                "load_official_test",
                return_value=fake_test,
            ) as load_test,
        ):
            loaded = experiments._load_stage_inputs("final-test")
        expected_X, expected_y = experiments.reconstruct_full_training_arrays(
            fake_data
        )
        np.testing.assert_array_equal(loaded["X_train"], expected_X)
        np.testing.assert_array_equal(loaded["y_train"], expected_y)
        self.assertIs(loaded["official_test"], fake_test)
        load_validation.assert_called_once_with(None)
        load_test.assert_called_once_with(None)

    def test_reconstruction_rejects_overlapping_indices(self):
        data = _toy_validation_data(30)
        broken = ValidationData(
            X_fit=data.X_fit,
            y_fit=data.y_fit,
            X_validation=data.X_validation,
            y_validation=data.y_validation,
            fit_indices=data.fit_indices,
            validation_indices=np.concatenate(
                (data.validation_indices[:-1], data.fit_indices[:1])
            ),
            metadata=data.metadata,
        )
        with self.assertRaisesRegex(ValueError, "overlap or omit"):
            experiments.reconstruct_full_training_arrays(broken)


class ModelExecutionTests(unittest.TestCase):
    def test_six_models_use_metric_api_and_write_expected_artifacts(self):
        n_train = 20
        X_train = np.zeros((n_train, 784), dtype=np.uint8)
        y_train = np.tile(np.arange(10, dtype=np.int64), 2)
        X_eval = np.zeros((10, 784), dtype=np.uint8)
        y_eval = np.arange(10, dtype=np.int64)
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            rows, class_rows, details = experiments._run_six_models(
                "validation",
                X_train,
                y_train,
                X_eval,
                y_eval,
                output_dir,
                manifest_sha256="a" * 64,
                train_data_sha256="b" * 64,
                fit_indices_sha256="c" * 64,
                validation_indices_sha256="d" * 64,
                feature_source_sha256="e" * 64,
            )
            self.assertEqual(
                tuple(row["experiment"] for row in rows),
                experiments.EXPERIMENT_IDS,
            )
            self.assertEqual(len(class_rows), 60)
            self.assertEqual(set(details["deterministic_checks"]), set(experiments.EXPERIMENT_IDS))
            self.assertEqual(
                details["timing"]["summary_feature_train_shape"],
                [n_train, 10],
            )
            by_id = {row["experiment"]: row for row in rows}
            self.assertEqual(by_id["P-B"]["feature_extraction_seconds"], 0.0)
            self.assertEqual(by_id["P-C"]["feature_extraction_seconds"], 0.0)
            self.assertTrue(by_id["P-B"]["train_includes_feature_extraction"])
            self.assertTrue(by_id["P-C"]["inference_includes_feature_extraction"])
            self.assertFalse(by_id["F-S"]["train_includes_feature_extraction"])
            self.assertTrue(by_id["BN-STSk"]["train_includes_feature_extraction"])
            self.assertTrue(by_id["BN-STSk"]["inference_includes_feature_extraction"])
            self.assertTrue(all(row["exact_prediction_match"] for row in rows))
            self.assertTrue(all(row["replay_seconds"] >= 0 for row in rows))
            prediction_path = output_dir / "predictions_validation.npz"
            self.assertEqual(details["prediction_artifact"], prediction_path.name)
            with np.load(prediction_path, allow_pickle=False) as predictions:
                self.assertEqual(
                    tuple(predictions["experiment_ids"].tolist()),
                    experiments.EXPERIMENT_IDS,
                )
                self.assertEqual(predictions["predictions"].shape, (6, 10))
                np.testing.assert_array_equal(predictions["y_true"], y_eval)
                for index, experiment_id in enumerate(experiments.EXPERIMENT_IDS):
                    np.testing.assert_array_equal(
                        predictions["predictions"][index],
                        details["predictions"][experiment_id],
                    )
            for row in rows:
                matrix_path = output_dir / row["confusion_matrix_path"]
                self.assertTrue(matrix_path.is_file())
                self.assertEqual(
                    Path(row["confusion_matrix_path"]).parts[0],
                    "confusion_matrix",
                )
                self.assertEqual(row["predictions_path"], prediction_path.name)
                with matrix_path.open("r", encoding="utf-8", newline="") as stream:
                    matrix_rows = list(csv.reader(stream))
                self.assertEqual(matrix_rows[0][0], "true_label")
                self.assertEqual(len(matrix_rows), 11)
                self.assertEqual(sum(int(value) for value in matrix_rows[1][1:]), 1)
                self.assertEqual(
                    details["deterministic_checks"][row["experiment"]][
                        "confusion_matrix_count"
                    ],
                    10,
                )
                self.assertTrue(
                    details["deterministic_checks"][row["experiment"]][
                        "exact_prediction_match"
                    ]
                )
            self.assertEqual(
                details["deterministic_checks"]["P-B"]["confusion_matrix_count"],
                X_eval.shape[0],
            )

    def test_runner_rejects_mismatched_existing_run_identity(self):
        metadata = _toy_validation_data().metadata
        identity = {"schema_version": 1, "wrong": "old"}
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "configs.json").write_text(
                '{"run_identity": {"schema_version": 1, "wrong": "old"}}\n',
                encoding="utf-8",
            )
            with self.assertRaises(experiments.RunArtifactCompatibilityError):
                experiments._load_or_create_config(
                    output_dir, {"schema_version": 1, "new": "current"}, metadata
                )


class EntryPointTests(unittest.TestCase):
    def test_cli_defaults_to_integrated_model_and_is_cwd_independent(self):
        parser = experiments
        arguments = (
            __import__("assignment2.main", fromlist=["build_argument_parser"])
            .build_argument_parser()
            .parse_args([])
        )
        self.assertIsNone(arguments.stage)
        self.assertFalse(arguments.legacy_six)
        main_path = Path(parser.__file__).with_name("main.py")
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-B", str(main_path), "--help"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--stage", result.stdout)
        self.assertIn("final-test", result.stdout)


if __name__ == "__main__":
    unittest.main()
