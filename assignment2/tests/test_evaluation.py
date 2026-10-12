"""Hand-computed tests for the fixed 0..9 evaluation API."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "evaluation.py"
SPEC = importlib.util.spec_from_file_location("assignment2_evaluation", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

compute_classification_metrics = MODULE.compute_classification_metrics


class ClassificationMetricsTests(unittest.TestCase):
    def test_non_symmetric_hand_computed_confusion_and_metrics(self):
        y_true = np.array([0, 0, 0, 1, 1, 2, 3, 3], dtype=np.int64)
        y_pred = np.array([0, 1, 1, 1, 2, 2, 2, 0], dtype=np.int64)
        metrics = compute_classification_metrics(y_true, y_pred)

        expected_matrix = np.zeros((10, 10), dtype=np.int64)
        expected_matrix[0, 0] = 1
        expected_matrix[0, 1] = 2
        expected_matrix[1, 1] = 1
        expected_matrix[1, 2] = 1
        expected_matrix[2, 2] = 1
        expected_matrix[3, 0] = 1
        expected_matrix[3, 2] = 1
        np.testing.assert_array_equal(metrics["confusion_matrix"], expected_matrix)
        self.assertEqual(metrics["confusion_matrix"].dtype, np.dtype(np.int64))
        self.assertEqual(int(metrics["confusion_matrix"].sum()), len(y_true))
        self.assertFalse(
            np.array_equal(metrics["confusion_matrix"], metrics["confusion_matrix"].T)
        )

        per_class = metrics["per_class"]
        np.testing.assert_array_equal(
            per_class["support"], [3, 2, 1, 2, 0, 0, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            per_class["predicted_support"], [2, 3, 3, 0, 0, 0, 0, 0, 0, 0]
        )
        np.testing.assert_allclose(
            per_class["precision"], [1 / 2, 1 / 3, 1 / 3, 0, 0, 0, 0, 0, 0, 0]
        )
        np.testing.assert_allclose(
            per_class["recall"], [1 / 3, 1 / 2, 1, 0, 0, 0, 0, 0, 0, 0]
        )
        np.testing.assert_allclose(
            per_class["f1"], [2 / 5, 2 / 5, 1 / 2, 0, 0, 0, 0, 0, 0, 0]
        )
        self.assertAlmostEqual(metrics["accuracy"], 3 / 8)
        self.assertAlmostEqual(metrics["macro_precision"], 7 / 60)
        self.assertAlmostEqual(metrics["macro_recall"], 11 / 60)
        self.assertAlmostEqual(metrics["macro_f1"], 13 / 100)
        self.assertNotAlmostEqual(
            metrics["macro_f1"],
            2
            * metrics["macro_precision"]
            * metrics["macro_recall"]
            / (metrics["macro_precision"] + metrics["macro_recall"]),
        )

    def test_zero_division_for_missing_and_never_predicted_classes(self):
        metrics = compute_classification_metrics(
            np.array([0, 0, 4]), np.array([0, 5, 5])
        )
        per_class = metrics["per_class"]

        self.assertEqual(metrics["confusion_matrix"][4, 5], 1)
        self.assertEqual(per_class["support"][4], 1)
        self.assertEqual(per_class["predicted_support"][4], 0)
        self.assertEqual(per_class["precision"][4], 0.0)
        self.assertEqual(per_class["recall"][4], 0.0)
        self.assertEqual(per_class["predicted_support"][5], 2)
        self.assertEqual(per_class["support"][5], 0)
        self.assertEqual(per_class["precision"][5], 0.0)
        self.assertEqual(per_class["recall"][5], 0.0)
        self.assertEqual(per_class["f1"][5], 0.0)
        self.assertEqual(metrics["macro_precision"], 0.1)
        self.assertEqual(metrics["macro_recall"], 1 / 20)

    def test_balanced_perfect_predictions_have_all_scores_one(self):
        y_true = np.repeat(np.arange(10, dtype=np.int64), 3)
        metrics = compute_classification_metrics(y_true, y_true.copy())

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_precision"], 1.0)
        self.assertEqual(metrics["macro_recall"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        np.testing.assert_array_equal(
            metrics["confusion_matrix"], np.diag(np.full(10, 3, dtype=np.int64))
        )
        for key in ("precision", "recall", "f1"):
            np.testing.assert_array_equal(metrics["per_class"][key], np.ones(10))
        np.testing.assert_array_equal(metrics["per_class"]["support"], np.full(10, 3))
        np.testing.assert_array_equal(
            metrics["per_class"]["predicted_support"], np.full(10, 3)
        )

    def test_batch_confusion_matrices_sum_to_full_matrix(self):
        y_true = np.array([0, 1, 2, 0, 4, 2, 9, 4, 1], dtype=np.int64)
        y_pred = np.array([1, 1, 2, 0, 2, 0, 9, 4, 0], dtype=np.int64)
        full_matrix = compute_classification_metrics(y_true, y_pred)["confusion_matrix"]
        batch_matrix = np.zeros((10, 10), dtype=np.int64)
        for start, stop in ((0, 2), (2, 6), (6, 9)):
            batch_matrix += compute_classification_metrics(
                y_true[start:stop], y_pred[start:stop]
            )["confusion_matrix"]
        np.testing.assert_array_equal(batch_matrix, full_matrix)

    def test_return_types_and_integral_float_labels(self):
        metrics = compute_classification_metrics(
            np.array([0.0, 1.0]), np.array([0.0, 1.0])
        )
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            self.assertIs(type(metrics[key]), float)
        self.assertEqual(metrics["confusion_matrix"].dtype, np.dtype(np.int64))
        self.assertEqual(set(metrics["per_class"]), {
            "precision", "recall", "f1", "support", "predicted_support"
        })
        for key in ("precision", "recall", "f1"):
            self.assertEqual(metrics["per_class"][key].dtype, np.dtype(np.float64))
            self.assertEqual(metrics["per_class"][key].shape, (10,))
        for key in ("support", "predicted_support"):
            self.assertEqual(metrics["per_class"][key].dtype, np.dtype(np.int64))
            self.assertEqual(metrics["per_class"][key].shape, (10,))

    def test_invalid_empty_or_mismatched_inputs_raise_clear_errors(self):
        invalid_cases = (
            (np.array([], dtype=np.int64), np.array([], dtype=np.int64), "empty"),
            (np.array([0, 1]), np.array([0]), "same length"),
            (np.array([[0, 1]]), np.array([0, 1]), "shape"),
            (np.array([0, 10]), np.array([0, 1]), "0..9"),
            (np.array([0, 1]), np.array([-1, 1]), "0..9"),
            (np.array([0.5]), np.array([0]), "integers"),
            (np.array([np.nan]), np.array([0]), "finite"),
            (np.array([0]), np.array([np.inf]), "finite"),
            (np.array(["0"]), np.array([0]), "integer labels"),
            (np.array([True]), np.array([True]), "integer labels"),
        )
        for y_true, y_pred, message in invalid_cases:
            with self.subTest(message=message, true_shape=y_true.shape):
                with self.assertRaisesRegex(ValueError, message):
                    compute_classification_metrics(y_true, y_pred)

    def test_absolute_path_loading_from_another_working_directory(self):
        command = (
            "import importlib.util,sys; "
            "p=sys.argv[1]; s=importlib.util.spec_from_file_location('loaded_eval',p); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "r=m.compute_classification_metrics([0],[0]); "
            "assert r['accuracy'] == 1.0 and r['confusion_matrix'][0,0] == 1"
        )
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as other_cwd:
            subprocess.run(
                [sys.executable, "-B", "-c", command, str(MODULE_PATH)],
                cwd=other_cwd,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()
