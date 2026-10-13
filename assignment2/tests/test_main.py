"""Tests for the course entrypoint's integrated train-only default."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assignment2 import main


def _split():
    images = np.zeros((20, 784), dtype=np.uint8)
    for index, flat in enumerate(images):
        pixels = flat.reshape(28, 28)
        pixels[4 + index % 8 : 21 + index % 8, 5 + index % 7 : 7 + index % 7] = 255
        pixels[3 + index % 5 : 5 + index % 5, 5:22] = 180
    labels = np.arange(20, dtype=np.int64) % 10
    return SimpleNamespace(
        X_fit=images[:10],
        y_fit=labels[:10],
        X_validation=images[10:],
        y_validation=labels[10:],
        metadata={"split": "train_only_synthetic_validation_fixture"},
    )


class MainEntryTests(unittest.TestCase):
    def test_default_runs_integrated_validation_without_legacy_or_test_loader(self):
        output = io.StringIO()
        with (
            mock.patch.object(
                main.data_pipeline, "load_validation_data", return_value=_split()
            ) as load_validation,
            mock.patch.object(
                main.data_pipeline,
                "load_official_test",
                side_effect=AssertionError("default path must not load official test"),
            ) as load_test,
            mock.patch.object(
                main, "run_stage", side_effect=AssertionError("legacy stage was called")
            ),
            mock.patch.object(
                main,
                "run_all_stages",
                side_effect=AssertionError("legacy stage was called"),
            ),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main.main([]), 0)

        load_validation.assert_called_once_with(None)
        load_test.assert_not_called()
        result = json.loads(output.getvalue())[0]
        self.assertEqual(result["mode"], "integrated-final-model")
        self.assertEqual(result["model"]["model"], "BayesNetClassifier")
        self.assertEqual(len(result["model"]["feature_names"]), 12)
        self.assertEqual(len(result["metrics"]["confusion_matrix"]), 10)
        self.assertIn("fit_seconds", result)
        self.assertIn("predict_seconds", result)

    def test_legacy_six_suite_requires_explicit_legacy_route(self):
        with mock.patch.object(main, "run_stage", return_value={"stage": "validation"}) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["--legacy-six"]), 0)
        run.assert_called_once_with("validation", data_dir=None, output_dir=None)

        with mock.patch.object(main, "run_stage", return_value={"stage": "final-test"}) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["--stage", "final-test"]), 0)
        run.assert_called_once_with("final-test", data_dir=None, output_dir=None)


if __name__ == "__main__":
    unittest.main()
