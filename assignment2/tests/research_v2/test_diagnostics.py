"""Focused synthetic tests for post-run aggregate diagnostics."""
from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from assignment2.bayes_net import LegacyBayesNetClassifier
from assignment2 import ui as ui_module
from assignment2.research_v2.reporting import diagnostics


class _PredictOnly:
    def __init__(self, expected_columns: int | None = None) -> None:
        self.calls = 0
        self.fit_calls = 0
        self.expected_columns = expected_columns

    def predict(self, X: object) -> np.ndarray:
        self.calls += 1
        values = np.asarray(X)
        if self.expected_columns is not None and (values.ndim != 2 or values.shape[1] != self.expected_columns):
            raise AssertionError(f"predict expected {self.expected_columns} columns, got {values.shape}")
        return np.zeros(len(values), dtype=np.int64)

    def fit(self, *_args: object, **_kwargs: object) -> None:
        self.fit_calls += 1
        raise AssertionError("warm benchmark must not fit a model")


class DiagnosticsTests(unittest.TestCase):
    def test_metrics_keep_fixed_ten_classes_and_mark_absent_macro_na(self) -> None:
        summary = diagnostics.metric_summary(np.array([1, 1]), np.array([1, 2]))
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["confusion_orientation"], "true rows, predicted columns")
        self.assertEqual(len(summary["confusion_matrix"]), 10)
        self.assertIsNone(summary["macro_f1"])
        self.assertEqual(summary["per_class"][1]["support"], 2)
        self.assertEqual(summary["per_class"][0]["support"], 0)

    def test_paired_transitions_are_aggregate_only_and_exact(self) -> None:
        truth = np.array([1, 2, 3, 4, 5])
        base = np.array([9, 2, 3, 8, 5])
        candidate = np.array([1, 9, 8, 4, 5])
        out = diagnostics.paired_correctness_transitions(truth, base, candidate)
        self.assertEqual(out["error_to_correct"], 2)
        self.assertEqual(out["correct_to_error"], 2)
        self.assertEqual(out["net_correct_change"], 0)
        self.assertEqual(out["by_true_class"]["1"]["error_to_correct"], 1)
        self.assertNotIn("sample_ids", out)

    def test_state_zero_is_counted_as_unmeasurable_by_class(self) -> None:
        out = diagnostics.state_distribution(
            np.array([0, 0, 1, 1]), np.array([0, 2, 0, 4]), valid_states=(1, 2, 3, 4)
        )
        self.assertEqual(out["unmeasurable_state_0"], 2)
        self.assertEqual(out["measurable_nonzero"], 2)
        self.assertEqual(out["by_true_class"]["0"]["state_counts"]["0"], 1)
        self.assertEqual(out["by_true_class"]["1"]["state_counts"]["4"], 1)
        hole_proxy = diagnostics.state_distribution(
            np.array([0, 1]), np.array([0, 2]), valid_states=(1, 2, 3, 4),
            zero_is_unmeasurable=False,
        )
        self.assertEqual(hole_proxy["valid_zero_state"], 1)
        self.assertNotIn("unmeasurable_state_0", hole_proxy)

    def test_unassigned_loader_filters_role_and_queue_before_decode(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            (root / "ui_records").mkdir()
            (root / "ui_pending").mkdir()
            pixels = np.zeros((28, 28), dtype=np.uint8)
            pixels[6:22, 12:16] = 200
            digest = hashlib.sha256(pixels.tobytes(order="C")).hexdigest()
            Image.fromarray(pixels).save(root / "images" / f"{digest}.png")
            queued = "b" * 64  # deliberately has no image file
            validation = "c" * 64  # deliberately has no image file
            (root / "ui_records" / "validation.json").write_text(json.dumps({
                "sample_hash": validation, "role": "validation",
                "label_source": "user", "true_label": 3,
            }), encoding="utf-8")
            (root / "ui_pending" / "B1.queue.json").write_text(json.dumps({
                "samples": [{"sample_hash": queued}],
            }), encoding="utf-8")
            with (root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("sample_id", "image_path", "label", "created_utc"))
                writer.writeheader()
                writer.writerow({"sample_id": digest, "image_path": f"images/{digest}.png", "label": 4, "created_utc": "2026-01-01T00:00:00Z"})
                writer.writerow({"sample_id": queued, "image_path": f"images/{queued}.png", "label": 5, "created_utc": "2026-01-01T00:00:00Z"})
                writer.writerow({"sample_id": validation, "image_path": f"images/{validation}.png", "label": 3, "created_utc": "2026-01-01T00:00:00Z"})
            X, y, provenance = diagnostics._load_unassigned_diagnostic(root)
            self.assertEqual(X.shape, (1, 784))
            self.assertEqual(y.tolist(), [4])
            self.assertEqual(provenance["count"], 1)
            self.assertNotIn(digest, json.dumps(provenance))
            self.assertNotIn("labels", provenance)

    def test_warm_benchmark_scores_all_models_without_fitting(self) -> None:
        legacy = {name: _PredictOnly(784) for name in ("P-B", "P-C", "BN")}
        v2 = {f"{row}__{arch}": _PredictOnly()
              for row in diagnostics.ROWS for arch in diagnostics.ARCHITECTURES}
        output = diagnostics.benchmark_inference_stages(
            np.zeros((1, 784), dtype=np.uint8), {"legacy": legacy, "v2": v2},
            cut=0.20, repeats=1,
        )
        self.assertEqual(output["sample_count"], 1)
        self.assertEqual(output["repeats"], 1)
        self.assertEqual(len(output["single_sample_stages"]), 9)
        self.assertIn("V2_UI_feature_adapter", output["single_sample_stages"])
        self.assertIn("legacy_BN_raw_predict_including_extract", output["single_sample_stages"])
        self.assertTrue(all(model.calls > 0 and model.fit_calls == 0 for model in [*legacy.values(), *v2.values()]))
        self.assertIn("model load", output["excludes"])

    def test_real_legacy_bayes_net_predict_receives_raw_784_pixels(self) -> None:
        X = np.zeros((4, 784), dtype=np.uint8)
        X[0, 4 * 28 + 13:23 * 28 + 15] = 255
        X[1, 4 * 28 + 5:7 * 28 + 23] = 255
        X[1, 21 * 28 + 5:23 * 28 + 23] = 255
        X[2, 5 * 28 + 8:22 * 28 + 20] = 180
        X[3, 7 * 28 + 3:20 * 28 + 24] = 220
        y = np.array([0, 1, 0, 1], dtype=np.int64)
        bn = LegacyBayesNetClassifier(alpha=1.0).fit(X, y)
        direct_prediction = bn.predict(X[:1])
        direct_posterior = bn.predict_proba(X[:1])
        ui_label, ui_posterior = ui_module.predict_one(bn, X[:1])
        self.assertEqual(ui_label, int(direct_prediction[0]))
        np.testing.assert_array_equal(ui_posterior, direct_posterior[0])
        legacy = {"P-B": _PredictOnly(784), "P-C": _PredictOnly(784), "BN": bn}
        v2 = {f"{row}__{arch}": _PredictOnly()
              for row in diagnostics.ROWS for arch in diagnostics.ARCHITECTURES}
        result = diagnostics._predict_manual({"legacy": legacy, "v2": v2}, X[:2], y[:2], 0.20)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["metrics"]["legacy_BN"]["n"], 2)
        ui_rows = ui_module._feature_rows_from_raw(X[:1], 0.20)
        self.assertEqual(set(ui_rows), set(diagnostics.ROWS))
        self.assertTrue(all(values.shape[0] == 1 for values in ui_rows.values()))


if __name__ == "__main__":
    unittest.main()
