"""Tests for fixed T6 figure data, provenance checks, and headless outputs."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assignment2 import visualizations


class FrozenVisualizationDataTests(unittest.TestCase):
    def test_dag_has_only_the_frozen_two_feature_edges(self):
        graph = visualizations.validate_frozen_dag()
        self.assertEqual(len(graph["node_names"]), 11)
        self.assertEqual(len(graph["edges"]), 12)
        feature_edges = [edge for edge in graph["edges"] if edge[0] != "Y"]
        self.assertEqual(feature_edges, [["C", "E"], ["H", "J"]])
        with self.assertRaises(visualizations.VisualizationInputError):
            visualizations.validate_frozen_dag(
                edges=tuple(visualizations.BN_DAG_EDGES) + (("A", "K"),)
            )

    def test_feature_state_counts_and_class_conditionals(self):
        features = np.zeros((5, 10), dtype=np.uint8)
        features[:, 0] = np.asarray([0, 1, 1, 2, 2], dtype=np.uint8)
        features[:, 6] = np.asarray([0, 1, 2, 3, 4], dtype=np.uint8)
        labels = np.asarray([0, 0, 1, 1, 1], dtype=np.int64)
        stats = visualizations.feature_distribution_statistics(features, labels)
        self.assertEqual(stats["class_counts"], [2, 3, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(stats["state_counts"][0][0], [1, 1, 0, 0])
        self.assertEqual(stats["state_counts"][0][1], [0, 1, 2, 0])
        self.assertEqual(stats["state_counts"][6][1], [0, 0, 1, 1, 1])
        np.testing.assert_allclose(
            stats["conditional_probabilities"][0][0], [0.5, 0.5, 0.0, 0.0]
        )
        self.assertEqual(stats["conditional_probabilities"][0][2], [0.0] * 4)
        for feature_index, cardinality in enumerate(visualizations.FEATURE_CARDINALITIES):
            for class_id in range(2):
                self.assertEqual(
                    sum(stats["state_counts"][feature_index][class_id]),
                    stats["class_counts"][class_id],
                )
                self.assertAlmostEqual(
                    sum(stats["conditional_probabilities"][feature_index][class_id]),
                    1.0,
                )
                self.assertEqual(
                    len(stats["state_counts"][feature_index][class_id]), cardinality
                )

    def test_bernoulli_likelihood_uses_fixed_threshold_and_laplace_counts(self):
        images = np.zeros((2, 784), dtype=np.uint8)
        images[0, 0] = 129
        images[1, 1] = 255
        labels = np.asarray([0, 0], dtype=np.int64)
        result = visualizations.compute_bernoulli_likelihood(images, labels)
        self.assertEqual(result["threshold"], 128)
        self.assertEqual(result["alpha"], 1.0)
        self.assertEqual(result["class_counts"].tolist(), [2] + [0] * 9)
        self.assertEqual(int(result["foreground_counts"][0, 0]), 1)
        self.assertEqual(int(result["foreground_counts"][0, 1]), 1)
        self.assertAlmostEqual(result["probabilities"][0, 0], 0.5)
        self.assertAlmostEqual(result["probabilities"][0, 2], 0.25)
        self.assertAlmostEqual(result["probabilities"][1, 0], 0.5)

    def test_error_pair_selection_is_ranked_and_uses_first_index(self):
        truth = np.asarray([4, 4, 5, 6, 6, 7], dtype=np.int64)
        prediction = np.asarray([9, 9, 3, 5, 8, 1], dtype=np.int64)
        candidates, selected = visualizations.select_error_cases(truth, prediction)
        self.assertEqual(candidates[0], {"true_label": 4, "predicted_label": 9, "count": 2})
        self.assertEqual(
            selected,
            [
                {"true_label": 4, "predicted_label": 9, "count": 2, "official_test_index": 0},
                {"true_label": 5, "predicted_label": 3, "count": 1, "official_test_index": 2},
                {"true_label": 6, "predicted_label": 5, "count": 1, "official_test_index": 3},
            ],
        )

    def test_source_hashes_are_checked_against_run_config(self):
        expected = {
            name: visualizations.sha256_file(
                visualizations._source_path(PROJECT_ROOT, name)
            )
            for name in visualizations._SOURCE_FILES
        }
        config = {"source_sha256": expected, "run_identity": {"source_sha256": expected}}
        self.assertEqual(visualizations.verify_source_hashes(PROJECT_ROOT, config), expected)
        changed = dict(expected)
        changed["bayes_net.py"] = "0" * 64
        bad_config = {
            "source_sha256": changed,
            "run_identity": {"source_sha256": changed},
        }
        with self.assertRaisesRegex(visualizations.VisualizationInputError, "hash mismatch"):
            visualizations.verify_source_hashes(PROJECT_ROOT, bad_config)


class FigureOutputTests(unittest.TestCase):
    def test_all_fixed_figures_write_headless_pngs_from_toy_inputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir)
            matrices = {
                experiment_id: np.eye(10, dtype=np.int64) * 3
                for experiment_id in visualizations.EXPERIMENT_IDS
            }
            metrics = {
                experiment_id: {"accuracy": 1.0}
                for experiment_id in visualizations.EXPERIMENT_IDS
            }
            visualizations.plot_final_confusion_matrices(
                matrices, metrics, destination / "cm.png"
            )
            graph = visualizations.plot_frozen_dag(destination / "dag.png")
            stats = visualizations.feature_distribution_statistics(
                np.zeros((10, 10), dtype=np.uint8), np.arange(10, dtype=np.int64)
            )
            visualizations.plot_training_feature_distributions(
                stats, destination / "features.png"
            )
            train_images = np.zeros((10, 784), dtype=np.uint8)
            train_labels = np.arange(10, dtype=np.int64)
            likelihood = visualizations.compute_bernoulli_likelihood(
                train_images, train_labels
            )
            visualizations.plot_bernoulli_likelihood(
                likelihood, destination / "likelihood.png"
            )
            case_images = np.zeros((6, 784), dtype=np.uint8)
            case_images[0, 100:120] = 255
            selected = [
                {"true_label": 1, "predicted_label": 2, "official_test_index": 0},
                {"true_label": 3, "predicted_label": 4, "official_test_index": 1},
                {"true_label": 5, "predicted_label": 6, "official_test_index": 2},
            ]
            evidence = [
                {
                    "all_model_predictions": {name: i for i, name in enumerate(visualizations.EXPERIMENT_IDS)},
                    "feature_vector": {name: i % card for i, (name, card) in enumerate(zip(visualizations.FEATURE_NAMES, visualizations.FEATURE_CARDINALITIES))},
                }
                for _ in selected
            ]
            visualizations.plot_error_cases(
                case_images, selected, evidence, destination / "errors.png"
            )
            self.assertEqual(len(graph["edges"]), 12)
            for name in ("cm.png", "dag.png", "features.png", "likelihood.png", "errors.png"):
                payload = (destination / name).read_bytes()
                self.assertTrue(payload.startswith(b"\x89PNG\r\n\x1a\n"), name)
                self.assertGreater(len(payload), 5000, name)

    def test_relative_paths_resolve_from_project_not_cwd(self):
        resolved = visualizations._resolve_path(
            "custom/runs", visualizations.DEFAULT_RUNS_DIR, PROJECT_ROOT
        )
        self.assertEqual(resolved, (PROJECT_ROOT / "custom" / "runs").resolve())

    def test_cli_help_works_from_an_unrelated_working_directory(self):
        script = Path(visualizations.__file__).resolve()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [sys.executable, "-B", str(script), "--help"],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--runs-dir", result.stdout)
        self.assertIn("--data-dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
