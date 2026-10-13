"""Exact factor-decomposition tests for the frozen Bayesian network."""

import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


ASSIGNMENT2_DIR = Path(__file__).resolve().parents[1]
if str(ASSIGNMENT2_DIR) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT2_DIR))

import bayes_net as BAYES_NET


EXPLANATION_PATH = ASSIGNMENT2_DIR / "explanation.py"
SPEC = importlib.util.spec_from_file_location(
    "assignment2_explanation_test", EXPLANATION_PATH
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


FEATURE_NAMES = BAYES_NET.FEATURE_NAMES
FEATURE_CARDINALITIES = BAYES_NET.FEATURE_CARDINALITIES
FEATURE_PARENT_MAP = BAYES_NET.FEATURE_PARENT_MAP
FEATURES = np.array(
    [0, 1, 2, 3, 1, 2, 4, 3, 4, 2],
    dtype=np.uint8,
)


def fit_public_model():
    """Fit the public classifier from a small fixed discrete feature table."""
    training_features = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 2, 1, 1, 2, 1, 1, 1],
            [1, 2, 2, 3, 2, 2, 3, 2, 3, 2],
            [2, 3, 1, 1, 3, 1, 0, 2, 2, 0],
            [2, 2, 3, 0, 0, 3, 3, 1, 4, 3],
            [3, 0, 2, 2, 2, 0, 1, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    labels = np.array([0, 0, 1, 1, 1, 2], dtype=np.int64)
    model = BAYES_NET.LegacyBayesNetClassifier()
    raw_images = np.zeros((len(labels), 784), dtype=np.uint8)
    with mock.patch.object(
        BAYES_NET, "extract_features", return_value=training_features
    ):
        model.fit(raw_images, labels)
    return model


class FixedCPTModel:
    """Small deterministic CPT fixture with hand-set log-probability rows."""

    def __init__(self, equal_classes=False):
        self.cardinalities = FEATURE_CARDINALITIES
        self.parent_map = FEATURE_PARENT_MAP
        self.classes_ = np.arange(10, dtype=np.int64)
        self._is_fitted = True
        if equal_classes:
            class_probabilities = np.full(10, 0.1, dtype=np.float64)
        else:
            class_probabilities = np.array([0.6, 0.3] + [0.0125] * 8)
        self.class_log_prior_ = np.log(class_probabilities)

        tables = []
        for index, cardinality in enumerate(FEATURE_CARDINALITIES):
            parent = FEATURE_PARENT_MAP[index]
            shape = (
                (10, cardinality)
                if parent is None
                else (10, FEATURE_CARDINALITIES[parent], cardinality)
            )
            probabilities = np.full(shape, 1.0 / cardinality, dtype=np.float64)
            tables.append(probabilities)

        if not equal_classes:
            # At F_A=0: P(A=0|Y=0)=1/2 and P(A=0|Y=1)=1/4.
            tables[0][0] = (0.5, 1 / 6, 1 / 6, 1 / 6)
            tables[0][1] = (0.25, 0.25, 0.25, 0.25)

            # The E lookup must use the observed parent C=3 and E=4.
            tables[8][0, 3] = (0.125, 0.125, 0.125, 0.125, 0.5)
            tables[8][1, 3] = (0.1875, 0.1875, 0.1875, 0.1875, 0.25)

            # The J lookup must use the observed parent H=4 and J=2.
            tables[9][0, 4] = (0.25, 0.25, 0.25, 0.25)
            tables[9][1, 4] = (1 / 6, 1 / 6, 0.5, 1 / 6)

        self.cpt_log_probabilities_ = tuple(np.log(table) for table in tables)

    def score(self, features):
        features = np.asarray(features)
        scores = np.broadcast_to(
            self.class_log_prior_, (features.shape[0], 10)
        ).copy()
        class_indices = np.arange(10, dtype=np.int64)[None, :]
        for index, parent in enumerate(self.parent_map):
            state = features[:, index, None]
            table = self.cpt_log_probabilities_[index]
            if parent is None:
                scores += table[:, features[:, index]].T
            else:
                context = features[:, parent, None]
                scores += table[class_indices, context, state]
        return scores


class FixedPublicModel:
    """Public-classifier metadata view around the deterministic CPT fixture."""

    def __init__(self, equal_classes=False):
        self._is_fitted = True
        self.feature_names_ = FEATURE_NAMES
        self.feature_cardinalities_ = FEATURE_CARDINALITIES
        self.feature_parent_map_ = FEATURE_PARENT_MAP
        self.classes_ = np.arange(10, dtype=np.int64)
        self.cpt_model_ = FixedCPTModel(equal_classes=equal_classes)
        self.class_log_prior_ = self.cpt_model_.class_log_prior_.copy()


class ExplanationTests(unittest.TestCase):
    def test_hand_computed_prior_and_feature_factors_include_e_and_j_contexts(self):
        model = FixedPublicModel()
        result = MODULE.explain_bn_features(model, FEATURES)

        expected_factor_contributions = np.zeros(10, dtype=np.float64)
        expected_factor_contributions[0] = math.log(2.0)
        expected_factor_contributions[8] = math.log(2.0)
        expected_factor_contributions[9] = -math.log(2.0)
        expected_margin = 2.0 * math.log(2.0)

        self.assertEqual(result["top1"], 0)
        self.assertEqual(result["top2"], 1)
        self.assertAlmostEqual(result["prior_contribution"], math.log(2.0), places=14)
        np.testing.assert_allclose(
            result["factor_contributions"],
            expected_factor_contributions,
            rtol=0.0,
            atol=1e-14,
        )
        self.assertAlmostEqual(result["score_margin"], expected_margin, places=14)
        self.assertAlmostEqual(result["decomposition_sum"], expected_margin, places=14)
        self.assertEqual(result["parent_states"], (None,) * 8 + (3, 4))

    def test_real_public_classifier_decomposition_matches_score_and_map_order(self):
        model = fit_public_model()
        result = MODULE.explain_bn_features(model, FEATURES)
        scores = model.cpt_model_.score(FEATURES[None, :])[0]
        order = np.argsort(-scores, kind="stable")

        self.assertEqual(result["top1"], int(order[0]))
        self.assertEqual(result["top1"], int(np.argmax(scores)))
        self.assertEqual(result["top2"], int(order[1]))
        self.assertAlmostEqual(
            result["score_margin"], scores[order[0]] - scores[order[1]], places=14
        )
        self.assertAlmostEqual(
            result["decomposition_sum"], result["score_margin"], delta=1e-12
        )
        self.assertEqual(result["names"], FEATURE_NAMES)
        self.assertEqual(result["features"].dtype, np.dtype(np.uint8))
        self.assertEqual(result["features"].shape, (10,))
        self.assertEqual(result["factor_contributions"].dtype, np.dtype(np.float64))
        self.assertEqual(result["factor_contributions"].shape, (10,))

    def test_unseen_e_and_j_contexts_remain_finite(self):
        model = fit_public_model()
        self.assertEqual(int(model.cpt_model_.context_counts_[8][:, 3].sum()), 0)
        self.assertEqual(int(model.cpt_model_.context_counts_[9][:, 4].sum()), 0)

        result = MODULE.explain_bn_features(model, FEATURES)

        self.assertTrue(np.isfinite(result["prior_contribution"]))
        self.assertTrue(np.all(np.isfinite(result["factor_contributions"])))
        self.assertTrue(np.isfinite(result["score_margin"]))
        self.assertTrue(np.isfinite(result["decomposition_sum"]))

    def test_exact_score_ties_choose_the_two_lowest_class_ids(self):
        result = MODULE.explain_bn_features(FixedPublicModel(equal_classes=True), FEATURES)

        self.assertEqual(result["top1"], 0)
        self.assertEqual(result["top2"], 1)
        self.assertAlmostEqual(result["score_margin"], 0.0, places=14)

    def test_input_and_fitted_tables_are_not_mutated_and_result_owns_copy(self):
        model = fit_public_model()
        input_features = FEATURES.astype(np.int16)
        input_snapshot = input_features.copy()
        prior_snapshot = model.cpt_model_.class_log_prior_.copy()
        table_snapshots = tuple(
            table.copy() for table in model.cpt_model_.cpt_log_probabilities_
        )

        result = MODULE.explain_bn_features(model, input_features)

        np.testing.assert_array_equal(input_features, input_snapshot)
        np.testing.assert_array_equal(model.cpt_model_.class_log_prior_, prior_snapshot)
        for actual, expected in zip(
            model.cpt_model_.cpt_log_probabilities_, table_snapshots
        ):
            np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.shares_memory(result["features"], input_features))
        result["features"][0] = 3
        np.testing.assert_array_equal(input_features, input_snapshot)

    def test_invalid_feature_vectors_are_rejected(self):
        model = fit_public_model()
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(model, FEATURES[:9])
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(model, FEATURES.astype(np.float64))
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(model, FEATURES.astype(bool))

        too_large_aspect = FEATURES.copy()
        too_large_aspect[0] = FEATURE_CARDINALITIES[0]
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(model, too_large_aspect)

        too_large_endpoint = FEATURES.copy()
        too_large_endpoint[8] = FEATURE_CARDINALITIES[8]
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(model, too_large_endpoint)

    def test_unfitted_or_non_bn_models_are_rejected(self):
        with self.assertRaises(RuntimeError):
            MODULE.explain_bn_features(BAYES_NET.LegacyBayesNetClassifier(), FEATURES)

        diagnostic_model = FixedPublicModel()
        diagnostic_model.feature_parent_map_ = (None,) * 10
        with self.assertRaises(ValueError):
            MODULE.explain_bn_features(diagnostic_model, FEATURES)

    def test_import_by_absolute_path_is_cwd_independent_and_has_no_file_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            import_script = (
                "import importlib.util, pathlib, sys; "
                f"module_dir = pathlib.Path({str(ASSIGNMENT2_DIR)!r}); "
                "sys.path.insert(0, str(module_dir)); "
                "spec = importlib.util.spec_from_file_location("
                "'explanation_cwd_probe', module_dir / 'explanation.py'); "
                "module = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(module); "
                "assert callable(module.explain_bn_features); "
                "assert list(pathlib.Path.cwd().iterdir()) == []"
            )
            completed = subprocess.run(
                [sys.executable, "-B", "-c", import_script],
                cwd=temporary_directory,
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(list(Path(temporary_directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
