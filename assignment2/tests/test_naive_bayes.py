import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "naive_bayes.py"
SPEC = importlib.util.spec_from_file_location("assignment2_naive_bayes", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

NaiveBayesClassifier = MODULE.NaiveBayesClassifier
CategoricalNaiveBayesClassifier = MODULE.CategoricalNaiveBayesClassifier


def make_bernoulli_toy():
    X = np.zeros((3, 784), dtype=np.uint8)
    X[0, 0] = 255
    X[1, 1] = 255
    X[2, 0:2] = 255
    y = np.array([0, 0, 1], dtype=np.int64)
    return X, y


class NaiveBayesClassifierTests(unittest.TestCase):
    def test_hand_computed_prior_likelihood_and_joint_log_score(self):
        X_train, y_train = make_bernoulli_toy()
        model = NaiveBayesClassifier(alpha=1.0)
        self.assertIs(model.fit(X_train, y_train), model)

        np.testing.assert_allclose(model.class_prior_[:3], [3 / 13, 2 / 13, 1 / 13])
        np.testing.assert_allclose(model.feature_prob_[0, :2], [0.5, 0.5])
        np.testing.assert_allclose(
            model.feature_background_prob_[0, :2], [0.5, 0.5]
        )
        self.assertAlmostEqual(model.feature_prob_[0, 2], 1 / 4)
        self.assertAlmostEqual(model.feature_background_prob_[0, 2], 3 / 4)
        self.assertAlmostEqual(model.feature_prob_[1, 2], 1 / 3)
        self.assertAlmostEqual(model.feature_background_prob_[1, 2], 2 / 3)
        np.testing.assert_allclose(model.feature_prob_[2], 0.5)
        np.testing.assert_allclose(model.feature_background_prob_[2], 0.5)

        sample = X_train[:1]
        scores = model._joint_log_likelihood(sample)[0]
        expected_class_0 = (
            math.log(3 / 13)
            + math.log(1 / 2)
            + math.log(1 / 2)
            + 782 * math.log(3 / 4)
        )
        expected_class_1 = (
            math.log(2 / 13)
            + math.log(2 / 3)
            + math.log(1 / 3)
            + 782 * math.log(2 / 3)
        )
        expected_unseen_class = math.log(1 / 13) + 784 * math.log(1 / 2)
        self.assertAlmostEqual(scores[0], expected_class_0, places=10)
        self.assertAlmostEqual(scores[1], expected_class_1, places=10)
        self.assertAlmostEqual(scores[2], expected_unseen_class, places=10)

    def test_absence_probability_contributes_to_scores(self):
        X_train, y_train = make_bernoulli_toy()
        model = NaiveBayesClassifier().fit(X_train, y_train)
        absent_pixel_sample = np.zeros((1, 784), dtype=np.uint8)
        present_pixel_sample = absent_pixel_sample.copy()
        present_pixel_sample[0, 2] = 255

        absent_scores = model._joint_log_likelihood(absent_pixel_sample)
        present_scores = model._joint_log_likelihood(present_pixel_sample)
        self.assertFalse(np.array_equal(absent_scores, present_scores))

    def test_probability_tables_and_posteriors_are_positive_and_normalized(self):
        X_train, y_train = make_bernoulli_toy()
        model = NaiveBayesClassifier().fit(X_train, y_train)
        conditional_sums = (
            model.feature_prob_ + model.feature_background_prob_
        )
        np.testing.assert_allclose(conditional_sums, 1.0)
        self.assertTrue(np.all(model.feature_prob_ > 0.0))
        self.assertTrue(np.all(model.feature_background_prob_ > 0.0))
        self.assertTrue(np.all(np.isfinite(model.class_log_prior_)))
        self.assertTrue(np.all(model.class_prior_ > 0.0))
        self.assertAlmostEqual(float(model.class_prior_.sum()), 1.0)

        probabilities = model.predict_proba(np.vstack((X_train, np.zeros((1, 784)))))
        self.assertEqual(probabilities.shape, (4, 10))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities > 0.0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_prediction_is_independent_of_batch_partition(self):
        X_train, y_train = make_bernoulli_toy()
        model = NaiveBayesClassifier().fit(X_train, y_train)
        X = np.vstack(
            (X_train, np.zeros((1, 784), dtype=np.uint8), np.full((1, 784), 255))
        )

        whole = model.predict(X)
        partitioned = np.concatenate(
            [model.predict(X[start:stop]) for start, stop in ((0, 1), (1, 3), (3, 5))]
        )
        np.testing.assert_array_equal(whole, partitioned)
        np.testing.assert_allclose(
            model.predict_proba(X),
            np.vstack([model.predict_proba(row[None, :]) for row in X]),
        )

    def test_ties_choose_lowest_class_and_empty_prediction_is_supported(self):
        X = np.zeros((10, 784), dtype=np.uint8)
        y = np.arange(10, dtype=np.int64)
        model = NaiveBayesClassifier().fit(X, y)

        np.testing.assert_array_equal(model.predict(X[:1]), [0])
        empty_predictions = model.predict(np.empty((0, 784), dtype=np.uint8))
        self.assertEqual(empty_predictions.shape, (0,))
        self.assertEqual(empty_predictions.dtype, np.dtype(np.int64))
        self.assertEqual(model.predict_proba(np.empty((0, 784))).shape, (0, 10))

    def test_784_feature_scores_remain_finite_for_extreme_observations(self):
        X_train = np.vstack(
            (
                np.zeros((1, 784), dtype=np.uint8),
                np.full((3, 784), 255, dtype=np.uint8),
            )
        )
        y_train = np.array([0, 1, 1, 1], dtype=np.int64)
        model = NaiveBayesClassifier().fit(X_train, y_train)
        X_extreme = np.full((2, 784), 255, dtype=np.uint8)

        scores = model._joint_log_likelihood(X_extreme)
        probabilities = model.predict_proba(X_extreme)
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities > 0.0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_unfitted_prediction_and_empty_fit_raise_clear_errors(self):
        model = NaiveBayesClassifier()
        with self.assertRaisesRegex(RuntimeError, "has not been fitted"):
            model.predict(np.empty((0, 784)))
        with self.assertRaisesRegex(ValueError, "at least one"):
            model.fit(np.empty((0, 784)), np.empty((0,), dtype=np.int64))

    def test_fit_and_predict_reject_invalid_inputs(self):
        model = NaiveBayesClassifier()
        valid_X = np.zeros((2, 784), dtype=np.uint8)
        valid_y = np.array([0, 1], dtype=np.int64)

        with self.assertRaisesRegex(ValueError, "shape"):
            model.fit(np.zeros((2, 783)), valid_y)
        with self.assertRaisesRegex(ValueError, "shape"):
            model.fit(np.zeros((2, 28, 28)), valid_y)
        with self.assertRaisesRegex(ValueError, "finite"):
            bad_X = valid_X.astype(np.float64)
            bad_X[0, 0] = np.nan
            model.fit(bad_X, valid_y)
        with self.assertRaisesRegex(ValueError, "0..255"):
            bad_X = valid_X.astype(np.int16)
            bad_X[0, 0] = 256
            model.fit(bad_X, valid_y)
        with self.assertRaisesRegex(ValueError, "shape"):
            model.fit(valid_X, np.array([[0], [1]]))
        with self.assertRaisesRegex(ValueError, "integers"):
            model.fit(valid_X, np.array([0.5, 1.0]))
        with self.assertRaisesRegex(ValueError, "0..9"):
            model.fit(valid_X, np.array([0, 10]))
        with self.assertRaises(TypeError):
            model.fit(np.full((2, 784), "1"), valid_y)

    def test_alpha_must_be_finite_and_positive(self):
        for alpha in (0, -1, np.nan, np.inf, -np.inf, True, "1"):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    NaiveBayesClassifier(alpha=alpha)

    def test_import_by_absolute_path_works_from_another_working_directory(self):
        command = (
            "import importlib.util,sys; "
            "p=sys.argv[1]; s=importlib.util.spec_from_file_location('loaded_nb',p); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert m.NaiveBayesClassifier().alpha == 1.0"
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


class CategoricalNaiveBayesClassifierTests(unittest.TestCase):
    def test_grayscale_bin_boundaries(self):
        values = np.array([0, 1, 63, 64, 159, 160, 255], dtype=np.uint8)
        X = np.zeros((2, 784), dtype=np.uint8)
        X[0, :7] = values
        X[1, 0] = 64
        y = np.array([0, 1], dtype=np.int64)
        model = CategoricalNaiveBayesClassifier().fit(X, y)

        expected_states = np.array([0, 1, 1, 2, 2, 3, 3])
        for feature, state in enumerate(expected_states):
            self.assertEqual(model.feature_state_count_[0, feature, state], 1)
            self.assertEqual(model.feature_state_count_[0, feature].sum(), 1)

    def test_hand_computed_categorical_conditional_and_joint_log_score(self):
        X_train = np.zeros((2, 784), dtype=np.uint8)
        X_train[0, :7] = np.array([0, 1, 63, 64, 159, 160, 255], dtype=np.uint8)
        X_train[1, 0] = 64
        y_train = np.array([0, 1], dtype=np.int64)
        model = CategoricalNaiveBayesClassifier().fit(X_train, y_train)

        self.assertAlmostEqual(model.feature_prob_[0, 0, 0], 2 / 5)
        self.assertAlmostEqual(model.feature_prob_[0, 1, 0], 1 / 5)
        np.testing.assert_allclose(
            model.feature_prob_[0, 1, :], [1 / 5, 2 / 5, 1 / 5, 1 / 5]
        )
        np.testing.assert_allclose(model.feature_prob_[0, 7, :], [2 / 5, 1 / 5, 1 / 5, 1 / 5])

        scores = model._joint_log_likelihood(np.zeros((1, 784), dtype=np.uint8))[0]
        expected = (
            math.log(1 / 6)
            + math.log(2 / 5)
            + 6 * math.log(1 / 5)
            + 777 * math.log(2 / 5)
        )
        self.assertAlmostEqual(scores[0], expected, places=10)

    def test_probability_tables_are_positive_and_normalized(self):
        X_train = np.zeros((2, 784), dtype=np.uint8)
        X_train[1] = 255
        y_train = np.array([0, 1], dtype=np.int64)
        model = CategoricalNaiveBayesClassifier().fit(X_train, y_train)

        self.assertTrue(np.all(model.feature_prob_ > 0.0))
        np.testing.assert_allclose(model.feature_prob_.sum(axis=2), 1.0)
        probabilities = model.predict_proba(np.vstack((X_train, X_train[:1])))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities > 0.0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_extreme_784_feature_scores_remain_finite_and_positive(self):
        X_train = np.vstack(
            (
                np.zeros((1, 784), dtype=np.uint8),
                np.full((3, 784), 255, dtype=np.uint8),
            )
        )
        y_train = np.array([0, 1, 1, 1], dtype=np.int64)
        model = CategoricalNaiveBayesClassifier().fit(X_train, y_train)
        X_extreme = np.full((1, 784), 255, dtype=np.uint8)

        self.assertTrue(np.all(np.isfinite(model._joint_log_likelihood(X_extreme))))
        probabilities = model.predict_proba(X_extreme)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities > 0.0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_prediction_is_independent_of_batch_partition(self):
        X_train = np.zeros((2, 784), dtype=np.uint8)
        X_train[1] = 255
        y_train = np.array([0, 1], dtype=np.int64)
        model = CategoricalNaiveBayesClassifier().fit(X_train, y_train)
        X = np.vstack((X_train, np.full((1, 784), 64, dtype=np.uint8)))

        whole = model.predict(X)
        partitioned = np.concatenate(
            [model.predict(X[start:stop]) for start, stop in ((0, 1), (1, 3))]
        )
        np.testing.assert_array_equal(whole, partitioned)
        np.testing.assert_allclose(
            model.predict_proba(X),
            np.vstack([model.predict_proba(row[None, :]) for row in X]),
        )


if __name__ == "__main__":
    unittest.main()
