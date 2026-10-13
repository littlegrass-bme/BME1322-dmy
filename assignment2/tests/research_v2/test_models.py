"""Contract tests for the isolated V2 NB and fixed SmallBN models."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np


# Run correctly when unittest is launched from an unrelated TEMP directory.
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from assignment2.research_v2.models import (  # noqa: E402
    BernoulliNB,
    CategoricalNB,
    SmallBN,
    V2_FEATURE_CARDINALITIES,
    V2_FEATURE_NAMES,
)


class DiscreteModelTests(unittest.TestCase):
    def test_registered_structure_sizes_and_edges(self):
        base = SmallBN()
        optional = SmallBN(include_gq_edge=True)
        naive_bayes = CategoricalNB()

        self.assertEqual(base.node_names_, ("Y",) + V2_FEATURE_NAMES)
        self.assertEqual(len(base.edges_), 14)
        self.assertIn(("C", "E"), base.edges_)
        self.assertIn(("H", "J"), base.edges_)
        self.assertNotIn(("G", "Q"), base.edges_)
        self.assertEqual((base.cpt_cell_count_, base.cpt_free_parameter_count_), (840, 649))
        self.assertEqual((optional.cpt_cell_count_, optional.cpt_free_parameter_count_), (1040, 809))
        self.assertIn(("G", "Q"), optional.edges_)
        self.assertEqual(len(optional.edges_), 15)
        self.assertEqual(len(naive_bayes.edges_), 12)
        self.assertEqual(
            (naive_bayes.cpt_cell_count_, naive_bayes.cpt_free_parameter_count_),
            (530, 409),
        )
        self.assertEqual(V2_FEATURE_CARDINALITIES, (4, 4, 4, 4, 4, 4, 5, 4, 5, 4, 5, 5))
        json.dumps(base.metadata)

    def test_structure_and_sizes_follow_explicit_subsets(self):
        names = ("G", "Q")
        base = SmallBN(feature_names=names)
        optional = SmallBN(feature_names=names, include_gq_edge=True)
        nb = CategoricalNB(feature_names=names)
        x = np.array([[0, 0], [1, 2], [4, 3], [2, 1]], dtype=np.uint8)
        y = np.array([0, 0, 1, 1])

        self.assertEqual((base.cpt_cell_count_, base.cpt_free_parameter_count_), (110, 89))
        self.assertEqual((optional.cpt_cell_count_, optional.cpt_free_parameter_count_), (310, 249))
        self.assertEqual(optional.feature_edges_, (("G", "Q"),))
        self.assertEqual(nb.feature_edges_, ())
        for model in (base, optional, nb):
            model.fit(x, y)
            self.assertEqual(model.predict(x).shape, (4,))

    def test_registered_feature_subsets_preserve_cards_and_only_complete_edges(self):
        paired = SmallBN(feature_names=("E", "C", "J", "H"))
        self.assertEqual(paired.feature_edges_, (("C", "E"), ("H", "J")))
        self.assertEqual(paired.feature_cardinalities_, (5, 4, 4, 5))

        cards = dict(zip(V2_FEATURE_NAMES, V2_FEATURE_CARDINALITIES))
        for subset in (("C",), ("E",), ("H",), ("J",), ("G",), ("Q",)):
            with self.subTest(subset=subset):
                model = SmallBN(feature_names=subset)
                self.assertEqual(model.feature_edges_, ())
                self.assertEqual(model.feature_cardinalities_, tuple(cards[name] for name in subset))

        with self.assertRaises(ValueError):
            SmallBN(feature_names=("G",), cardinalities=(4,))
        with self.assertRaises(ValueError):
            CategoricalNB(feature_names=("unregistered",), cardinalities=(3,))

    def test_smoothing_and_cpt_rows_for_unseen_contexts(self):
        model = SmallBN(feature_names=("C", "E"))
        x = np.array([[0, 1], [0, 2], [1, 3]], dtype=np.uint8)
        y = np.array([0, 0, 0], dtype=np.uint8)
        model.fit(x, y)

        # P(C=0 | Y=0)=(2+1)/(3+4), and
        # P(E=1 | Y=0,C=0)=(1+1)/(2+5).
        self.assertAlmostEqual(model.cpt_probabilities_[0][0, 0], 3 / 7)
        self.assertAlmostEqual(model.cpt_probabilities_[1][0, 0, 1], 2 / 7)
        for table in model.cpt_probabilities_:
            np.testing.assert_allclose(table.sum(axis=-1), 1.0, rtol=0, atol=1e-14)
        self.assertTrue(np.all(model.cpt_probabilities_[1][1] > 0.0))
        self.assertTrue(np.all(model.class_prior_ > 0.0))
        self.assertAlmostEqual(model.class_prior_.sum(), 1.0)

    def test_joint_scores_posteriors_and_accuracy_api(self):
        names = ("A", "G", "Q")
        x = np.array(
            [[0, 0, 0], [0, 1, 1], [1, 3, 4], [1, 4, 3]],
            dtype=np.uint8,
        )
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        model = SmallBN(feature_names=names, include_gq_edge=True).fit(x, y)
        scores = model.joint_log_likelihood(x)
        log_posteriors = model.predict_log_proba(x)
        probabilities = model.predict_proba(x)

        self.assertEqual(scores.shape, (4, 10))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(np.isfinite(log_posteriors)))
        np.testing.assert_allclose(np.exp(log_posteriors), probabilities)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(model.predict(x), np.argmax(scores, axis=1))
        self.assertEqual(model.score(x, y), float(np.mean(model.predict(x) == y)))
        self.assertEqual(model.predict(np.empty((0, 3), dtype=np.uint8)).shape, (0,))
        self.assertEqual(model.predict_proba(np.empty((0, 3), dtype=np.uint8)).shape, (0, 10))

    def test_exact_score_ties_choose_lowest_class(self):
        model = CategoricalNB(feature_names=("A",)).fit(
            np.array([[0], [0]], dtype=np.uint8), np.array([0, 1])
        )
        self.assertEqual(model.predict(np.array([[2]], dtype=np.uint8))[0], 0)

    def test_input_and_fixed_alpha_validation(self):
        with self.assertRaises(ValueError):
            SmallBN(alpha=0.5)
        with self.assertRaises(ValueError):
            SmallBN(cardinalities=(4,) * 11)
        with self.assertRaises(ValueError):
            SmallBN(feature_names=("G", "G"))
        with self.assertRaises(ValueError):
            CategoricalNB(feature_names=("new",))
        model = CategoricalNB(feature_names=("G",))
        with self.assertRaises(ValueError):
            model.fit(np.array([[0], [1]], dtype=np.uint8), np.array([0, 10]))
        with self.assertRaises(ValueError):
            model.fit(np.array([[0], [5]], dtype=np.uint8), np.array([0, 1]))
        with self.assertRaises(ValueError):
            model.fit(np.empty((0, 1), dtype=np.uint8), np.empty((0,), dtype=np.int64))

    def test_nonfinite_fractional_and_out_of_range_inputs_are_rejected(self):
        model = CategoricalNB(feature_names=("G",))
        for values, labels in (
            (np.array([[np.nan]]), np.array([0])),
            (np.array([[0.5]]), np.array([0])),
            (np.array([[5]]), np.array([0])),
            (np.array([[0]]), np.array([0.5])),
            (np.array([[0]]), np.array([np.nan])),
        ):
            with self.subTest(values=values, labels=labels), self.assertRaises(ValueError):
                model.fit(values, labels)


class BernoulliPixelModelTests(unittest.TestCase):
    def test_pixel_threshold_and_laplace_probabilities(self):
        x = np.array(
            [
                [[128, 129]],
                [[128, 128]],
                [[129, 128]],
                [[128, 128]],
            ],
            dtype=np.uint8,
        )
        y = np.array([0, 0, 1, 1])
        model = BernoulliNB().fit(x, y)

        # The threshold is strict: 128 is background and 129 is foreground.
        self.assertAlmostEqual(model.feature_prob_[0, 0], 1 / 4)
        self.assertAlmostEqual(model.feature_prob_[0, 1], 2 / 4)
        np.testing.assert_allclose(model.feature_prob_ + model.feature_background_prob_, 1.0)
        self.assertEqual(model.metadata["sample_shape"], [1, 2])
        self.assertEqual(model.metadata["threshold"], 128)

    def test_high_dimensional_log_scores_are_finite_and_normalized(self):
        x = np.zeros((4, 784), dtype=np.uint8)
        y = np.array([0, 0, 1, 1])
        model = BernoulliNB().fit(x, y)
        scores = model.joint_log_likelihood(x)
        probabilities = model.predict_proba(x)
        self.assertEqual(scores.shape, (4, 10))
        self.assertTrue(np.all(np.isfinite(scores)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertEqual(model.predict(x)[0], 0)
        self.assertEqual(model.predict(np.empty((0, 784), dtype=np.uint8)).shape, (0,))

    def test_invalid_threshold_and_pixels_are_rejected(self):
        with self.assertRaises(ValueError):
            BernoulliNB(threshold=127)
        model = BernoulliNB()
        with self.assertRaises(ValueError):
            model.fit(np.array([[0, 256]], dtype=np.uint16), np.array([0]))
        with self.assertRaises(ValueError):
            model.fit(np.array([1, 2, 3], dtype=np.uint8), np.array([0]))


if __name__ == "__main__":
    unittest.main()
