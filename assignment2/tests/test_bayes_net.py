"""Contract and oracle tests for the fixed Bayesian network implementation."""

import hashlib
import importlib.util
import inspect
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "bayes_net.py"
SPEC = importlib.util.spec_from_file_location("assignment2_bayes_net_t4", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

# These historical contract/oracle tests target the frozen ten-feature model.
BayesNetClassifier = MODULE.LegacyBayesNetClassifier
DiscreteCPTModel = MODULE._DiscreteCPTModel
FEATURE_NAMES = MODULE.FEATURE_NAMES
FEATURE_CARDINALITIES = MODULE.FEATURE_CARDINALITIES


def make_hand_features():
    features = np.array(
        [
            [0, 1, 2, 3, 1, 0, 2, 0, 1, 2],
            [1, 1, 2, 0, 1, 1, 2, 1, 2, 3],
            [2, 2, 0, 1, 3, 0, 0, 2, 0, 1],
        ],
        dtype=np.uint8,
    )
    labels = np.array([0, 0, 1], dtype=np.int64)
    return features, labels


class BayesianNetworkTests(unittest.TestCase):
    def test_protocol_signature_and_feature_extractor_flow(self):
        self.assertEqual(
            list(inspect.signature(BayesNetClassifier.__init__).parameters),
            ["self", "alpha"],
        )
        self.assertEqual(
            inspect.signature(BayesNetClassifier.__init__).parameters["alpha"].default,
            1.0,
        )
        self.assertEqual(
            list(inspect.signature(BayesNetClassifier.fit).parameters),
            ["self", "X", "y"],
        )
        self.assertEqual(
            list(inspect.signature(BayesNetClassifier.predict).parameters),
            ["self", "X"],
        )

        images = np.zeros((2, 784), dtype=np.uint8)
        labels = np.array([0, 1], dtype=np.int64)
        real_extractor = MODULE.extract_features
        with mock.patch.object(
            MODULE, "extract_features", wraps=real_extractor
        ) as extractor:
            model = BayesNetClassifier()
            self.assertIs(model.fit(images, labels), model)
            predictions = model.predict(images)
            probabilities = model.predict_proba(images)

        self.assertEqual(extractor.call_count, 3)
        self.assertEqual(predictions.shape, (2,))
        self.assertEqual(predictions.dtype, np.dtype(np.int64))
        self.assertEqual(probabilities.shape, (2, 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_feature_prefix_and_fixed_feature_metadata_are_unchanged(self):
        source = MODULE_PATH.read_bytes().replace(b"\r\n", b"\n")
        simulated_sources = {
            "lf": source,
            "crlf": source.replace(b"\n", b"\r\n"),
        }
        expected_hash = "d915e10ecc599ae83431527f5f56fba568a1196fb93a3ed95b5178f460c561ed"
        canonical_prefix = None
        for line_endings, simulated_source in simulated_sources.items():
            with self.subTest(line_endings=line_endings):
                prefix = simulated_source.replace(b"\r\n", b"\n")[:8336]
                self.assertEqual(len(prefix), 8336)
                self.assertEqual(hashlib.sha256(prefix).hexdigest(), expected_hash)
                if canonical_prefix is None:
                    canonical_prefix = prefix
                else:
                    self.assertEqual(prefix, canonical_prefix)
        self.assertEqual(
            FEATURE_NAMES, ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J")
        )
        self.assertEqual(FEATURE_CARDINALITIES, (4, 4, 4, 4, 4, 4, 5, 4, 5, 4))

    def test_fixed_dag_has_expected_nodes_edges_parent_counts_and_is_acyclic(self):
        nodes = MODULE.BN_NODE_NAMES
        edges = MODULE.BN_DAG_EDGES
        self.assertEqual(len(nodes), 11)
        self.assertEqual(len(edges), 12)
        self.assertEqual(
            MODULE.FEATURE_PARENT_MAP,
            (None, None, None, None, None, None, None, None, 7, 6),
        )
        self.assertEqual(edges[-2:], (("C", "E"), ("H", "J")))

        indegree = {node: 0 for node in nodes}
        adjacency = {node: [] for node in nodes}
        for parent, child in edges:
            adjacency[parent].append(child)
            indegree[child] += 1
        self.assertLessEqual(max(indegree.values()), 2)

        ready = [node for node in nodes if indegree[node] == 0]
        visited = 0
        while ready:
            parent = ready.pop()
            visited += 1
            for child in adjacency[parent]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        self.assertEqual(visited, len(nodes))

    def test_cpt_shapes_positive_rows_and_frozen_parameter_counts(self):
        features, labels = make_hand_features()
        model = DiscreteCPTModel(
            FEATURE_CARDINALITIES, MODULE.FEATURE_PARENT_MAP, alpha=1.0
        ).fit(features, labels)

        self.assertEqual(model.cpt_cell_count_, 740)
        self.assertEqual(model.cpt_free_parameter_count_, 569)
        self.assertEqual(model.class_count_.shape, (10,))
        self.assertEqual(int(model.class_count_.sum()), 3)
        for index, cardinality in enumerate(FEATURE_CARDINALITIES):
            if MODULE.FEATURE_PARENT_MAP[index] is None:
                expected_shape = (10, cardinality)
            else:
                parent = MODULE.FEATURE_PARENT_MAP[index]
                expected_shape = (10, FEATURE_CARDINALITIES[parent], cardinality)
            counts = model.cpt_counts_[index]
            probabilities = model.cpt_probabilities_[index]
            log_probabilities = model.cpt_log_probabilities_[index]
            self.assertEqual(counts.shape, expected_shape)
            self.assertEqual(probabilities.shape, expected_shape)
            self.assertEqual(log_probabilities.shape, expected_shape)
            self.assertEqual(int(counts.sum()), len(labels))
            self.assertTrue(np.all(counts >= 0))
            self.assertTrue(np.all(np.isfinite(log_probabilities)))
            self.assertTrue(np.all(probabilities > 0.0))
            np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0)
        self.assertTrue(np.all(model.class_prior_ > 0.0))
        self.assertAlmostEqual(float(model.class_prior_.sum()), 1.0)

    def test_hand_computed_counts_laplace_probabilities_and_full_joint_score(self):
        features, labels = make_hand_features()
        model = DiscreteCPTModel(
            FEATURE_CARDINALITIES, MODULE.FEATURE_PARENT_MAP, alpha=1.0
        ).fit(features, labels)

        # E | Y=0,C=0 has one observed row; its five-state Laplace probability
        # for E=1 is (1+1)/(1+5)=1/3.
        self.assertEqual(int(model.context_counts_[8][0, 0]), 1)
        self.assertEqual(int(model.cpt_counts_[8][0, 0, 1]), 1)
        self.assertAlmostEqual(model.cpt_probabilities_[8][0, 0, 1], 1 / 3)
        # J | Y=0,H=2 has two rows, with one J=2 occurrence.
        self.assertEqual(int(model.context_counts_[9][0, 2]), 2)
        self.assertEqual(int(model.cpt_counts_[9][0, 2, 2]), 1)
        self.assertAlmostEqual(model.cpt_probabilities_[9][0, 2, 2], 1 / 3)

        scores = model.score(features[:1])
        expected_class_zero = math.log(3 / 13) + sum(
            math.log(value)
            for value in (
                1 / 3,
                1 / 2,
                1 / 2,
                1 / 3,
                1 / 2,
                1 / 3,
                3 / 7,
                1 / 3,
                1 / 3,
                1 / 3,
            )
        )
        self.assertEqual(scores.shape, (1, 10))
        self.assertEqual(scores.dtype, np.dtype(np.float64))
        self.assertAlmostEqual(scores[0, 0], expected_class_zero, places=12)

    def test_unseen_parent_context_and_unseen_class_remain_finite(self):
        features, labels = make_hand_features()
        model = DiscreteCPTModel(
            FEATURE_CARDINALITIES, MODULE.FEATURE_PARENT_MAP, alpha=1.0
        ).fit(features, labels)

        # C=3 was never seen for class 0, but receives a uniform Laplace row.
        self.assertEqual(int(model.context_counts_[8][0, 3]), 0)
        np.testing.assert_allclose(model.cpt_probabilities_[8][0, 3], [1 / 5] * 5)
        scores = model.score(np.array([[0, 1, 2, 3, 1, 0, 2, 3, 4, 0]]))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.isfinite(scores[0, 2]))  # class 2 was absent in training

    def test_feature_parent_changes_child_cpt_and_score(self):
        features = np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.uint8)
        labels = np.zeros(4, dtype=np.int64)
        dependent = DiscreteCPTModel((2, 2), (None, 0), alpha=1.0).fit(
            features, labels
        )
        independent = DiscreteCPTModel((2, 2), (None, None), alpha=1.0).fit(
            features, labels
        )

        np.testing.assert_allclose(dependent.cpt_probabilities_[1][0, 0], [3 / 4, 1 / 4])
        np.testing.assert_allclose(dependent.cpt_probabilities_[1][0, 1], [1 / 4, 3 / 4])
        np.testing.assert_allclose(independent.cpt_probabilities_[1][0], [1 / 2, 1 / 2])
        self.assertFalse(
            np.allclose(dependent.score(features[:1]), independent.score(features[:1]))
        )

    def test_empty_parent_map_is_same_feature_naive_bayes_diagnostic(self):
        features, labels = make_hand_features()
        no_feature_edges = (None,) * len(FEATURE_CARDINALITIES)
        model = DiscreteCPTModel(
            FEATURE_CARDINALITIES, no_feature_edges, alpha=1.0
        ).fit(features, labels)

        self.assertEqual(model.cpt_cell_count_, 430)
        self.assertEqual(model.cpt_free_parameter_count_, 329)
        self.assertAlmostEqual(model.cpt_probabilities_[8][0, 1], 2 / 7)
        # Its score is the class prior plus all ten class-conditional marginals.
        expected = math.log(3 / 13) + sum(
            math.log(value)
            for value in (
                1 / 3,
                1 / 2,
                1 / 2,
                1 / 3,
                1 / 2,
                1 / 3,
                3 / 7,
                1 / 3,
                2 / 7,
                1 / 3,
            )
        )
        self.assertAlmostEqual(model.score(features[:1])[0, 0], expected, places=12)
        self.assertEqual(model.score(np.empty((0, 10))).shape, (0, 10))

    def test_public_prediction_is_batch_invariant_and_ties_choose_zero(self):
        blank = np.zeros((1, 784), dtype=np.uint8)
        all_classes = BayesNetClassifier().fit(blank.repeat(10, axis=0), np.arange(10))
        np.testing.assert_array_equal(all_classes.predict(blank), np.array([0]))

        images = np.zeros((4, 28, 28), dtype=np.uint8)
        images[1, 14, 5:23] = 255
        images[2, 14, 5:23] = 255
        images[2, 14:24, 14] = 255
        images[3, 10:16, 10:16] = 255
        images[3, 11:15, 11:15] = 0
        raw = images.reshape(4, 784)
        model = BayesNetClassifier().fit(raw, np.array([0, 1, 2, 3]))
        whole = model.predict(raw)
        split = np.concatenate((model.predict(raw[:1]), model.predict(raw[1:3]), model.predict(raw[3:])))
        np.testing.assert_array_equal(whole, split)
        probabilities = model.predict_proba(raw)
        self.assertTrue(np.all(probabilities > 0.0))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_validation_empty_batches_and_unfitted_errors(self):
        model = BayesNetClassifier()
        with self.assertRaisesRegex(RuntimeError, "has not been fitted"):
            model.predict(np.empty((0, 784), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "at least one"):
            model.fit(np.empty((0, 784), dtype=np.uint8), np.empty((0,), dtype=np.int64))
        with self.assertRaises(ValueError):
            model.fit(np.zeros((1, 783), dtype=np.uint8), np.array([0]))
        with self.assertRaises(ValueError):
            model.fit(np.full((1, 784), 256, dtype=np.int16), np.array([0]))
        with self.assertRaises(ValueError):
            model.fit(np.zeros((2, 784), dtype=np.uint8), np.array([0]))
        with self.assertRaises(ValueError):
            model.fit(np.zeros((1, 784), dtype=np.uint8), np.array([10]))
        with self.assertRaises(ValueError):
            model.fit(np.zeros((1, 784), dtype=np.uint8), np.array([0.5]))

        model.fit(np.zeros((1, 784), dtype=np.uint8), np.array([0]))
        self.assertEqual(model.predict(np.empty((0, 784), dtype=np.uint8)).shape, (0,))
        self.assertEqual(
            model.predict_proba(np.empty((0, 784), dtype=np.uint8)).shape, (0, 10)
        )

    def test_private_engine_validates_states_alpha_and_graph(self):
        with self.assertRaises(ValueError):
            DiscreteCPTModel((2, 2), (1, 0))
        with self.assertRaises(ValueError):
            DiscreteCPTModel((2, 2), (None, 2))
        with self.assertRaises(ValueError):
            DiscreteCPTModel((2, 2), (None, None), alpha=0)

        model = DiscreteCPTModel((2, 2), (None, None))
        invalid_features = (
            np.array([[0, 2]]),
            np.array([[0.5, 1.0]]),
            np.array([[0.0, np.nan]]),
            np.array([[0, 1, 0]]),
        )
        for invalid in invalid_features:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    model.fit(invalid, np.array([0]))

    def test_smallest_positive_alpha_keeps_tables_and_scores_finite(self):
        features, labels = make_hand_features()
        alpha = np.nextafter(0.0, 1.0)
        model = DiscreteCPTModel(
            FEATURE_CARDINALITIES, MODULE.FEATURE_PARENT_MAP, alpha=alpha
        ).fit(features, labels)
        for probabilities, log_probabilities in zip(
            model.cpt_probabilities_, model.cpt_log_probabilities_
        ):
            self.assertTrue(np.all(probabilities > 0.0))
            self.assertTrue(np.all(np.isfinite(log_probabilities)))
            np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0)
        self.assertTrue(np.all(np.isfinite(model.score(features))))

    def test_load_by_absolute_path_from_another_working_directory(self):
        command = (
            "import importlib.util,sys; "
            "p=sys.argv[1]; s=importlib.util.spec_from_file_location('loaded_bn',p); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert m.BayesNetClassifier().alpha == 1.0"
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
