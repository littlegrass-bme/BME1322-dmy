"""Contract tests for the integrated course-facing Bayesian network."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ASSIGNMENT2 = Path(__file__).resolve().parents[1]
ROOT_BN_PATH = ASSIGNMENT2 / "bayes_net.py"
PROJECT_ROOT = ASSIGNMENT2.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fixture():
    images = np.zeros((20, 784), dtype=np.uint8)
    for index, flat in enumerate(images):
        pixels = flat.reshape(28, 28)
        row = 4 + index % 8
        column = 3 + (index * 3) % 16
        pixels[row : row + 17, column : column + 2 + index % 3] = 255
        pixels[3 + index % 6 : 5 + index % 6, 5:22] = 180
        if index % 3 == 0:
            pixels[20:23, 7 + index % 5 : 19] = 220
    labels = np.arange(images.shape[0], dtype=np.int64) % 10
    return images, labels


class FinalBayesNetTests(unittest.TestCase):
    def test_raw_pixel_contract_and_locked_twelve_feature_metadata(self):
        module = _load_module("final_contract_bayes_net", ROOT_BN_PATH)
        images, labels = _fixture()
        model = module.BayesNetClassifier(alpha=1.0)
        self.assertIs(model.fit(images, labels), model)

        self.assertEqual(model.predict(images).shape, (20,))
        posterior = model.predict_proba(images)
        self.assertEqual(posterior.shape, (20, 10))
        self.assertTrue(np.all(np.isfinite(posterior)))
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)
        self.assertEqual(
            tuple(model.feature_names_),
            ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J", "G", "Q"),
        )
        self.assertEqual(
            tuple(model.feature_cardinalities_),
            (4, 4, 4, 4, 4, 4, 5, 4, 5, 4, 5, 5),
        )
        self.assertEqual(model.cpt_cell_count_, 840)
        self.assertEqual(model.cpt_free_parameter_count_, 649)
        self.assertIn(("C", "E"), model.edges_)
        self.assertIn(("H", "J"), model.edges_)
        self.assertNotIn(("G", "Q"), model.edges_)
        self.assertEqual(model.metadata["model"], "BayesNetClassifier")
        self.assertEqual(model.metadata["geometry"]["cap_ratio_cut"], 0.20)
        self.assertFalse(model.metadata["g_to_q_edge_enabled"])

    def test_default_posterior_matches_frozen_feature_matrix_and_smallbn(self):
        from assignment2 import bayes_net

        preprocessing = _load_module(
            "final_parity_preprocessing",
            ASSIGNMENT2 / "research_v2" / "preprocessing.py",
        )
        features = _load_module(
            "final_parity_features", ASSIGNMENT2 / "research_v2" / "features.py"
        )
        models = _load_module(
            "final_parity_models", ASSIGNMENT2 / "research_v2" / "models.py"
        )
        images, labels = _fixture()
        raw_transform = preprocessing.TransformConfig(polarity="white_ink")
        geometry = features.GeometryConfig(cap_ratio_cut=0.20)
        normalized, _ = preprocessing.transform_images(images, raw_transform)
        states = features.extract_features(normalized, config=geometry)
        expected = models.SmallBN(
            feature_names=features.FEATURE_NAMES,
            cardinalities=features.FEATURE_CARDINALITIES,
            alpha=1.0,
            include_gq_edge=False,
        ).fit(states, labels)

        model = bayes_net.BayesNetClassifier(alpha=1.0).fit(images, labels)
        np.testing.assert_array_equal(model.transform_features(images), states)
        np.testing.assert_allclose(
            model.predict_proba(images),
            expected.predict_proba(states),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_array_equal(model.predict(images), expected.predict(states))

    def test_legacy_extractor_and_classifier_remain_ten_feature_baseline(self):
        from assignment2 import bayes_net

        images, labels = _fixture()
        self.assertEqual(bayes_net.extract_features(images).shape, (20, 10))
        legacy = bayes_net.LegacyBayesNetClassifier(alpha=1.0).fit(images, labels)
        self.assertEqual(tuple(legacy.feature_names_), tuple(bayes_net.FEATURE_NAMES))
        self.assertEqual(legacy.predict(images).shape, (20,))
        self.assertEqual(legacy.predict_proba(images).shape, (20, 10))

    def test_direct_file_import_works_from_temp_without_package_path(self):
        script = r'''
import importlib.util, json, pathlib, sys, numpy as np
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("grader_bn", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
X = np.zeros((10, 784), dtype=np.uint8)
for index in range(10):
    X[index, (4 + index % 8) * 28 + 5:(21 + index % 8) * 28 + 7] = 255
y = np.arange(10, dtype=np.int64)
model = module.BayesNetClassifier(alpha=1.0).fit(X, y)
print(json.dumps({"features": len(model.feature_names_), "prediction": list(model.predict(X).shape), "posterior": list(model.predict_proba(X).shape), "model": model.metadata["model"]}))
'''
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(ROOT_BN_PATH)],
                cwd=temporary,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertEqual(
            json.loads(result.stdout),
            {
                "features": 12,
                "prediction": [10],
                "posterior": [10, 10],
                "model": "BayesNetClassifier",
            },
        )


if __name__ == "__main__":
    unittest.main()
