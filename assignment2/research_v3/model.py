"""Reviewable 12-feature research candidate, separate from the locked V2 API."""
from __future__ import annotations
import numpy as np
from assignment2.bayes_net import _DiscreteCPTModel, extract_legacy_features as legacy_features
from assignment2.research_v2.preprocessing import transform_images
from assignment2.research_v3.explore import candidate_features, parent_map

FEATURE_NAMES = ("A", "V", "L", "K", "Ru", "Rl", "H", "BU", "BL", "DU", "DL", "MX")
FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5)
FEATURE_EDGES = (("BU", "BL"), ("H", "Ru"))


def transform_features(X):
    normalized, _ = transform_images(X)
    shape = legacy_features(normalized)[:, :7]
    novel = candidate_features(normalized)[:, [0, 1, 2, 3, 5]]
    return np.concatenate((shape, novel), axis=1)


class CandidateBayesNetClassifier:
    """One global hand-authored BN; official-test accuracy is not yet measured.

    Every feature is observed, each has 4–5 states, each node has at most two
    parents including Y, and all CPTs are estimated with Laplace alpha=1.
    """
    def __init__(self, alpha: float = 1.0):
        if isinstance(alpha, bool) or not np.isscalar(alpha) or alpha != 1.0:
            raise ValueError("candidate alpha is fixed at 1.0")
        self.alpha = 1.0
        self.classes_ = np.arange(10)
        self.feature_names_ = FEATURE_NAMES
        self.feature_cardinalities_ = FEATURE_CARDINALITIES
        self.feature_parent_map_ = parent_map(FEATURE_NAMES, FEATURE_EDGES)
        self.edges_ = tuple(("Y", name) for name in FEATURE_NAMES) + FEATURE_EDGES

    def fit(self, X, y):
        self.cpt_model_ = _DiscreteCPTModel(FEATURE_CARDINALITIES, self.feature_parent_map_, self.alpha)
        self.cpt_model_.fit(transform_features(X), y)
        return self

    def _joint_scores(self, X):
        if not hasattr(self, "cpt_model_"):
            raise RuntimeError("classifier must be fitted before predicting")
        return self.cpt_model_.score(transform_features(X))

    def predict(self, X):
        return np.argmax(self._joint_scores(X), axis=1)

    def predict_proba(self, X):
        scores = self._joint_scores(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
