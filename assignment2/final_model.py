"""Course-facing fixed twelve-feature Bayesian network adapter.

The adapter accepts raw flattened MNIST pixels and delegates the immutable
feature definitions to ``research_v3.model``. Loading is anchored to this file,
so direct file imports work regardless of the current working directory.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

MODEL_VERSION = "fixed12-bn-bu-bl-h-ru-v1"
FEATURE_NAMES = ("A", "V", "L", "K", "Ru", "Rl", "H", "BU", "BL", "DU", "DL", "MX")
FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5)
FEATURE_EDGES = (("BU", "BL"), ("H", "Ru"))
ALPHA = 1.0


def _load_candidate():
    project_root = Path(__file__).resolve().parent.parent
    root_text = str(project_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from assignment2.research_v3 import model as candidate
    from assignment2.bayes_net import _DiscreteCPTModel

    if tuple(candidate.FEATURE_NAMES) != FEATURE_NAMES:
        raise RuntimeError("candidate feature names differ from the course schema")
    if tuple(candidate.FEATURE_CARDINALITIES) != FEATURE_CARDINALITIES:
        raise RuntimeError("candidate feature cardinalities differ from the course schema")
    if tuple(candidate.FEATURE_EDGES) != FEATURE_EDGES:
        raise RuntimeError("candidate feature edges differ from the course DAG")
    return candidate, _DiscreteCPTModel


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)) or not np.isscalar(alpha):
        raise ValueError("the course model fixes Laplace alpha at 1.0")
    try:
        value = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("the course model fixes Laplace alpha at 1.0") from exc
    if not math.isfinite(value) or value != ALPHA:
        raise ValueError("the course model fixes Laplace alpha at 1.0")
    return ALPHA


class IntegratedBayesNetClassifier:
    """Raw-pixel classifier for A,V,L,K,Ru,Rl,H,BU,BL,DU,DL,MX."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = _validate_alpha(alpha)
        self._candidate, self._cpt_type = _load_candidate()
        self.classes_ = np.arange(10, dtype=np.int64)
        self.feature_names_ = FEATURE_NAMES
        self.feature_cardinalities_ = FEATURE_CARDINALITIES
        self.feature_parent_map_ = self._candidate.parent_map(FEATURE_NAMES, FEATURE_EDGES)
        self.feature_parent_map_by_name_ = {
            child: (() if parent is None else (FEATURE_NAMES[parent],))
            for child, parent in zip(FEATURE_NAMES, self.feature_parent_map_)
        }
        self.node_names_ = ("Y",) + FEATURE_NAMES
        self.edges_ = tuple(("Y", name) for name in FEATURE_NAMES) + FEATURE_EDGES
        self.model_version_ = MODEL_VERSION
        self._is_fitted = False

    def transform_features(self, X: object) -> np.ndarray:
        return self._candidate.transform_features(X)

    def fit(self, X: object, y: object) -> "IntegratedBayesNetClassifier":
        states = self.transform_features(X)
        if states.ndim != 2 or states.shape[1] != len(FEATURE_NAMES):
            raise ValueError("feature extractor returned an unexpected schema")
        if states.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = np.asarray(y)
        if labels.ndim != 1 or labels.shape[0] != states.shape[0]:
            raise ValueError("y must have shape (n_samples,)")
        cpt = self._cpt_type(FEATURE_CARDINALITIES, self.feature_parent_map_, alpha=self.alpha)
        cpt.fit(states, labels)
        self.cpt_model_ = cpt
        self.cpt_counts_ = cpt.cpt_counts_
        self.cpt_probabilities_ = cpt.cpt_probabilities_
        self.cpt_log_probabilities_ = cpt.cpt_log_probabilities_
        self.class_count_ = cpt.class_count_
        self.class_prior_ = cpt.class_prior_
        self.class_log_prior_ = cpt.class_log_prior_
        self.cpt_feature_cell_count_ = int(sum(table.size for table in cpt.cpt_counts_))
        self.cpt_cell_count_ = self.cpt_feature_cell_count_
        self.cpt_total_cell_count_ = cpt.cpt_cell_count_
        self.cpt_free_parameter_count_ = cpt.cpt_free_parameter_count_
        self.n_features_in_ = 784
        self.n_features_out_ = len(FEATURE_NAMES)
        self.n_samples_fit_ = int(states.shape[0])
        self.training_feature_sha256_ = hashlib.sha256(
            np.ascontiguousarray(states, dtype=np.uint8).tobytes(order="C")
        ).hexdigest()
        self.training_features_ = np.ascontiguousarray(states, dtype=np.uint8).copy()
        self._is_fitted = True
        return self

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("classifier must be fitted before prediction")

    def joint_log_likelihood(self, X: object) -> np.ndarray:
        self._check_fitted()
        return self.cpt_model_.score(self.transform_features(X))

    def predict(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        return np.argmax(scores, axis=1).astype(np.int64, copy=False)

    def predict_log_proba(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return np.empty((0, 10), dtype=np.float64)
        maximum = np.max(scores, axis=1, keepdims=True)
        shifted = scores - maximum
        normalizer = maximum + np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return scores - normalizer

    def predict_proba(self, X: object) -> np.ndarray:
        log_probability = self.predict_log_proba(X)
        if log_probability.shape[0] == 0:
            return np.empty((0, 10), dtype=np.float64)
        return np.exp(log_probability)

    def score(self, X: object, y: object) -> float:
        prediction = self.predict(X)
        labels = np.asarray(y)
        if labels.ndim != 1 or labels.shape != prediction.shape:
            raise ValueError("y must have shape (n_samples,)")
        if labels.size == 0:
            raise ValueError("score requires at least one sample")
        if (labels.dtype.kind not in "iuf" or not np.all(np.isfinite(labels))
                or np.any(labels < 0) or np.any(labels >= 10)
                or np.any(labels != np.floor(labels))):
            raise ValueError("y must contain integer labels from 0 through 9")
        return float(np.mean(prediction == labels))

    @property
    def metadata(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "model": "BayesNetClassifier",
            "model_version": MODEL_VERSION,
            "alpha": self.alpha,
            "feature_names": list(FEATURE_NAMES),
            "feature_cardinalities": list(FEATURE_CARDINALITIES),
            "feature_edges": [list(edge) for edge in FEATURE_EDGES],
            "feature_parent_map": {key: list(value) for key, value in self.feature_parent_map_by_name_.items()},
            "gates": [],
            "cpt_feature_cells": self.cpt_feature_cell_count_,
            "cpt_total_cells_including_prior": self.cpt_total_cell_count_,
            "cpt_free_parameters": self.cpt_free_parameter_count_,
            "training_samples": self.n_samples_fit_,
            "training_feature_sha256": self.training_feature_sha256_,
            "input": "raw grayscale pixels shaped (n_samples, 784), values in [0,255]",
        }


__all__ = (
    "ALPHA", "FEATURE_CARDINALITIES", "FEATURE_EDGES", "FEATURE_NAMES",
    "IntegratedBayesNetClassifier", "MODEL_VERSION",
)
