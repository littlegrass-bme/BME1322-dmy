"""Small, fixed-structure discrete classifiers for the isolated V2 study.

The categorical models consume already-extracted discrete feature columns.
They deliberately know only the approved feature names, cardinalities, and
edges; no graph search, hidden variables, or label-dependent feature rules are
used.  ``BernoulliNB`` is the pixel baseline and applies the frozen ``> 128``
foreground threshold used by the original pixel model.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


N_CLASSES = 10
CLASS_NODE = "Y"
V2_FEATURE_NAMES = (
    "A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J", "G", "Q"
)
V2_FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 4, 5, 4, 5, 5)
FEATURE_CARDINALITY_BY_NAME = dict(zip(V2_FEATURE_NAMES, V2_FEATURE_CARDINALITIES))
BASE_FEATURE_EDGES = (("C", "E"), ("H", "J"))
OPTIONAL_FEATURE_EDGES = (("G", "Q"),)
PIXEL_THRESHOLD = 128


def _validate_alpha(alpha: object) -> float:
    """Validate the study's fixed Laplace alpha without allowing tuning."""
    if isinstance(alpha, (bool, np.bool_, str, bytes)) or not np.isscalar(alpha):
        raise ValueError("alpha is fixed at 1.0")
    try:
        value = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("alpha is fixed at 1.0") from exc
    if not math.isfinite(value) or value != 1.0:
        raise ValueError("alpha is fixed at 1.0")
    return 1.0


def _validate_labels(y: object, n_samples: int) -> np.ndarray:
    try:
        labels = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a one-dimensional array of labels 0..9") from exc
    if labels.ndim != 1 or labels.shape[0] != n_samples:
        raise ValueError("y must have shape (n_samples,)")
    if labels.dtype.kind not in "iuf" or not np.all(np.isfinite(labels)):
        raise ValueError("y must contain integer labels from 0 through 9")
    if np.any(labels < 0) or np.any(labels >= N_CLASSES):
        raise ValueError("y labels must be in the range 0..9")
    if np.any(labels != np.floor(labels)):
        raise ValueError("y labels must be integers")
    return labels.astype(np.int64, copy=False)


def _validate_feature_spec(
    feature_names: Iterable[str] | None,
    cardinalities: Iterable[int] | None,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    if feature_names is None:
        names = V2_FEATURE_NAMES
    else:
        try:
            names = tuple(feature_names)
        except TypeError as exc:
            raise ValueError("feature_names must be a sequence of unique names") from exc
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("feature_names must contain non-empty strings")
    if len(set(names)) != len(names) or CLASS_NODE in names:
        raise ValueError("feature_names must be unique and cannot include Y")

    if cardinalities is None:
        try:
            cards = tuple(FEATURE_CARDINALITY_BY_NAME[name] for name in names)
        except KeyError as exc:
            raise ValueError(
                "cardinalities are required for feature names outside the V2 schema"
            ) from exc
    else:
        try:
            cards = tuple(cardinalities)
        except TypeError as exc:
            raise ValueError("cardinalities must be a sequence") from exc
    if len(cards) != len(names):
        raise ValueError("cardinalities must have one entry per feature name")
    normalized: list[int] = []
    for name, card in zip(names, cards):
        if (
            isinstance(card, (bool, np.bool_))
            or not isinstance(card, (int, np.integer))
            or int(card) < 2
            or int(card) > 5
        ):
            raise ValueError("each V2 feature cardinality must be an integer in 2..5")
        expected = FEATURE_CARDINALITY_BY_NAME.get(name)
        if expected is None:
            raise ValueError(f"feature {name!r} is not in the fixed V2 schema")
        if int(card) != expected:
            raise ValueError(
                f"feature {name!r} has fixed cardinality {expected}, not {int(card)}"
            )
        normalized.append(int(card))
    return tuple(names), tuple(normalized)


def _validate_discrete_matrix(
    X: object, cardinalities: tuple[int, ...]
) -> np.ndarray:
    try:
        values = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a rectangular numeric matrix") from exc
    if values.ndim != 2 or values.shape[1] != len(cardinalities):
        raise ValueError(f"X must have shape (n_samples, {len(cardinalities)})")
    if values.dtype.kind not in "biuf":
        raise ValueError("X must contain integer-valued discrete states")
    if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
        raise ValueError("X must contain finite integer-valued states")
    for column, card in enumerate(cardinalities):
        if np.any(values[:, column] < 0) or np.any(values[:, column] >= card):
            raise ValueError(
                f"feature {column} must be in the range 0..{card - 1}"
            )
    return values.astype(np.int64, copy=False)


def _logsumexp_rows(scores: np.ndarray) -> np.ndarray:
    if scores.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    row_max = np.max(scores, axis=1)
    return row_max + np.log(np.sum(np.exp(scores - row_max[:, None]), axis=1))


class _DiscreteClassifier:
    """Shared validation and posterior API for categorical NB and SmallBN."""

    def __init__(
        self,
        feature_names: Iterable[str] | None = None,
        cardinalities: Iterable[int] | None = None,
        alpha: float = 1.0,
        *,
        include_gq_edge: bool = False,
        use_feature_edges: bool,
    ) -> None:
        self.feature_names_, self.feature_cardinalities_ = _validate_feature_spec(
            feature_names, cardinalities
        )
        self.alpha = _validate_alpha(alpha)
        if not isinstance(include_gq_edge, (bool, np.bool_)):
            raise ValueError("include_gq_edge must be boolean")
        self.include_gq_edge_ = bool(include_gq_edge)
        self.use_feature_edges_ = bool(use_feature_edges)
        names = self.feature_names_
        name_to_index = {name: index for index, name in enumerate(names)}
        proposed_edges = BASE_FEATURE_EDGES if self.use_feature_edges_ else ()
        if self.include_gq_edge_:
            proposed_edges += OPTIONAL_FEATURE_EDGES
        self.feature_edges_ = tuple(
            (parent, child)
            for parent, child in proposed_edges
            if parent in name_to_index and child in name_to_index
        )
        parent_by_child = {
            child: name_to_index[parent] for parent, child in self.feature_edges_
        }
        self.feature_parent_map_ = tuple(parent_by_child.get(name) for name in names)
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self.node_names_ = (CLASS_NODE,) + names
        self.edges_ = tuple((CLASS_NODE, name) for name in names) + self.feature_edges_

        cell_count = N_CLASSES
        free_parameter_count = N_CLASSES - 1
        for index, card in enumerate(self.feature_cardinalities_):
            parent = self.feature_parent_map_[index]
            parent_contexts = 1 if parent is None else self.feature_cardinalities_[parent]
            cell_count += N_CLASSES * parent_contexts * card
            free_parameter_count += N_CLASSES * parent_contexts * (card - 1)
        self.cpt_cell_count_ = int(cell_count)
        self.cpt_free_parameter_count_ = int(free_parameter_count)
        self._is_fitted = False

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a fresh, JSON-friendly description of the fixed structure."""
        return {
            "model": type(self).__name__,
            "class_node": CLASS_NODE,
            "classes": list(range(N_CLASSES)),
            "feature_names": list(self.feature_names_),
            "feature_cardinalities": list(self.feature_cardinalities_),
            "feature_parent_map": {
                name: (
                    self.feature_names_[parent]
                    if parent is not None
                    else None
                )
                for name, parent in zip(self.feature_names_, self.feature_parent_map_)
            },
            "nodes": list(self.node_names_),
            "edges": [list(edge) for edge in self.edges_],
            "alpha": self.alpha,
            "cpt_probability_cells": self.cpt_cell_count_,
            "cpt_free_parameters": self.cpt_free_parameter_count_,
        }

    @property
    def structure_metadata(self) -> dict[str, Any]:
        """Alias emphasizing that this metadata describes the fixed graph."""
        return self.metadata

    def _validate_X(self, X: object) -> np.ndarray:
        return _validate_discrete_matrix(X, self.feature_cardinalities_)

    def fit(self, X: object, y: object) -> "_DiscreteClassifier":
        values = self._validate_X(X)
        if values.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = _validate_labels(y, values.shape[0])
        class_counts = np.bincount(labels, minlength=N_CLASSES).astype(np.int64)
        class_log_prior = np.log(class_counts.astype(np.float64) + self.alpha)
        class_log_prior -= math.log(values.shape[0] + N_CLASSES * self.alpha)

        cpt_counts: list[np.ndarray] = []
        context_counts: list[np.ndarray] = []
        cpt_log_probabilities: list[np.ndarray] = []
        cpt_probabilities: list[np.ndarray] = []
        for child, card in enumerate(self.feature_cardinalities_):
            parent = self.feature_parent_map_[child]
            if parent is None:
                counts = np.zeros((N_CLASSES, card), dtype=np.int64)
                np.add.at(counts, (labels, values[:, child]), 1)
                contexts = class_counts.copy()
            else:
                parent_card = self.feature_cardinalities_[parent]
                counts = np.zeros((N_CLASSES, parent_card, card), dtype=np.int64)
                np.add.at(
                    counts,
                    (labels, values[:, parent], values[:, child]),
                    1,
                )
                contexts = counts.sum(axis=-1)

            log_probabilities = np.log(counts.astype(np.float64) + self.alpha)
            log_probabilities -= np.log(
                contexts.astype(np.float64)[..., None] + card * self.alpha
            )
            cpt_counts.append(counts)
            context_counts.append(contexts)
            cpt_log_probabilities.append(log_probabilities)
            cpt_probabilities.append(np.exp(log_probabilities))

        self.n_features_in_ = len(self.feature_names_)
        self.class_count_ = class_counts
        self.class_log_prior_ = class_log_prior
        self.class_prior_ = np.exp(class_log_prior)
        self.cpt_counts_ = tuple(cpt_counts)
        self.context_counts_ = tuple(context_counts)
        self.cpt_log_probabilities_ = tuple(cpt_log_probabilities)
        self.cpt_probabilities_ = tuple(cpt_probabilities)
        self._is_fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("the model has not been fitted")

    def joint_log_likelihood(self, X: object) -> np.ndarray:
        """Return ``log P(Y, X)`` with columns ordered by class 0 through 9."""
        self._require_fitted()
        values = self._validate_X(X)
        scores = np.broadcast_to(
            self.class_log_prior_, (values.shape[0], N_CLASSES)
        ).copy()
        if values.shape[0] == 0:
            return scores
        class_indices = np.arange(N_CLASSES, dtype=np.int64)[None, :]
        for child, parent in enumerate(self.feature_parent_map_):
            child_values = values[:, child, None]
            if parent is None:
                contribution = self.cpt_log_probabilities_[child][
                    class_indices, child_values
                ]
            else:
                parent_values = values[:, parent, None]
                contribution = self.cpt_log_probabilities_[child][
                    class_indices, parent_values, child_values
                ]
            scores += contribution
        return scores

    # The alias makes the intended joint-score meaning explicit to callers
    # that use the shorter terminology.
    log_joint = joint_log_likelihood
    _joint_log_likelihood = joint_log_likelihood

    def predict_log_proba(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return scores
        return scores - _logsumexp_rows(scores)[:, None]

    def predict_proba(self, X: object) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        # np.argmax returns the first maximum, so exact ties choose the lowest
        # class id deterministically.
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X: object, y: object) -> float:
        """Return classification accuracy, matching the common estimator API."""
        values = self._validate_X(X)
        labels = _validate_labels(y, values.shape[0])
        if labels.size == 0:
            raise ValueError("score requires at least one sample")
        return float(np.mean(self.predict(values) == labels))


class CategoricalNB(_DiscreteClassifier):
    """Categorical naive Bayes with an explicitly supplied feature subset."""

    def __init__(
        self,
        feature_names: Iterable[str] | None = None,
        cardinalities: Iterable[int] | None = None,
        alpha: float = 1.0,
    ) -> None:
        super().__init__(
            feature_names,
            cardinalities,
            alpha,
            use_feature_edges=False,
        )


class SmallBN(_DiscreteClassifier):
    """Fixed V2 BN: Y parents every feature plus C→E and H→J.

    ``include_gq_edge=True`` adds only the separately registered G→Q
    structural ablation. An edge is active only when both endpoints are in the
    selected feature subset.
    """

    def __init__(
        self,
        feature_names: Iterable[str] | None = None,
        cardinalities: Iterable[int] | None = None,
        alpha: float = 1.0,
        *,
        include_gq_edge: bool = False,
    ) -> None:
        super().__init__(
            feature_names,
            cardinalities,
            alpha,
            include_gq_edge=include_gq_edge,
            use_feature_edges=True,
        )


class BernoulliNB:
    """Bernoulli naive Bayes for grayscale image pixels using ``pixel > 128``."""

    def __init__(self, alpha: float = 1.0, *, threshold: int = PIXEL_THRESHOLD) -> None:
        self.alpha = _validate_alpha(alpha)
        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, np.integer))
            or int(threshold) != PIXEL_THRESHOLD
        ):
            raise ValueError("the Bernoulli pixel threshold is fixed at 128")
        self.threshold = PIXEL_THRESHOLD
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self._is_fitted = False

    @staticmethod
    def _validate_pixels(X: object) -> tuple[np.ndarray, tuple[int, ...]]:
        try:
            pixels = np.asarray(X)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a rectangular numeric image batch") from exc
        if pixels.ndim < 2:
            raise ValueError("X must have shape (n_samples, ...pixels)")
        if pixels.dtype.kind not in "iuf":
            raise ValueError("X must contain real numeric pixel values")
        if not np.all(np.isfinite(pixels)):
            raise ValueError("X must contain only finite pixel values")
        if np.any(pixels < 0) or np.any(pixels > 255):
            raise ValueError("pixel values must be in the range 0..255")
        sample_shape = tuple(int(dim) for dim in pixels.shape[1:])
        if not sample_shape or math.prod(sample_shape) == 0:
            raise ValueError("each sample must contain at least one pixel")
        return pixels.reshape(pixels.shape[0], math.prod(sample_shape)), sample_shape

    def fit(self, X: object, y: object) -> "BernoulliNB":
        pixels, sample_shape = self._validate_pixels(X)
        if pixels.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = _validate_labels(y, pixels.shape[0])
        encoded = pixels > self.threshold
        class_counts = np.bincount(labels, minlength=N_CLASSES).astype(np.int64)
        foreground_counts = np.zeros((N_CLASSES, pixels.shape[1]), dtype=np.int64)
        for class_id in range(N_CLASSES):
            selected = encoded[labels == class_id]
            if selected.size:
                foreground_counts[class_id] = selected.sum(axis=0, dtype=np.int64)

        denominator = class_counts.astype(np.float64)[:, None] + 2.0 * self.alpha
        log_foreground = np.log(foreground_counts.astype(np.float64) + self.alpha)
        log_foreground -= np.log(denominator)
        background_counts = class_counts[:, None] - foreground_counts
        log_background = np.log(background_counts.astype(np.float64) + self.alpha)
        log_background -= np.log(denominator)
        class_log_prior = np.log(class_counts.astype(np.float64) + self.alpha)
        class_log_prior -= math.log(pixels.shape[0] + N_CLASSES * self.alpha)

        self.sample_shape_ = sample_shape
        self.n_features_in_ = int(pixels.shape[1])
        self.class_count_ = class_counts
        self.class_log_prior_ = class_log_prior
        self.class_prior_ = np.exp(class_log_prior)
        self.foreground_count_ = foreground_counts
        self.feature_log_foreground_prob_ = log_foreground
        self.feature_log_background_prob_ = log_background
        self.feature_prob_ = np.exp(log_foreground)
        self.feature_background_prob_ = np.exp(log_background)
        self.feature_state_count_ = np.stack(
            (background_counts, foreground_counts), axis=-1
        )
        self.feature_log_prob_ = np.stack((log_background, log_foreground), axis=-1)
        self.feature_probabilities_ = np.exp(self.feature_log_prob_)
        self._is_fitted = True
        return self

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model": type(self).__name__,
            "classes": list(range(N_CLASSES)),
            "input_kind": "grayscale pixels",
            "sample_shape": list(self.sample_shape_) if self._is_fitted else None,
            "n_features": self.n_features_in_ if self._is_fitted else None,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "class_prior_smoothing": "Laplace alpha=1 over 10 classes",
        }

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("the model has not been fitted")

    def joint_log_likelihood(self, X: object) -> np.ndarray:
        self._require_fitted()
        pixels, _ = self._validate_pixels(X)
        if pixels.shape[1] != self.n_features_in_:
            raise ValueError(f"each sample must contain {self.n_features_in_} pixels")
        encoded = pixels > self.threshold
        log_ratio = (
            self.feature_log_foreground_prob_ - self.feature_log_background_prob_
        )
        return (
            self.class_log_prior_[None, :]
            + encoded @ log_ratio.T
            + np.sum(self.feature_log_background_prob_, axis=1)[None, :]
        )

    log_joint = joint_log_likelihood
    _joint_log_likelihood = joint_log_likelihood

    def predict_log_proba(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return scores
        return scores - _logsumexp_rows(scores)[:, None]

    def predict_proba(self, X: object) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: object) -> np.ndarray:
        scores = self.joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X: object, y: object) -> float:
        pixels, _ = self._validate_pixels(X)
        labels = _validate_labels(y, pixels.shape[0])
        if labels.size == 0:
            raise ValueError("score requires at least one sample")
        return float(np.mean(self.predict(pixels) == labels))


# Descriptive aliases make imports easy to discover alongside the short names.
CategoricalNaiveBayes = CategoricalNB
BernoulliNaiveBayes = BernoulliNB


__all__ = [
    "BASE_FEATURE_EDGES",
    "BernoulliNB",
    "BernoulliNaiveBayes",
    "CategoricalNB",
    "CategoricalNaiveBayes",
    "CLASS_NODE",
    "FEATURE_CARDINALITY_BY_NAME",
    "N_CLASSES",
    "OPTIONAL_FEATURE_EDGES",
    "PIXEL_THRESHOLD",
    "SmallBN",
    "V2_FEATURE_CARDINALITIES",
    "V2_FEATURE_NAMES",
]
