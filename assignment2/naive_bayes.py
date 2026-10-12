"""Self-contained pixel Naive Bayes classifiers for MNIST-style inputs."""

import math

import numpy as np


_N_CLASSES = 10
_N_FEATURES = 784
_FLOAT64_TINY = np.finfo(np.float64).tiny
_LOG_FLOAT64_TINY = math.log(_FLOAT64_TINY)


def _validate_alpha(alpha):
    if (
        isinstance(alpha, (bool, np.bool_, str, bytes))
        or not np.isscalar(alpha)
    ):
        raise ValueError("alpha must be a finite positive scalar")
    try:
        value = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("alpha must be a finite positive scalar") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("alpha must be a finite positive scalar")
    return value


def _validate_pixels(X):
    try:
        pixels = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a rectangular numeric matrix") from exc

    if pixels.ndim != 2 or pixels.shape[1] != _N_FEATURES:
        raise ValueError("X must have shape (n_samples, 784)")
    if pixels.dtype.kind not in "iuf":
        raise TypeError("X must contain real numeric pixel values")
    if not np.all(np.isfinite(pixels)):
        raise ValueError("X must contain only finite pixel values")
    if np.any(pixels < 0) or np.any(pixels > 255):
        raise ValueError("pixel values must be in the range 0..255")
    return pixels


def _validate_labels(y, n_samples):
    try:
        labels = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a one-dimensional numeric array") from exc

    if labels.ndim != 1 or labels.shape[0] != n_samples:
        raise ValueError("y must have shape (n_samples,)")
    if labels.dtype.kind not in "iuf":
        raise TypeError("y must contain integer labels from 0 through 9")
    if not np.all(np.isfinite(labels)):
        raise ValueError("y must contain only finite labels")
    if np.any(labels < 0) or np.any(labels >= _N_CLASSES):
        raise ValueError("y labels must be in the range 0..9")
    if np.any(labels != np.floor(labels)):
        raise ValueError("y labels must be integers")
    return labels.astype(np.int64, copy=False)


def _log_counts(counts):
    values = np.asarray(counts, dtype=np.float64)
    result = np.full(values.shape, -np.inf, dtype=np.float64)
    np.log(values, out=result, where=values > 0)
    return result


def _probabilities_from_log(log_probabilities, axis=-1):
    """Convert normalized log probabilities without returning zero entries."""
    shifted = log_probabilities - np.max(
        log_probabilities, axis=axis, keepdims=True
    )
    probabilities = np.exp(np.maximum(shifted, _LOG_FLOAT64_TINY))
    probabilities /= np.sum(probabilities, axis=axis, keepdims=True)
    return probabilities


class _PixelNaiveBayesBase:
    def _initialize(self, alpha):
        self.alpha = _validate_alpha(alpha)
        self.classes_ = np.arange(_N_CLASSES, dtype=np.int64)
        self._is_fitted = False

    def fit(self, X, y):
        pixels = _validate_pixels(X)
        if pixels.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = _validate_labels(y, pixels.shape[0])
        encoded = self._encode(pixels)
        class_counts = np.bincount(labels, minlength=_N_CLASSES).astype(
            np.int64, copy=False
        )

        log_alpha = math.log(self.alpha)
        log_prior_denominator = np.logaddexp(
            math.log(pixels.shape[0]), math.log(_N_CLASSES) + log_alpha
        )
        class_log_prior = (
            np.logaddexp(_log_counts(class_counts), log_alpha)
            - log_prior_denominator
        )
        parameters = self._estimate_parameters(
            encoded, labels, class_counts, log_alpha
        )

        self.n_features_in_ = _N_FEATURES
        self.class_count_ = class_counts
        self.class_log_prior_ = class_log_prior
        self.class_prior_ = _probabilities_from_log(class_log_prior, axis=0)
        for name, value in parameters.items():
            setattr(self, name, value)
        self._is_fitted = True
        return self

    def predict(self, X):
        self._require_fitted()
        pixels = _validate_pixels(X)
        if pixels.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        scores = self._scores_from_encoded(self._encode(pixels))
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """Return normalized posterior probabilities in columns 0 through 9."""
        self._require_fitted()
        pixels = _validate_pixels(X)
        if pixels.shape[0] == 0:
            return np.empty((0, _N_CLASSES), dtype=np.float64)
        scores = self._scores_from_encoded(self._encode(pixels))
        return _probabilities_from_log(scores, axis=1)

    def _joint_log_likelihood(self, X):
        """Return per-class joint log scores; exposed for transparent diagnostics."""
        self._require_fitted()
        pixels = _validate_pixels(X)
        if pixels.shape[0] == 0:
            return np.empty((0, _N_CLASSES), dtype=np.float64)
        return self._scores_from_encoded(self._encode(pixels))

    def _require_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("the classifier has not been fitted")

    def _estimate_parameters(self, encoded, labels, class_counts, log_alpha):
        raise NotImplementedError

    def _scores_from_encoded(self, encoded):
        raise NotImplementedError


class NaiveBayesClassifier(_PixelNaiveBayesBase):
    """Bernoulli pixel Naive Bayes using the fixed threshold ``pixel > 128``."""

    def __init__(self, alpha: float = 1.0):
        self._initialize(alpha)

    def _encode(self, pixels):
        return pixels > 128

    def _estimate_parameters(self, encoded, labels, class_counts, log_alpha):
        foreground_counts = np.zeros((_N_CLASSES, _N_FEATURES), dtype=np.int64)
        for class_id in range(_N_CLASSES):
            selected = encoded[labels == class_id]
            if selected.shape[0]:
                foreground_counts[class_id] = np.count_nonzero(selected, axis=0)

        log_denominator = np.logaddexp(
            _log_counts(class_counts)[:, None], math.log(2.0) + log_alpha
        )
        log_foreground = (
            np.logaddexp(_log_counts(foreground_counts), log_alpha)
            - log_denominator
        )
        background_counts = class_counts[:, None] - foreground_counts
        log_background = (
            np.logaddexp(_log_counts(background_counts), log_alpha)
            - log_denominator
        )
        state_probabilities = _probabilities_from_log(
            np.stack((log_background, log_foreground), axis=-1), axis=-1
        )
        return {
            "foreground_count_": foreground_counts,
            "feature_log_foreground_prob_": log_foreground,
            "feature_log_background_prob_": log_background,
            "feature_prob_": state_probabilities[..., 1],
            "feature_background_prob_": state_probabilities[..., 0],
        }

    def _scores_from_encoded(self, encoded):
        foreground_log = self.feature_log_foreground_prob_
        background_log = self.feature_log_background_prob_
        log_ratio = foreground_log - background_log
        return (
            self.class_log_prior_[None, :]
            + encoded @ log_ratio.T
            + np.sum(background_log, axis=1)[None, :]
        )


class CategoricalNaiveBayesClassifier(_PixelNaiveBayesBase):
    """Categorical pixel Naive Bayes with fixed grayscale bins.

    The four states are 0, 1..63, 64..159, and 160..255.
    """

    _N_STATES = 4

    def __init__(self, alpha: float = 1.0):
        self._initialize(alpha)

    def _encode(self, pixels):
        encoded = np.empty(pixels.shape, dtype=np.uint8)
        encoded[pixels == 0] = 0
        encoded[(pixels > 0) & (pixels < 64)] = 1
        encoded[(pixels >= 64) & (pixels < 160)] = 2
        encoded[pixels >= 160] = 3
        return encoded

    def _estimate_parameters(self, encoded, labels, class_counts, log_alpha):
        state_counts = np.zeros(
            (_N_CLASSES, _N_FEATURES, self._N_STATES), dtype=np.int64
        )
        feature_offsets = (
            np.arange(_N_FEATURES, dtype=np.int64)[None, :] * self._N_STATES
        )
        for class_id in range(_N_CLASSES):
            selected = encoded[labels == class_id]
            if selected.shape[0]:
                indices = feature_offsets + selected
                state_counts[class_id] = np.bincount(
                    indices.ravel(), minlength=_N_FEATURES * self._N_STATES
                ).reshape(_N_FEATURES, self._N_STATES)

        log_denominator = np.logaddexp(
            _log_counts(class_counts)[:, None, None],
            math.log(float(self._N_STATES)) + log_alpha,
        )
        log_probabilities = (
            np.logaddexp(_log_counts(state_counts), log_alpha) - log_denominator
        )
        probabilities = _probabilities_from_log(log_probabilities, axis=-1)
        return {
            "feature_state_count_": state_counts,
            "feature_log_prob_": log_probabilities,
            "feature_prob_": probabilities,
        }

    def _scores_from_encoded(self, encoded):
        n_samples = encoded.shape[0]
        scores = np.broadcast_to(
            self.class_log_prior_, (n_samples, _N_CLASSES)
        ).copy()
        chunk_size = 8
        for start in range(0, _N_FEATURES, chunk_size):
            stop = min(start + chunk_size, _N_FEATURES)
            chunk = encoded[:, start:stop]
            log_table = self.feature_log_prob_[:, start:stop, :].transpose(1, 2, 0)
            feature_index = np.arange(stop - start, dtype=np.intp)[None, :]
            contributions = log_table[feature_index, chunk]
            scores += np.sum(contributions, axis=1)
        return scores
