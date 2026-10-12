"""Fixed-label classification metrics for the Assignment 2 experiments."""

import numpy as np


_N_CLASSES = 10


def _validate_labels(values, name):
    try:
        labels = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional label array") from exc

    if labels.ndim != 1:
        raise ValueError(f"{name} must have shape (n_samples,)")
    if labels.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain integer labels from 0 through 9")
    if not np.all(np.isfinite(labels)):
        raise ValueError(f"{name} must contain only finite labels")
    if np.any(labels < 0) or np.any(labels >= _N_CLASSES):
        raise ValueError(f"{name} labels must be in the range 0..9")
    if np.any(labels != np.floor(labels)):
        raise ValueError(f"{name} labels must be integers")
    return labels.astype(np.int64, copy=False)


def compute_classification_metrics(y_true, y_pred):
    """Compute fixed 0..9 metrics and a truth-row/prediction-column matrix.

    Macro scores average the per-class scores over all ten labels. A class
    with no true or predicted examples receives zero for the corresponding
    zero-denominator metric.
    """
    truth = _validate_labels(y_true, "y_true")
    prediction = _validate_labels(y_pred, "y_pred")
    if truth.shape[0] != prediction.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")
    if truth.size == 0:
        raise ValueError("y_true and y_pred must not be empty")

    confusion_matrix = np.bincount(
        truth * _N_CLASSES + prediction, minlength=_N_CLASSES * _N_CLASSES
    ).reshape(_N_CLASSES, _N_CLASSES).astype(np.int64, copy=False)
    true_positive = np.diag(confusion_matrix).astype(np.float64, copy=False)
    support = confusion_matrix.sum(axis=1, dtype=np.int64)
    predicted_support = confusion_matrix.sum(axis=0, dtype=np.int64)

    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(_N_CLASSES, dtype=np.float64),
        where=predicted_support != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(_N_CLASSES, dtype=np.float64),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(_N_CLASSES, dtype=np.float64),
        where=(precision + recall) != 0.0,
    )

    return {
        "accuracy": float(np.trace(confusion_matrix) / truth.size),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": confusion_matrix,
        "per_class": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_support": predicted_support,
        },
    }
