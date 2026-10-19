"""Fixed course-facing Bayesian network and compatible legacy feature tools.

``extract_features`` and ``BayesNetClassifier`` are the public twelve-feature
course API. ``extract_legacy_features`` and ``LegacyBayesNetClassifier`` retain
the original ten-feature implementation for historical comparisons. The
module-level ``FEATURE_NAMES`` constants remain the legacy schema; the public
schema is named by ``COURSE_FEATURE_NAMES``.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


FEATURE_NAMES = ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J")
FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 4, 5, 4)

_ASPECT_CUTS = (0.45, 0.65, 0.85)
_SIGNED_MASS_CUTS = (-0.15, 0.0, 0.15)
_CENTER_MASS_CUTS = (0.25, 0.40, 0.55)
_FOREGROUND_THRESHOLD = 64
_MIN_COMPONENT_AREA = 3

_EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)
_EIGHT_CONNECTED.setflags(write=False)
_FOUR_CONNECTED = np.array(
    ((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8
)
_FOUR_CONNECTED.setflags(write=False)

# Clockwise, beginning at the upper-left neighbor.
_RING_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
)

_EMPTY_FEATURES = np.array((0, 2, 2, 0, 0, 0, 0, 0, 0, 0), dtype=np.uint8)
_EMPTY_FEATURES.setflags(write=False)


def _validate_images(X: object) -> np.ndarray:
    """Return X as an array after checking the raw MNIST input contract."""
    try:
        images = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a numeric array with shape (n_samples, 784)") from exc

    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784)")
    if images.dtype.kind not in "buif":
        raise ValueError("X must contain real numeric pixel values")
    if not np.all(np.isfinite(images)):
        raise ValueError("X must contain only finite pixel values")
    if np.any(images < 0) or np.any(images > 255):
        raise ValueError("X pixel values must be in the inclusive range [0, 255]")
    return images


def _bin_continuous(value: float, cuts: tuple[float, ...]) -> int:
    """Bin a scalar with the fixed right-sided threshold convention."""
    return int(np.searchsorted(cuts, value, side="right"))


def _clean_foreground(raw_foreground: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove 8-connected foreground components with area below three pixels."""
    labels, component_count = ndimage.label(
        raw_foreground, structure=_EIGHT_CONNECTED
    )
    if component_count == 0:
        return np.zeros(raw_foreground.shape, dtype=bool), 0

    sizes = np.bincount(labels.ravel(), minlength=component_count + 1)
    keep = sizes >= _MIN_COMPONENT_AREA
    keep[0] = False
    retained_count = int(np.count_nonzero(keep))
    return keep[labels], retained_count


def _foreground_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the inclusive foreground bounds as (y0, y1, x0, x1)."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def _hole_state(mask: np.ndarray) -> int:
    """Return the frozen hole count/position code for a clean foreground crop."""
    background = np.pad(~mask, 1, mode="constant", constant_values=True)
    labels, label_count = ndimage.label(background, structure=_FOUR_CONNECTED)
    if label_count == 0:
        return 0

    outside_label = int(labels[0, 0])
    sizes = np.bincount(labels.ravel(), minlength=label_count + 1)
    hole_labels = [
        label_id
        for label_id in range(1, label_count + 1)
        if label_id != outside_label and sizes[label_id] >= 2
    ]
    if not hole_labels:
        return 0
    if len(hole_labels) >= 2:
        return 4

    hole_pixels = np.argwhere(labels[1:-1, 1:-1] == hole_labels[0])
    # Coordinates refer to pixel centers within the clean foreground bbox.
    relative_y = (float(hole_pixels[:, 0].mean()) + 0.5) / mask.shape[0]
    if relative_y < (1.0 / 3.0):
        return 1
    if relative_y < (2.0 / 3.0):
        return 2
    return 3


def _run_count(row: np.ndarray) -> int:
    """Count foreground runs in a one-dimensional Boolean row."""
    if row.size == 0:
        return 0
    starts = row & np.concatenate((np.array((True,)), ~row[:-1]))
    return int(np.count_nonzero(starts))


def _crossing_counts(mask: np.ndarray) -> tuple[int, int]:
    """Return clipped endpoint and merged branch-candidate counts."""
    if not np.any(mask):
        return 0, 0

    skeleton = skeletonize(mask, method="zhang")
    padded = np.pad(skeleton.astype(np.int16), 1, mode="constant")
    neighbors = [
        padded[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]]
        for dy, dx in _RING_OFFSETS
    ]
    ring = np.stack(neighbors, axis=0)
    degree = ring.sum(axis=0)
    endpoints = int(np.count_nonzero(skeleton & (degree == 1)))

    # The cyclic transition count is even; CN >= 3 is equivalent to >= 6
    # transitions and avoids division-rounding issues.
    transitions = np.abs(ring - np.roll(ring, shift=-1, axis=0)).sum(axis=0)
    branch_candidates = skeleton & (transitions >= 6)
    _, branch_regions = ndimage.label(
        branch_candidates, structure=_EIGHT_CONNECTED
    )
    return min(endpoints, 4), min(int(branch_regions), 3)


def _measure_image(image: np.ndarray) -> np.ndarray:
    """Extract the ten frozen discrete features from one 28 by 28 image."""
    raw_foreground = image.reshape(28, 28) > _FOREGROUND_THRESHOLD
    clean, component_count = _clean_foreground(raw_foreground)
    bounds = _foreground_bbox(clean)
    if bounds is None:
        return _EMPTY_FEATURES.copy()

    y0, y1, x0, x1 = bounds
    mask = clean[y0 : y1 + 1, x0 : x1 + 1]
    height, width = mask.shape
    gray_mass = (
        image.reshape(28, 28)[y0 : y1 + 1, x0 : x1 + 1].astype(np.float64)
        * mask
    )
    total_mass = float(gray_mass.sum())

    row_centers = (np.arange(height, dtype=np.float64) + 0.5) / height
    col_centers = (np.arange(width, dtype=np.float64) + 0.5) / width
    row_mass = gray_mass.sum(axis=1)
    col_mass = gray_mass.sum(axis=0)

    top_mass = float(row_mass[row_centers < (1.0 / 3.0)].sum())
    middle_rows = (row_centers >= (1.0 / 3.0)) & (row_centers < (2.0 / 3.0))
    middle_mass = float(row_mass[middle_rows].sum())
    bottom_mass = float(row_mass[row_centers >= (2.0 / 3.0)].sum())
    left_mass = float(col_mass[col_centers < 0.5].sum())
    right_mass = float(col_mass[col_centers >= 0.5].sum())

    aspect = width / height
    vertical_difference = (top_mass - bottom_mass) / total_mass
    horizontal_difference = (left_mass - right_mass) / total_mass
    center_ratio = middle_mass / total_mass

    upper_center = int(np.floor(0.30 * (height - 1)))
    lower_center = int(np.floor(0.70 * (height - 1)))

    def local_run_median(center: int) -> int:
        row_indices = [
            min(height - 1, max(0, center + offset))
            for offset in (-1, 0, 1)
        ]
        median = int(np.median([_run_count(mask[row]) for row in row_indices]))
        return min(median, 3)

    upper_runs = local_run_median(upper_center)
    lower_runs = local_run_median(lower_center)
    holes = _hole_state(mask)
    endpoints, branches = _crossing_counts(mask)

    return np.asarray(
        (
            _bin_continuous(aspect, _ASPECT_CUTS),
            _bin_continuous(vertical_difference, _SIGNED_MASS_CUTS),
            _bin_continuous(horizontal_difference, _SIGNED_MASS_CUTS),
            _bin_continuous(center_ratio, _CENTER_MASS_CUTS),
            upper_runs,
            lower_runs,
            holes,
            min(component_count, 3),
            endpoints,
            branches,
        ),
        dtype=np.uint8,
    )


def extract_legacy_features(X: object) -> np.ndarray:
    """Extract ten fixed discrete features from raw flattened MNIST images.

    Args:
        X: Numeric matrix with shape (n_samples, 784) and pixel values in
           the inclusive range [0, 255].

    Returns:
        A uint8 matrix with shape (n_samples, 10). Its columns follow
        FEATURE_NAMES and every value is below the corresponding
        FEATURE_CARDINALITIES entry.
    """
    images = _validate_images(X)
    features = np.empty((images.shape[0], len(FEATURE_NAMES)), dtype=np.uint8)
    for index, image in enumerate(images):
        features[index] = _measure_image(image)
    return features


# T4: fixed hand-authored discrete Bayesian network and reusable CPT engine.

_CLASS_NODE = "Y"
_N_BN_CLASSES = 10
FEATURE_PARENT_MAP = (None, None, None, None, None, None, None, None, 7, 6)
BN_NODE_NAMES = (_CLASS_NODE,) + FEATURE_NAMES
BN_DAG_EDGES = tuple((_CLASS_NODE, name) for name in FEATURE_NAMES) + (
    ("C", "E"),
    ("H", "J"),
)
_BN_LOG_FLOAT64_TINY = float(np.log(np.finfo(np.float64).tiny))


def _validate_bn_alpha(alpha: object) -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)) or not np.isscalar(alpha):
        raise ValueError("alpha must be a finite positive scalar")
    try:
        value = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("alpha must be a finite positive scalar") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("alpha must be a finite positive scalar")
    return value


def _bn_log_counts(counts: np.ndarray) -> np.ndarray:
    values = np.asarray(counts, dtype=np.float64)
    result = np.full(values.shape, -np.inf, dtype=np.float64)
    np.log(values, out=result, where=values > 0)
    return result


def _bn_probabilities_from_log(
    log_probabilities: np.ndarray, axis: int = -1
) -> np.ndarray:
    shifted = log_probabilities - np.max(
        log_probabilities, axis=axis, keepdims=True
    )
    probabilities = np.exp(np.maximum(shifted, _BN_LOG_FLOAT64_TINY))
    probabilities /= np.sum(probabilities, axis=axis, keepdims=True)
    return probabilities


def _validate_bn_labels(y: object, n_samples: int) -> np.ndarray:
    try:
        labels = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a one-dimensional array of integer labels") from exc
    if labels.ndim != 1 or labels.shape[0] != n_samples:
        raise ValueError("y must have shape (n_samples,)")
    if labels.dtype.kind not in "iuf":
        raise ValueError("y must contain integer labels from 0 through 9")
    if not np.all(np.isfinite(labels)):
        raise ValueError("y must contain only finite labels")
    if np.any(labels < 0) or np.any(labels >= _N_BN_CLASSES):
        raise ValueError("y labels must be in the range 0..9")
    if np.any(labels != np.floor(labels)):
        raise ValueError("y labels must be integers")
    return labels.astype(np.int64, copy=False)


def _validate_discrete_features(
    F: object, cardinalities: tuple[int, ...]
) -> np.ndarray:
    try:
        features = np.asarray(F)
    except (TypeError, ValueError) as exc:
        raise ValueError("F must be a numeric matrix of discrete states") from exc
    if features.ndim != 2 or features.shape[1] != len(cardinalities):
        raise ValueError(f"F must have shape (n_samples, {len(cardinalities)})")
    if features.dtype.kind not in "iuf":
        raise ValueError("F must contain integer-valued discrete states")
    if not np.all(np.isfinite(features)):
        raise ValueError("F must contain only finite states")
    if np.any(features != np.floor(features)):
        raise ValueError("F states must be integers")
    for index, cardinality in enumerate(cardinalities):
        if np.any(features[:, index] < 0) or np.any(
            features[:, index] >= cardinality
        ):
            raise ValueError(
                f"F column {index} must be in the range 0..{cardinality - 1}"
            )
    return features.astype(np.int64, copy=False)


class _DiscreteCPTModel:
    """Manual CPT estimator for a fixed discrete DAG with observed class labels.

    parent_map[i] is None or the index of one additional feature parent for
    feature i. The class Y is an implicit parent of every feature. No graph
    search or structure learning is performed.
    """

    def __init__(
        self,
        cardinalities: tuple[int, ...],
        parent_map: tuple[int | None, ...],
        alpha: float = 1.0,
    ) -> None:
        try:
            cards = tuple(cardinalities)
            parents = tuple(parent_map)
        except TypeError as exc:
            raise ValueError("cardinalities and parent_map must be sequences") from exc
        if not cards or any(
            isinstance(card, (bool, np.bool_))
            or not isinstance(card, (int, np.integer))
            or int(card) < 2
            for card in cards
        ):
            raise ValueError("each feature cardinality must be an integer >= 2")
        cards = tuple(int(card) for card in cards)
        if len(parents) != len(cards):
            raise ValueError("parent_map must have one entry per feature")
        normalized_parents: list[int | None] = []
        for child, parent in enumerate(parents):
            if parent is None:
                normalized_parents.append(None)
                continue
            if (
                isinstance(parent, (bool, np.bool_))
                or not isinstance(parent, (int, np.integer))
            ):
                raise ValueError("each feature parent must be None or an integer index")
            parent = int(parent)
            if parent < 0 or parent >= len(cards) or parent == child:
                raise ValueError(
                    "feature parent index is out of range or self-referential"
                )
            normalized_parents.append(parent)
        parents = tuple(normalized_parents)

        for start in range(len(parents)):
            visited: set[int] = set()
            current = start
            while parents[current] is not None:
                current = int(parents[current])
                if current in visited:
                    raise ValueError("parent_map must describe an acyclic graph")
                visited.add(current)

        self.cardinalities = cards
        self.parent_map = parents
        self.alpha = _validate_bn_alpha(alpha)
        self.classes_ = np.arange(_N_BN_CLASSES, dtype=np.int64)
        self._is_fitted = False

    def _validate_features(self, F: object) -> np.ndarray:
        return _validate_discrete_features(F, self.cardinalities)

    def fit(self, F: object, y: object) -> "_DiscreteCPTModel":
        features = self._validate_features(F)
        if features.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = _validate_bn_labels(y, features.shape[0])
        class_counts = np.bincount(labels, minlength=_N_BN_CLASSES).astype(
            np.int64, copy=False
        )
        log_alpha = float(np.log(self.alpha))
        log_prior_denominator = np.logaddexp(
            np.log(features.shape[0]), np.log(float(_N_BN_CLASSES)) + log_alpha
        )
        class_log_prior = (
            np.logaddexp(_bn_log_counts(class_counts), log_alpha)
            - log_prior_denominator
        )

        cpt_counts: list[np.ndarray] = []
        context_counts: list[np.ndarray] = []
        cpt_log_probabilities: list[np.ndarray] = []
        cpt_probabilities: list[np.ndarray] = []
        for feature_index, cardinality in enumerate(self.cardinalities):
            parent = self.parent_map[feature_index]
            if parent is None:
                counts = np.zeros(
                    (_N_BN_CLASSES, cardinality), dtype=np.int64
                )
                contexts = class_counts.copy()
                for class_id in range(_N_BN_CLASSES):
                    selected = features[labels == class_id, feature_index]
                    if selected.size:
                        counts[class_id] = np.bincount(
                            selected, minlength=cardinality
                        )
            else:
                parent_cardinality = self.cardinalities[parent]
                counts = np.zeros(
                    (_N_BN_CLASSES, parent_cardinality, cardinality),
                    dtype=np.int64,
                )
                contexts = np.zeros(
                    (_N_BN_CLASSES, parent_cardinality), dtype=np.int64
                )
                for class_id in range(_N_BN_CLASSES):
                    selected_rows = labels == class_id
                    parent_values = features[selected_rows, parent]
                    feature_values = features[selected_rows, feature_index]
                    if parent_values.size:
                        contexts[class_id] = np.bincount(
                            parent_values, minlength=parent_cardinality
                        )
                        joint_indices = parent_values * cardinality + feature_values
                        counts[class_id] = np.bincount(
                            joint_indices,
                            minlength=parent_cardinality * cardinality,
                        ).reshape(parent_cardinality, cardinality)

            log_denominator = np.logaddexp(
                _bn_log_counts(contexts)[..., None],
                np.log(float(cardinality)) + log_alpha,
            )
            log_probabilities = (
                np.logaddexp(_bn_log_counts(counts), log_alpha)
                - log_denominator
            )
            probabilities = _bn_probabilities_from_log(log_probabilities, axis=-1)
            cpt_counts.append(counts)
            context_counts.append(contexts)
            cpt_log_probabilities.append(log_probabilities)
            cpt_probabilities.append(probabilities)

        cell_count = _N_BN_CLASSES
        free_parameter_count = _N_BN_CLASSES - 1
        for feature_index, cardinality in enumerate(self.cardinalities):
            parent = self.parent_map[feature_index]
            parent_contexts = 1 if parent is None else self.cardinalities[parent]
            cell_count += _N_BN_CLASSES * parent_contexts * cardinality
            free_parameter_count += (
                _N_BN_CLASSES * parent_contexts * (cardinality - 1)
            )

        self.class_count_ = class_counts
        self.class_log_prior_ = class_log_prior
        self.class_prior_ = _bn_probabilities_from_log(class_log_prior, axis=0)
        self.cpt_counts_ = tuple(cpt_counts)
        self.context_counts_ = tuple(context_counts)
        self.cpt_log_probabilities_ = tuple(cpt_log_probabilities)
        self.cpt_probabilities_ = tuple(cpt_probabilities)
        self.cpt_cell_count_ = int(cell_count)
        self.cpt_free_parameter_count_ = int(free_parameter_count)
        self._is_fitted = True
        return self

    def score(self, F: object) -> np.ndarray:
        """Return log P(Y, F) for each row and class column 0 through 9."""
        if not self._is_fitted:
            raise RuntimeError("the CPT model has not been fitted")
        features = self._validate_features(F)
        n_samples = features.shape[0]
        scores = np.broadcast_to(
            self.class_log_prior_, (n_samples, _N_BN_CLASSES)
        ).copy()
        if n_samples == 0:
            return scores

        class_indices = np.arange(_N_BN_CLASSES, dtype=np.int64)[None, :]
        for feature_index, parent in enumerate(self.parent_map):
            state_values = features[:, feature_index, None]
            if parent is None:
                contribution = self.cpt_log_probabilities_[feature_index][
                    :, features[:, feature_index]
                ].T
            else:
                parent_values = features[:, parent, None]
                contribution = self.cpt_log_probabilities_[feature_index][
                    class_indices, parent_values, state_values
                ]
            scores += contribution
        return scores


class LegacyBayesNetClassifier:
    """Frozen ten-feature course baseline, retained for explicit comparisons."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = _validate_bn_alpha(alpha)
        self.classes_ = np.arange(_N_BN_CLASSES, dtype=np.int64)
        self.feature_names_ = FEATURE_NAMES
        self.feature_cardinalities_ = FEATURE_CARDINALITIES
        self.feature_parent_map_ = FEATURE_PARENT_MAP
        self.node_names_ = BN_NODE_NAMES
        self.edges_ = BN_DAG_EDGES
        self._is_fitted = False

    def fit(self, X, y):
        features = extract_legacy_features(X)
        if features.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        labels = _validate_bn_labels(y, features.shape[0])
        cpt_model = _DiscreteCPTModel(
            cardinalities=FEATURE_CARDINALITIES,
            parent_map=FEATURE_PARENT_MAP,
            alpha=self.alpha,
        ).fit(features, labels)
        self.cpt_model_ = cpt_model
        self.class_count_ = cpt_model.class_count_
        self.class_prior_ = cpt_model.class_prior_
        self.class_log_prior_ = cpt_model.class_log_prior_
        self.cpt_cell_count_ = cpt_model.cpt_cell_count_
        self.cpt_free_parameter_count_ = cpt_model.cpt_free_parameter_count_
        self._is_fitted = True
        return self

    def predict(self, X):
        scores = self._joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """Return stable, normalized posterior probabilities in class order 0..9."""
        scores = self._joint_log_likelihood(X)
        if scores.shape[0] == 0:
            return np.empty((0, _N_BN_CLASSES), dtype=np.float64)
        return _bn_probabilities_from_log(scores, axis=1)

    def _joint_log_likelihood(self, X) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("the classifier has not been fitted")
        features = extract_legacy_features(X)
        return self.cpt_model_.score(features)


def _load_integrated_classifier():
    """Load the final adapter by absolute path without package/cwd assumptions."""

    import importlib.util
    import sys
    from pathlib import Path

    module_name = "_assignment2_final_model_for_course"
    model_path = Path(__file__).resolve().parent / "models" / "fixed12_bn.py"
    cached = sys.modules.get(module_name)
    if cached is not None and Path(cached.__file__).resolve() == model_path:
        return cached.IntegratedBayesNetClassifier
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load integrated Bayesian network at {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module.IntegratedBayesNetClassifier


class BayesNetClassifier:
    """Public course model: raw pixels and the fixed twelve-feature BN."""

    def __init__(self, alpha: float = 1.0):
        self._integrated_model = _load_integrated_classifier()(alpha=alpha)
        self.alpha = self._integrated_model.alpha

    def __getattr__(self, name):
        model = self.__dict__.get("_integrated_model")
        if model is not None and hasattr(model, name):
            return getattr(model, name)
        raise AttributeError(name)

    def fit(self, X, y):
        self._integrated_model.fit(X, y)
        return self

    def predict(self, X):
        return self._integrated_model.predict(X)

    def predict_proba(self, X):
        return self._integrated_model.predict_proba(X)

    def predict_log_proba(self, X):
        return self._integrated_model.predict_log_proba(X)

    def _joint_log_likelihood(self, X):
        return self._integrated_model.joint_log_likelihood(X)

    def score(self, X, y):
        return self._integrated_model.score(X, y)


def extract_features(X: object) -> np.ndarray:
    """Return the public fixed twelve-feature states from raw MNIST pixels.

    The module-level ``FEATURE_NAMES`` and ``FEATURE_CARDINALITIES`` remain
    the frozen ten-feature metadata for explicit legacy compatibility.
    ``COURSE_FEATURE_NAMES`` and ``COURSE_FEATURE_CARDINALITIES`` describe
    this public extractor and the default :class:`BayesNetClassifier`.
    """
    adapter = _load_integrated_classifier()(alpha=1.0)
    return adapter.transform_features(X)


COURSE_FEATURE_NAMES = (
    "A", "V", "L", "K", "Ru", "Rl", "H", "BU", "BL", "DU", "DL", "MX"
)
COURSE_FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5)
