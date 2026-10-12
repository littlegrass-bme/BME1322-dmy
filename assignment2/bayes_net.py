"""Frozen, stateless MNIST feature extraction for the small Bayesian network.

The classifier is added in a later project stage. This module currently exposes
only the feature metadata and extract_features(X).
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


def extract_features(X: object) -> np.ndarray:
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
