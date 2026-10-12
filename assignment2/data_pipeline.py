"""MNIST loading and deterministic fit/validation splitting for Assignment 2.

Importing this module does not read the dataset or write files. The validation
API deliberately returns only the official training split partitioned into fit
and validation arrays. The official test split is loaded only by the separate,
explicit :func:`load_official_test` function.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

import numpy as np


DEFAULT_SEED = 2026
FIT_SAMPLES = 50_000
VALIDATION_SAMPLES = 10_000
OFFICIAL_TEST_SAMPLES = 10_000
N_CLASSES = 10
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_PIXELS = IMAGE_HEIGHT * IMAGE_WIDTH

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = _PROJECT_ROOT / "assignment2-data" / "mnist"

_EXPECTED_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_EXPECTED_SHAPES = {
    "train_images": (60_000, IMAGE_HEIGHT, IMAGE_WIDTH),
    "train_labels": (60_000,),
    "test_images": (OFFICIAL_TEST_SAMPLES, IMAGE_HEIGHT, IMAGE_WIDTH),
    "test_labels": (OFFICIAL_TEST_SAMPLES,),
}


class DatasetIntegrityError(ValueError):
    """Raised when the manifest or supplied MNIST files fail validation."""


@dataclass(frozen=True)
class ValidationData:
    """Fit and validation arrays derived only from the official train split."""

    X_fit: np.ndarray
    y_fit: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    fit_indices: np.ndarray
    validation_indices: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class OfficialTestData:
    """The official test split, loaded through an explicit API call."""

    X_test: np.ndarray
    y_test: np.ndarray
    metadata: dict[str, Any]


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the dataset directory without relying on the current directory.

    Relative explicit paths are interpreted from the project root containing
    this module. With no argument, the course-provided MNIST directory is used.
    """

    if data_dir is None:
        return DEFAULT_DATA_DIR.resolve()

    path = Path(data_dir).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path.resolve()


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest using bounded memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except FileNotFoundError as exc:
        raise DatasetIntegrityError(f"Missing MNIST manifest: {manifest_path}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetIntegrityError(f"Invalid MNIST manifest: {manifest_path}") from exc

    if not isinstance(manifest, dict) or manifest.get("name") != "MNIST":
        raise DatasetIntegrityError(f"Unexpected MNIST manifest contents: {manifest_path}")

    shape_map = manifest.get("shape")
    digest_map = manifest.get("sha256")
    if not isinstance(shape_map, dict) or not isinstance(digest_map, dict):
        raise DatasetIntegrityError("MNIST manifest must contain shape and sha256 mappings")

    for key, filename in _EXPECTED_FILES.items():
        if manifest.get(key) != filename:
            raise DatasetIntegrityError(
                f"Manifest entry {key!r} must name {filename!r}"
            )
        shape = shape_map.get(key)
        if not isinstance(shape, list) or tuple(shape) != _EXPECTED_SHAPES[key]:
            raise DatasetIntegrityError(
                f"Manifest shape for {key} is {shape!r}, "
                f"expected {list(_EXPECTED_SHAPES[key])}"
            )
        expected_digest = digest_map.get(filename)
        if not isinstance(expected_digest, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", expected_digest
        ):
            raise DatasetIntegrityError(
                f"Manifest has no valid SHA-256 for {filename}"
            )

    return manifest


def _verify_sha256(path: Path, expected_digest: str) -> str:
    if not path.is_file():
        raise DatasetIntegrityError(f"Missing MNIST data file: {path}")
    actual_digest = sha256_file(path)
    if actual_digest.lower() != expected_digest.lower():
        raise DatasetIntegrityError(
            f"SHA-256 mismatch for {path.name}: expected {expected_digest}, "
            f"got {actual_digest}"
        )
    return actual_digest


def _load_course_idx_reader(data_dir: Path):
    """Load the course loader by path and return its IDX reader."""

    loader_candidates = (
        data_dir / "mnist_loader.py",
        DEFAULT_DATA_DIR / "mnist_loader.py",
    )
    loader_path = next((candidate for candidate in loader_candidates if candidate.is_file()), None)
    if loader_path is None:
        raise DatasetIntegrityError(
            "Cannot find the course mnist_loader.py beside the data or at "
            f"{DEFAULT_DATA_DIR}"
        )

    spec = importlib.util.spec_from_file_location(
        "_assignment2_course_mnist_loader", loader_path
    )
    if spec is None or spec.loader is None:
        raise DatasetIntegrityError(f"Cannot load course IDX reader: {loader_path}")
    loader_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader_module)
    reader = getattr(loader_module, "_read_idx", None)
    if not callable(reader):
        raise DatasetIntegrityError(
            f"Course loader has no callable _read_idx function: {loader_path}"
        )
    return reader


def _load_arrays(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    if split == "train":
        image_key, label_key = "train_images", "train_labels"
    elif split == "test":
        image_key, label_key = "test_images", "test_labels"
    else:
        raise ValueError("split must be 'train' or 'test'")

    manifest = _read_manifest(data_dir)
    image_name = _EXPECTED_FILES[image_key]
    label_name = _EXPECTED_FILES[label_key]
    image_path = data_dir / image_name
    label_path = data_dir / label_name
    verified_hashes = {
        image_name: _verify_sha256(image_path, manifest["sha256"][image_name]),
        label_name: _verify_sha256(label_path, manifest["sha256"][label_name]),
    }

    read_idx = _load_course_idx_reader(data_dir)
    images = read_idx(image_path)
    labels = read_idx(label_path)
    return images, labels, verified_hashes


def _prepare_model_arrays(
    images: np.ndarray, labels: np.ndarray, split: str
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Validate IDX arrays and adapt them to the model input boundary."""

    image_key = f"{split}_images"
    label_key = f"{split}_labels"
    if image_key not in _EXPECTED_SHAPES or label_key not in _EXPECTED_SHAPES:
        raise ValueError("split must be 'train' or 'test'")

    expected_image_shape = _EXPECTED_SHAPES[image_key]
    expected_label_shape = _EXPECTED_SHAPES[label_key]
    if images.shape != expected_image_shape:
        raise DatasetIntegrityError(
            f"Unexpected {split} image shape {images.shape}; "
            f"expected {expected_image_shape}"
        )
    if labels.shape != expected_label_shape:
        raise DatasetIntegrityError(
            f"Unexpected {split} label shape {labels.shape}; "
            f"expected {expected_label_shape}"
        )
    if images.dtype != np.uint8:
        raise DatasetIntegrityError(
            f"Unexpected {split} image dtype {images.dtype}; expected uint8"
        )
    if labels.dtype != np.uint8:
        raise DatasetIntegrityError(
            f"Unexpected {split} label dtype {labels.dtype}; expected uint8 IDX data"
        )

    if images.size == 0:
        raise DatasetIntegrityError(f"The {split} image array is empty")
    pixel_min = int(images.min())
    pixel_max = int(images.max())
    if pixel_min < 0 or pixel_max > 255:
        raise DatasetIntegrityError(
            f"Unexpected {split} pixel range [{pixel_min}, {pixel_max}]"
        )

    if labels.size == 0 or int(labels.min()) < 0 or int(labels.max()) >= N_CLASSES:
        raise DatasetIntegrityError(f"{split} labels must be in the range 0-9")

    X = images.reshape(images.shape[0], IMAGE_PIXELS)
    y = labels.astype(np.int64, copy=False)
    return X, y, {"pixel_min": pixel_min, "pixel_max": pixel_max}


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    counts = np.bincount(labels, minlength=N_CLASSES)
    return {str(class_id): int(counts[class_id]) for class_id in range(N_CLASSES)}


def _indices_sha256(indices: np.ndarray) -> str:
    canonical = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def stratified_split_indices(
    labels: np.ndarray,
    *,
    validation_size: int,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Split sample indices by class using largest-remainder quotas.

    Quotas are proportional to class counts. Ties in fractional remainders are
    resolved by ascending class ID. One seeded NumPy generator shuffles each
    class in class order, then shuffles the combined fit and validation indices.
    For the full MNIST training split with ``validation_size=10_000``, each
    ideal validation quota is exactly ``N_class / 6``.
    """

    y = np.asarray(labels)
    if y.ndim != 1:
        raise ValueError(f"labels must be one-dimensional; got shape {y.shape}")
    if not np.issubdtype(y.dtype, np.integer) or np.issubdtype(y.dtype, np.bool_):
        raise ValueError(f"labels must have an integer dtype; got {y.dtype}")
    if y.size < 2:
        raise ValueError("at least two labels are required for a split")
    if int(y.min()) < 0 or int(y.max()) >= N_CLASSES:
        raise ValueError("labels must be in the range 0-9")
    if isinstance(validation_size, bool) or not isinstance(validation_size, (int, np.integer)):
        raise ValueError("validation_size must be an integer")
    validation_size = int(validation_size)
    if not 0 < validation_size < y.size:
        raise ValueError("validation_size must leave at least one fit and one validation sample")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")

    counts = np.bincount(y.astype(np.int64, copy=False), minlength=N_CLASSES)
    numerators = counts * validation_size
    quotas_array = numerators // y.size
    remainders = numerators % y.size
    extras = validation_size - int(quotas_array.sum())
    remainder_order = sorted(
        range(N_CLASSES), key=lambda class_id: (-int(remainders[class_id]), class_id)
    )
    for class_id in remainder_order[:extras]:
        quotas_array[class_id] += 1

    rng = np.random.default_rng(int(seed))
    fit_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    for class_id in range(N_CLASSES):
        class_indices = np.flatnonzero(y == class_id)
        shuffled = rng.permutation(class_indices)
        quota = int(quotas_array[class_id])
        validation_parts.append(shuffled[:quota])
        fit_parts.append(shuffled[quota:])

    fit_indices = np.concatenate(fit_parts).astype(np.int64, copy=False)
    validation_indices = np.concatenate(validation_parts).astype(np.int64, copy=False)
    fit_indices = rng.permutation(fit_indices).astype(np.int64, copy=False)
    validation_indices = rng.permutation(validation_indices).astype(np.int64, copy=False)
    quotas = {class_id: int(quotas_array[class_id]) for class_id in range(N_CLASSES)}
    return fit_indices, validation_indices, quotas


def load_validation_data(
    data_dir: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> ValidationData:
    """Load and split MNIST training data into fit and validation arrays.

    This default API reads only the official training image/label files. It
    does not load or return official test arrays. Returned images have raw
    uint8 pixels flattened to ``(n_samples, 784)``; labels are int64 vectors.
    """

    resolved_dir = resolve_data_dir(data_dir)
    images, labels, verified_hashes = _load_arrays(resolved_dir, "train")
    X_train, y_train, pixel_range = _prepare_model_arrays(images, labels, "train")
    if X_train.shape[0] != FIT_SAMPLES + VALIDATION_SAMPLES:
        raise DatasetIntegrityError(
            f"Unexpected training sample count {X_train.shape[0]}; expected "
            f"{FIT_SAMPLES + VALIDATION_SAMPLES}"
        )

    fit_indices, validation_indices, quotas = stratified_split_indices(
        y_train,
        validation_size=VALIDATION_SAMPLES,
        seed=seed,
    )
    X_fit = X_train[fit_indices]
    y_fit = y_train[fit_indices]
    X_validation = X_train[validation_indices]
    y_validation = y_train[validation_indices]

    manifest_hash = sha256_file(resolved_dir / "manifest.json")
    metadata: dict[str, Any] = {
        "dataset": "MNIST",
        "data_dir": str(resolved_dir),
        "seed": int(seed),
        "split": "stratified_fit_validation",
        "split_rule": "largest_remainder; remainder ties by ascending class; per-class and final shuffle",
        "train_samples": int(X_train.shape[0]),
        "fit_samples": int(X_fit.shape[0]),
        "validation_samples": int(X_validation.shape[0]),
        "input_shape": [IMAGE_PIXELS],
        "image_dtype": str(X_fit.dtype),
        "label_dtype": str(y_fit.dtype),
        "pixel_min": pixel_range["pixel_min"],
        "pixel_max": pixel_range["pixel_max"],
        "fit_class_counts": _class_counts(y_fit),
        "validation_class_counts": _class_counts(y_validation),
        "validation_quotas": {str(k): v for k, v in quotas.items()},
        "fit_indices_sha256": _indices_sha256(fit_indices),
        "validation_indices_sha256": _indices_sha256(validation_indices),
        "manifest_sha256": manifest_hash,
        "verified_file_sha256": verified_hashes,
    }
    return ValidationData(
        X_fit=X_fit,
        y_fit=y_fit,
        X_validation=X_validation,
        y_validation=y_validation,
        fit_indices=fit_indices,
        validation_indices=validation_indices,
        metadata=metadata,
    )


def load_official_test(data_dir: str | Path | None = None) -> OfficialTestData:
    """Explicitly load the official test split for final evaluation only."""

    resolved_dir = resolve_data_dir(data_dir)
    images, labels, verified_hashes = _load_arrays(resolved_dir, "test")
    X_test, y_test, pixel_range = _prepare_model_arrays(images, labels, "test")
    if X_test.shape[0] != OFFICIAL_TEST_SAMPLES:
        raise DatasetIntegrityError(
            f"Unexpected test sample count {X_test.shape[0]}; "
            f"expected {OFFICIAL_TEST_SAMPLES}"
        )

    return OfficialTestData(
        X_test=X_test,
        y_test=y_test,
        metadata={
            "dataset": "MNIST",
            "data_dir": str(resolved_dir),
            "split": "official_test",
            "samples": int(X_test.shape[0]),
            "input_shape": [IMAGE_PIXELS],
            "image_dtype": str(X_test.dtype),
            "label_dtype": str(y_test.dtype),
            "pixel_min": pixel_range["pixel_min"],
            "pixel_max": pixel_range["pixel_max"],
            "class_counts": _class_counts(y_test),
            "manifest_sha256": sha256_file(resolved_dir / "manifest.json"),
            "verified_file_sha256": verified_hashes,
        },
    )


def save_split_artifacts(
    data: ValidationData,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Explicitly save split indices and metadata under ``assignment2/runs``.

    No directories or files are created unless this function is called.
    Relative output paths are resolved from the project root.
    """

    if output_dir is None:
        destination = Path(__file__).resolve().parent / "runs"
    else:
        destination = Path(output_dir).expanduser()
        if not destination.is_absolute():
            destination = _PROJECT_ROOT / destination
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    seed = int(data.metadata["seed"])
    stem = f"mnist_split_seed-{seed}"
    indices_path = destination / f"{stem}.npz"
    metadata_path = destination / f"{stem}.json"
    np.savez_compressed(
        indices_path,
        fit_indices=np.asarray(data.fit_indices, dtype=np.int64),
        validation_indices=np.asarray(data.validation_indices, dtype=np.int64),
    )
    with metadata_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data.metadata, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return indices_path, metadata_path
