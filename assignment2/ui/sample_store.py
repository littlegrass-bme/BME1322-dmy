"""Atomic, validated persistence for user-labeled 28x28 digit drawings.

Only grayscale PNGs and their labels are stored here.  The module never reads
MNIST files or creates its default directory during import or load.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError


DEFAULT_MANUAL_DIR = Path(__file__).resolve().parents[1] / "manual"
CSV_FIELDS = ("sample_id", "image_path", "label", "created_utc")
_SAMPLE_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_X = np.empty((0, 784), dtype=np.uint8)
_EMPTY_Y = np.empty((0,), dtype=np.int64)


class ManualDataError(ValueError):
    """Raised when a manual-data sample or its on-disk record is invalid."""


def _label_value(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ManualDataError("label must be an integer from 0 through 9")
    label = int(value)
    if not 0 <= label <= 9:
        raise ManualDataError("label must be an integer from 0 through 9")
    return label


def _validated_pixels(X: object) -> tuple[np.ndarray, str]:
    if not isinstance(X, np.ndarray):
        raise ManualDataError("X must be a NumPy uint8 array with shape (1, 784)")
    if X.shape != (1, 784):
        raise ManualDataError("X must have shape (1, 784)")
    if X.dtype != np.dtype(np.uint8):
        raise ManualDataError("X must have dtype uint8 with pixel values in 0..255")
    pixels = np.ascontiguousarray(X.reshape(28, 28))
    if not np.any(pixels):
        raise ManualDataError("blank drawings cannot be saved")
    sample_id = hashlib.sha256(pixels.tobytes(order="C")).hexdigest()
    return pixels, sample_id


def _manual_root(manual_dir: str | os.PathLike[str] | None, *, create: bool) -> Path:
    candidate = DEFAULT_MANUAL_DIR if manual_dir is None else Path(manual_dir).expanduser()
    try:
        root = candidate.resolve(strict=False)
        if create:
            root.mkdir(parents=True, exist_ok=True)
            root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ManualDataError(f"cannot access manual-data directory: {exc}") from exc
    if root.exists() and not root.is_dir():
        raise ManualDataError("manual-data path must be a directory")
    return root


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_inside(path: Path, root: Path, *, description: str) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ManualDataError(f"{description} is missing or inaccessible: {path}") from exc
    if not _is_within(resolved, root):
        raise ManualDataError(f"{description} resolves outside the manual-data directory")
    return resolved


def _images_directory(root: Path, *, create: bool) -> Path:
    images = root / "images"
    try:
        if create:
            images.mkdir(exist_ok=True)
        elif not images.exists():
            raise ManualDataError("a referenced manual image directory is missing")
        resolved = images.resolve(strict=True)
    except ManualDataError:
        raise
    except (OSError, RuntimeError) as exc:
        raise ManualDataError(f"cannot access manual images directory: {exc}") from exc
    if not _is_within(resolved, root) or not resolved.is_dir():
        raise ManualDataError("images directory must remain inside the manual-data directory")
    return resolved


def _utc_timestamp(value: str) -> str:
    if not value:
        raise ManualDataError("created_utc must not be empty")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError as exc:
        raise ManualDataError("created_utc must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ManualDataError("created_utc must include a UTC timezone")
    return value


def _read_valid_rows(root: Path) -> list[dict[str, str]]:
    """Read and verify every CSV row and image; missing CSV means no samples."""
    if not root.exists():
        return []
    csv_path = root / "labels.csv"
    if csv_path.is_symlink() and not csv_path.exists():
        raise ManualDataError("labels.csv is a broken symlink")
    if not csv_path.exists():
        return []
    csv_path = _resolve_inside(csv_path, root, description="labels.csv")
    if not csv_path.is_file():
        raise ManualDataError("labels.csv must be a regular file")

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                raise ManualDataError(f"labels.csv header must be {','.join(CSV_FIELDS)}")
            rows: list[dict[str, str]] = []
            seen: set[str] = set()
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(row.get(field) is None for field in CSV_FIELDS):
                    raise ManualDataError(f"labels.csv row {row_number} has the wrong number of columns")
                sample_id = row["sample_id"]
                if not _SAMPLE_ID_PATTERN.fullmatch(sample_id):
                    raise ManualDataError(f"labels.csv row {row_number} has an invalid sample_id")
                if sample_id in seen:
                    raise ManualDataError(f"labels.csv contains duplicate sample_id {sample_id}")
                seen.add(sample_id)
                expected_path = f"images/{sample_id}.png"
                if row["image_path"] != expected_path:
                    raise ManualDataError(f"labels.csv row {row_number} has an unsafe or invalid image_path")
                try:
                    label = int(row["label"])
                except (TypeError, ValueError) as exc:
                    raise ManualDataError(f"labels.csv row {row_number} has an invalid label") from exc
                if str(label) != row["label"] or not 0 <= label <= 9:
                    raise ManualDataError(f"labels.csv row {row_number} has an invalid label")
                _utc_timestamp(row["created_utc"])

                image_path = root / "images" / f"{sample_id}.png"
                image_path = _resolve_inside(image_path, root, description=f"image in row {row_number}")
                try:
                    with Image.open(image_path) as image:
                        if image.format != "PNG" or image.mode != "L" or image.size != (28, 28):
                            raise ManualDataError(
                                f"image in row {row_number} must be a 28x28 grayscale L PNG"
                            )
                        image.load()
                        pixels = np.asarray(image, dtype=np.uint8)
                except ManualDataError:
                    raise
                except (OSError, UnidentifiedImageError) as exc:
                    raise ManualDataError(f"image in row {row_number} is not a readable PNG") from exc
                digest = hashlib.sha256(np.ascontiguousarray(pixels).tobytes(order="C")).hexdigest()
                if digest != sample_id:
                    raise ManualDataError(f"image in row {row_number} does not match its sample_id")
                rows.append({field: row[field] for field in CSV_FIELDS})
    except ManualDataError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ManualDataError(f"cannot read labels.csv: {exc}") from exc
    return rows


def load_manual_data(
    manual_dir: str | os.PathLike[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load validated samples in CSV order without creating any files."""
    root = _manual_root(manual_dir, create=False)
    rows = _read_valid_rows(root)
    if not rows:
        return _EMPTY_X.copy(), _EMPTY_Y.copy()

    images_dir = _images_directory(root, create=False)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for row in rows:
        image_path = _resolve_inside(
            images_dir / f"{row['sample_id']}.png", root, description="manual image"
        )
        with Image.open(image_path) as image:
            image.load()
            images.append(np.asarray(image, dtype=np.uint8).reshape(784).copy())
        labels.append(int(row["label"]))
    return np.stack(images).astype(np.uint8, copy=False), np.asarray(labels, dtype=np.int64)


def _write_csv_atomically(root: Path, rows: list[dict[str, str]]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".labels-", suffix=".tmp", dir=root)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, root / "labels.csv")
    finally:
        if temp_path.exists():
            temp_path.unlink()


def save_manual_sample(
    X: object,
    label: object,
    manual_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Atomically save one nonblank 28x28 drawing and its label.

    Identical pixels and label are idempotent.  Identical pixels with a
    different label are rejected so an existing annotation is never changed.
    """
    pixels, sample_id = _validated_pixels(X)
    label_value = _label_value(label)
    root = _manual_root(manual_dir, create=True)
    rows = _read_valid_rows(root)
    for row in rows:
        if row["sample_id"] == sample_id:
            if int(row["label"]) != label_value:
                raise ManualDataError("this image is already saved with a different label")
            return {
                "sample_id": sample_id,
                "image_path": f"images/{sample_id}.png",
                "label": label_value,
                "created_utc": row["created_utc"],
                "saved": False,
                "sample_count": len(rows),
            }

    images_dir = _images_directory(root, create=True)
    image_path = images_dir / f"{sample_id}.png"
    if image_path.is_symlink() and not image_path.exists():
        raise ManualDataError("target image is a broken symlink")
    if image_path.exists():
        existing_path = _resolve_inside(image_path, root, description="orphan image")
        try:
            with Image.open(existing_path) as existing:
                if existing.format != "PNG" or existing.mode != "L" or existing.size != (28, 28):
                    raise ManualDataError("an orphan image at this sample_id has invalid format")
                existing.load()
                existing_pixels = np.asarray(existing, dtype=np.uint8)
        except ManualDataError:
            raise
        except (OSError, UnidentifiedImageError) as exc:
            raise ManualDataError("an orphan image at this sample_id is unreadable") from exc
        if hashlib.sha256(np.ascontiguousarray(existing_pixels).tobytes(order="C")).hexdigest() != sample_id:
            raise ManualDataError("an orphan image at this sample_id has different pixels")
    else:
        fd, temp_name = tempfile.mkstemp(prefix=f".{sample_id}-", suffix=".tmp", dir=images_dir)
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            Image.fromarray(pixels).save(temp_path, format="PNG")
            os.replace(temp_path, image_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    created_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    record = {
        "sample_id": sample_id,
        "image_path": f"images/{sample_id}.png",
        "label": str(label_value),
        "created_utc": created_utc,
    }
    _write_csv_atomically(root, [*rows, record])
    return {
        "sample_id": sample_id,
        "image_path": record["image_path"],
        "label": label_value,
        "created_utc": created_utc,
        "saved": True,
        "sample_count": len(rows) + 1,
    }


__all__ = [
    "CSV_FIELDS",
    "DEFAULT_MANUAL_DIR",
    "ManualDataError",
    "load_manual_data",
    "save_manual_sample",
]
