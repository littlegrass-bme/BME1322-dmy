"""Immutable image and provenance records for manually labeled UI drawings."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError

from assignment2.ui import sample_store as manual_data


class CaptureConflictError(manual_data.ManualDataError):
    """Raised rather than replacing an existing UI capture with other data."""


def _pixel_hash(pixels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes(order="C")).hexdigest()


def pixel_sha256(pixels: object, *, expected_shape: tuple[int, int]) -> str:
    """Hash grayscale uint8 pixel values, independent of image file encoding."""

    values = np.asarray(pixels)
    if values.shape != expected_shape or values.dtype != np.dtype(np.uint8):
        raise ValueError(f"像素必须是 {expected_shape[0]}×{expected_shape[1]} 灰度 uint8")
    return _pixel_hash(values)


def _gray_pixels(image: object, *, size: int, name: str) -> np.ndarray:
    if isinstance(image, Image.Image):
        if image.mode != "L" or image.size != (size, size):
            raise ValueError(f"{name} 必须是 {size}×{size} 灰度图")
        values = np.asarray(image, dtype=np.uint8)
    else:
        values = np.asarray(image)
        if values.shape in ((1, size * size), (size * size,)):
            values = values.reshape(size, size)
        if values.shape != (size, size) or values.dtype != np.dtype(np.uint8):
            raise ValueError(f"{name} 必须是 {size}×{size} 灰度 uint8")
    return np.ascontiguousarray(values, dtype=np.uint8).copy()


def _manual_root(manual_dir: str | os.PathLike[str] | None) -> Path:
    candidate = (
        manual_data.DEFAULT_MANUAL_DIR
        if manual_dir is None
        else Path(manual_dir).expanduser()
    )
    try:
        root = candidate.resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise manual_data.ManualDataError("无法访问样本保存目录") from exc
    if not root.is_dir():
        raise manual_data.ManualDataError("样本保存路径必须是目录")
    return root


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _child_directory(root: Path, parent: Path, name: str) -> Path:
    candidate = parent / name
    if candidate.is_symlink():
        raise manual_data.ManualDataError("样本目录中不允许符号链接")
    try:
        candidate.mkdir(exist_ok=True)
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise manual_data.ManualDataError("无法创建样本诊断目录") from exc
    if not _is_within(resolved, root) or not resolved.is_dir():
        raise manual_data.ManualDataError("样本诊断目录必须留在样本保存目录内")
    return resolved


def _write_png(path: Path, pixels: np.ndarray) -> None:
    with path.open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _read_png(path: Path, *, size: int) -> np.ndarray:
    if path.is_symlink() or not path.is_file():
        raise CaptureConflictError("已有诊断记录不完整，未覆盖原文件")
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (size, size):
                raise CaptureConflictError("已有诊断图像格式不同，未覆盖原文件")
            image.load()
            return np.asarray(image, dtype=np.uint8).copy()
    except (OSError, UnidentifiedImageError) as exc:
        raise CaptureConflictError("已有诊断图像无法读取，未覆盖原文件") from exc


def _without_timestamps(value: Any) -> Any:
    """Ignore observation times when deciding whether a capture is a retry."""

    if isinstance(value, dict):
        return {
            key: _without_timestamps(item)
            for key, item in value.items()
            if key not in {"created_utc", "recognized_utc"}
        }
    if isinstance(value, list):
        return [_without_timestamps(item) for item in value]
    return value


def _check_existing_capture(
    target: Path,
    *,
    root: Path,
    expected_record: Mapping[str, Any],
    raw: np.ndarray,
    normalized: np.ndarray,
) -> None:
    if target.is_symlink() or not target.is_dir():
        raise CaptureConflictError("该样本路径已被占用，未覆盖原文件")
    try:
        resolved_target = target.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CaptureConflictError("已有诊断记录无法访问，未覆盖原文件") from exc
    if not _is_within(resolved_target, root):
        raise CaptureConflictError("已有诊断目录指向样本保存目录之外，未覆盖原文件")

    existing_raw = _read_png(resolved_target / "raw280.png", size=280)
    existing_normalized = _read_png(resolved_target / "normalized28.png", size=28)
    if not np.array_equal(existing_raw, raw) or not np.array_equal(
        existing_normalized, normalized
    ):
        raise CaptureConflictError("已有诊断图像内容不同，未覆盖原文件")

    record_path = resolved_target / "record.json"
    if record_path.is_symlink() or not record_path.is_file():
        raise CaptureConflictError("已有诊断记录不完整，未覆盖原文件")
    try:
        existing_record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CaptureConflictError("已有诊断记录无法读取，未覆盖原文件") from exc
    if _without_timestamps(existing_record) != _without_timestamps(dict(expected_record)):
        raise CaptureConflictError("该图像已有不同标签或识别记录，未覆盖原文件")


def save_ui_capture(
    raw280: object,
    prepared28: object,
    normalized28: object,
    label: object,
    metadata: Mapping[str, Any],
    *,
    manual_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Save a true label plus immutable raw, prepared, normalized, and UI metadata.

    The canonical 28×28 image and ``labels.csv`` are written by
    :func:`manual_data.save_manual_sample`. Diagnostic files are then staged
    together and published as one directory without replacing an existing
    capture. A failed diagnostic write leaves the canonical sample intact so
    the same call can be retried safely.
    """

    if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)):
        raise ValueError("真实数字标签必须是 0 至 9 的整数")
    label_value = int(label)
    if not 0 <= label_value <= 9:
        raise ValueError("真实数字标签必须是 0 至 9 的整数")
    raw = _gray_pixels(raw280, size=280, name="原始画板图")
    prepared = _gray_pixels(prepared28, size=28, name="28×28 识别图")
    normalized = _gray_pixels(normalized28, size=28, name="归一化图")
    if not np.any(raw) or not np.any(prepared):
        raise ValueError("空白图像不能保存")
    try:
        # Ensure metadata is JSON encodable before the canonical CSV is changed.
        metadata_value = json.loads(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("样本诊断信息格式无效") from exc
    if not isinstance(metadata_value, dict):
        raise ValueError("样本诊断信息必须是对象")

    root = _manual_root(manual_dir)
    try:
        manual_result = manual_data.save_manual_sample(
            prepared.reshape(1, 784), label_value, manual_dir=root
        )
    except manual_data.ManualDataError as exc:
        if "different label" in str(exc):
            raise CaptureConflictError("该图已保存其他标签，请检查真实数字。") from exc
        raise
    prepared_sha = str(manual_result["sample_id"])
    raw_sha = _pixel_hash(raw)
    normalized_sha = _pixel_hash(normalized)
    record: dict[str, Any] = {
        "schema_version": 1,
        "canonical_sample": {
            "sample_id": prepared_sha,
            "image_path": str(manual_result["image_path"]),
        },
        "label": label_value,
        "label_source": "user-entered",
        "role": "unassigned",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "transform_version": metadata_value.pop("transform_version", None),
        "model": metadata_value.pop("model", None),
        "images": {
            "raw280": {"path": "raw280.png", "pixel_sha256": raw_sha},
            "prepared28": {
                "path_from_manual_root": str(manual_result["image_path"]),
                "pixel_sha256": prepared_sha,
            },
            "normalized28": {
                "path": "normalized28.png",
                "pixel_sha256": normalized_sha,
            },
        },
        "measurements": metadata_value.pop("measurements", None),
        "recognition": metadata_value.pop("recognition", None),
        "diagnostics": metadata_value,
    }

    captures_dir = _child_directory(root, root, "ui_captures")
    prepared_dir = _child_directory(root, captures_dir, prepared_sha)
    target = prepared_dir / raw_sha
    if target.exists() or target.is_symlink():
        _check_existing_capture(
            target, root=root, expected_record=record,
            raw=raw, normalized=normalized,
        )
        return {
            **manual_result,
            "capture_path": str(target.relative_to(root)),
            "canonical_saved": bool(manual_result.get("saved", False)),
            "capture_saved": False,
            "idempotent": not bool(manual_result.get("saved", False)),
        }

    try:
        stage = Path(tempfile.mkdtemp(prefix=".capture-", dir=prepared_dir))
    except OSError as exc:
        raise manual_data.ManualDataError("无法创建临时诊断目录") from exc
    try:
        if not _is_within(stage.resolve(strict=True), root):
            raise manual_data.ManualDataError("临时诊断目录超出样本保存目录")
        _write_png(stage / "raw280.png", raw)
        _write_png(stage / "normalized28.png", normalized)
        _write_json(stage / "record.json", record)
        try:
            os.rename(stage, target)
            stage = Path()
        except OSError:
            if target.exists() or target.is_symlink():
                _check_existing_capture(
                    target, root=root, expected_record=record,
                    raw=raw, normalized=normalized,
                )
                return {
                    **manual_result,
                    "capture_path": str(target.relative_to(root)),
                    "canonical_saved": bool(manual_result.get("saved", False)),
                    "capture_saved": False,
                    "idempotent": not bool(manual_result.get("saved", False)),
                }
            raise
    except (OSError, ValueError) as exc:
        if isinstance(exc, manual_data.ManualDataError):
            raise
        raise manual_data.ManualDataError("诊断文件写入失败，可重试保存") from exc
    finally:
        if stage != Path() and stage.exists():
            try:
                shutil.rmtree(stage)
            except OSError:
                pass

    return {
        **manual_result,
        "capture_path": str(target.relative_to(root)),
        "canonical_saved": bool(manual_result.get("saved", False)),
        "capture_saved": True,
        "idempotent": False,
    }


__all__ = (
    "CaptureConflictError",
    "pixel_sha256",
    "save_ui_capture",
)
