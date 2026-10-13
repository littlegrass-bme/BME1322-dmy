"""Deterministic V2 image normalization.

The source polarity is an explicit input contract.  This module never guesses
polarity from a split, label, or image statistics.  All coordinates and boxes
are expressed as inclusive ``(y0, y1, x0, x1)`` pixel indices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION
from scipy import ndimage


TRANSFORM_VERSION = "N1-v1"
_IMAGE_SIZE = 28
_MAX_SIDE = 20
_MASK_THRESHOLD = 64
_MIN_COMPONENT_AREA = 3
_CONFIG_HASH_SCHEMA = "bme1322-v2-transform-config-v1"


@dataclass(frozen=True)
class TransformConfig:
    """Frozen settings for the shared, deterministic V2 transform.

    Only ``polarity`` is selectable.  The remaining values are part of the
    pre-registered N definition and are validated rather than tuned here.
    The Pillow version is included in the config hash because it implements
    the fixed uint8 bilinear resampler.
    """

    polarity: Literal["white_ink", "black_ink"] = "white_ink"
    version: str = TRANSFORM_VERSION
    input_height: int = _IMAGE_SIZE
    input_width: int = _IMAGE_SIZE
    output_height: int = _IMAGE_SIZE
    output_width: int = _IMAGE_SIZE
    mask_threshold: int = _MASK_THRESHOLD
    connectivity: int = 8
    min_component_area: int = _MIN_COMPONENT_AREA
    max_side: int = _MAX_SIDE
    interpolation: str = "Pillow.BILINEAR"
    dimension_rounding: str = "half_up_floor_x_plus_0_5"
    input_rounding: str = "half_up_floor_x_plus_0_5"
    center_target_yx: tuple[float, float] = (13.5, 13.5)
    pillow_version: str = PILLOW_VERSION

    def __post_init__(self) -> None:
        if self.polarity not in ("white_ink", "black_ink"):
            raise ValueError("polarity must be 'white_ink' or 'black_ink'")
        frozen = {
            "version": (self.version, TRANSFORM_VERSION),
            "input_height": (self.input_height, _IMAGE_SIZE),
            "input_width": (self.input_width, _IMAGE_SIZE),
            "output_height": (self.output_height, _IMAGE_SIZE),
            "output_width": (self.output_width, _IMAGE_SIZE),
            "mask_threshold": (self.mask_threshold, _MASK_THRESHOLD),
            "connectivity": (self.connectivity, 8),
            "min_component_area": (self.min_component_area, _MIN_COMPONENT_AREA),
            "max_side": (self.max_side, _MAX_SIDE),
            "interpolation": (self.interpolation, "Pillow.BILINEAR"),
            "dimension_rounding": (
                self.dimension_rounding,
                "half_up_floor_x_plus_0_5",
            ),
            "input_rounding": (self.input_rounding, "half_up_floor_x_plus_0_5"),
            "center_target_yx": (self.center_target_yx, (13.5, 13.5)),
            "pillow_version": (self.pillow_version, PILLOW_VERSION),
        }
        for name, (actual, expected) in frozen.items():
            if actual != expected:
                raise ValueError(f"{name} is frozen at {expected!r}")

    @property
    def config_hash(self) -> str:
        """SHA-256 of canonical JSON containing every transform setting."""

        payload = {
            "schema": _CONFIG_HASH_SCHEMA,
            "config": asdict(self),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["center_target_yx"] = list(self.center_target_yx)
        result["config_hash"] = self.config_hash
        return result


DEFAULT_TRANSFORM_CONFIG = TransformConfig()


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _validate_config(config: TransformConfig) -> TransformConfig:
    if not isinstance(config, TransformConfig):
        raise TypeError("config must be a TransformConfig")
    return config


def _canonical_pixels(image: object) -> tuple[np.ndarray, list[int], str]:
    try:
        values = np.asarray(image)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be a numeric 28x28 image or 784-vector") from exc

    if values.shape not in ((28, 28), (784,)):
        raise ValueError(
            f"image must have shape (28, 28) or (784,), got {values.shape}"
        )
    if values.dtype.kind not in "uif":
        raise ValueError("image pixels must have a real numeric dtype")
    if not np.all(np.isfinite(values)):
        raise ValueError("image pixels must all be finite")
    if values.size and (float(values.min()) < 0.0 or float(values.max()) > 255.0):
        raise ValueError("image pixels must be in the inclusive range 0..255")

    source_shape = [int(size) for size in values.shape]
    source_dtype = str(values.dtype)
    if values.dtype.kind == "f":
        rounded = np.floor(values.astype(np.float64) + 0.5)
    else:
        rounded = values
    pixels = np.asarray(rounded, dtype=np.uint8).reshape(28, 28).copy(order="C")
    return pixels, source_shape, source_dtype


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return None
    y0, x0 = coordinates.min(axis=0)
    y1, x1 = coordinates.max(axis=0)
    return int(y0), int(y1), int(x0), int(x1)


def _bbox_list(box: tuple[int, int, int, int] | None) -> list[int] | None:
    return None if box is None else [int(value) for value in box]


def _area_filtered_core(mask: np.ndarray) -> np.ndarray:
    """Return only >64 components with eight-connected area at least three."""

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    retained = sizes >= _MIN_COMPONENT_AREA
    retained[0] = False
    return retained[labels]


def _diagnostics_base(
    *,
    config: TransformConfig,
    input_shape: list[int],
    input_dtype: str,
) -> dict[str, Any]:
    return {
        "input_shape": input_shape,
        "input_dtype": input_dtype,
        "input_polarity": config.polarity,
        "output_shape": [config.output_height, config.output_width],
        "output_dtype": "uint8",
        "output_polarity": "white_ink",
        "transform_version": config.version,
        "interpolation": config.interpolation,
        "pillow_version": config.pillow_version,
        "config": config.to_dict(),
        "config_hash": config.config_hash,
    }


def normalize_image(
    image: object,
    config: TransformConfig = DEFAULT_TRANSFORM_CONFIG,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize one 28x28 grayscale image to a centered uint8 28x28 image.

    The >64, eight-connected, area>=3 mask supplies the geometry core.  The
    resized crop uses the bbox of *all* nonzero polarity-normalized gray ink,
    so small components and faint gray pixels are not silently removed.
    """

    config = _validate_config(config)
    pixels, input_shape, input_dtype = _canonical_pixels(image)
    diagnostics = _diagnostics_base(
        config=config,
        input_shape=input_shape,
        input_dtype=input_dtype,
    )
    ink = pixels if config.polarity == "white_ink" else (255 - pixels)
    mask = ink > config.mask_threshold
    core = _area_filtered_core(mask)
    core_bbox = _bbox(core)
    crop_bbox = _bbox(ink > 0)
    blank = crop_bbox is None

    diagnostics.update(
        {
            "blank": bool(blank),
            "geometry_insufficient": bool(core_bbox is None),
            "core_bbox_yx_inclusive": _bbox_list(core_bbox),
            "crop_bbox_yx_inclusive": _bbox_list(crop_bbox),
            "bbox_expanded": bool(core_bbox != crop_bbox),
            "mask_threshold_exclusive": int(config.mask_threshold),
            "component_connectivity": int(config.connectivity),
            "min_component_area": int(config.min_component_area),
            "max_side": int(config.max_side),
            "dimension_rounding": config.dimension_rounding,
            "input_rounding": config.input_rounding,
            "center_target_yx": list(config.center_target_yx),
            "scale_factor": 0.0,
            "resized_shape_yx": [0, 0],
            "centroid_before_translation_yx": None,
            "requested_translation_yx": None,
            "applied_translation_yx": None,
            "center_clamp_flag": False,
            "center_clamped_axes_yx": [False, False],
            "output_foreground_bbox_yx_inclusive": None,
        }
    )

    output = np.zeros((config.output_height, config.output_width), dtype=np.uint8)
    if blank:
        return output, diagnostics

    assert crop_bbox is not None
    y0, y1, x0, x1 = crop_bbox
    crop = ink[y0 : y1 + 1, x0 : x1 + 1]
    crop_height, crop_width = crop.shape
    scale = float(config.max_side / max(crop_height, crop_width))
    resized_height = max(1, _round_half_up(crop_height * scale))
    resized_width = max(1, _round_half_up(crop_width * scale))

    resampling = getattr(Image, "Resampling", Image).BILINEAR
    # A two-dimensional uint8 array is inferred as mode ``L`` by Pillow.
    pil_crop = Image.fromarray(crop)
    resized = np.asarray(
        pil_crop.resize(
            (resized_width, resized_height),
            resample=resampling,
            reducing_gap=None,
        ),
        dtype=np.uint8,
    ).copy(order="C")

    weights = resized.astype(np.float64)
    total_mass = float(weights.sum(dtype=np.float64))
    if total_mass > 0.0:
        rows, columns = np.indices(resized.shape, dtype=np.float64)
        centroid_y = float((weights * rows).sum(dtype=np.float64) / total_mass)
        centroid_x = float((weights * columns).sum(dtype=np.float64) / total_mass)
    else:
        # A nonzero source crop can become all-zero only under an unexpected
        # resampler behavior.  Preserve its rectangle and center geometrically.
        centroid_y = (resized_height - 1) / 2.0
        centroid_x = (resized_width - 1) / 2.0

    target_y, target_x = config.center_target_yx
    requested_top = _round_half_up(target_y - centroid_y)
    requested_left = _round_half_up(target_x - centroid_x)
    top = min(max(requested_top, 0), config.output_height - resized_height)
    left = min(max(requested_left, 0), config.output_width - resized_width)
    clamped_axes = [top != requested_top, left != requested_left]
    output[top : top + resized_height, left : left + resized_width] = resized

    output_bbox = _bbox(output > 0)
    diagnostics.update(
        {
            "scale_factor": scale,
            "resized_shape_yx": [int(resized_height), int(resized_width)],
            "centroid_before_translation_yx": [centroid_y, centroid_x],
            "requested_translation_yx": [int(requested_top), int(requested_left)],
            "applied_translation_yx": [int(top), int(left)],
            "center_clamp_flag": bool(any(clamped_axes)),
            "center_clamped_axes_yx": clamped_axes,
            "output_foreground_bbox_yx_inclusive": _bbox_list(output_bbox),
        }
    )
    return output, diagnostics


def transform_images(
    X: object,
    config: TransformConfig = DEFAULT_TRANSFORM_CONFIG,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Normalize a batch with shape ``(n, 784)`` to ``(n, 784)`` uint8.

    The loop is intentionally sample-local, so output and diagnostics do not
    depend on batch order, batch size, labels, or split membership.
    """

    config = _validate_config(config)
    try:
        values = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a numeric matrix with shape (n, 784)") from exc
    if values.ndim != 2 or values.shape[1] != 784:
        raise ValueError(f"X must have shape (n, 784), got {values.shape}")
    if values.dtype.kind not in "uif":
        raise ValueError("X pixels must have a real numeric dtype")
    if not np.all(np.isfinite(values)):
        raise ValueError("X pixels must all be finite")
    if values.size and (float(values.min()) < 0.0 or float(values.max()) > 255.0):
        raise ValueError("X pixels must be in the inclusive range 0..255")

    transformed = np.empty((values.shape[0], 784), dtype=np.uint8)
    diagnostics: list[dict[str, Any]] = []
    for index in range(values.shape[0]):
        image, item_diagnostics = normalize_image(values[index], config)
        transformed[index] = image.reshape(784)
        diagnostics.append(item_diagnostics)
    return transformed, diagnostics
