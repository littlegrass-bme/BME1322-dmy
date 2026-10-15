"""The drawing-to-28×28 boundary shared by recognition and sample capture."""

from __future__ import annotations

import numpy as np
from PIL import Image


CANVAS_SIZE = 280
MODEL_SIZE = 28
MODEL_MAX_STROKE = 20
TRANSFORM_VERSION = "ui-shared-prepared28-v1"


def prepare_model_input(drawing: Image.Image | np.ndarray) -> np.ndarray | None:
    """Fit a grayscale drawing into the frozen 28×28 MNIST model boundary.

    This is the existing UI adapter unchanged: it preserves aspect ratio,
    limits the longest side to 20 pixels, and centers on a black canvas.
    The returned image is raw uint8 with shape ``(1, 784)``.
    """

    if isinstance(drawing, Image.Image):
        grayscale = drawing.convert("L")
    else:
        values = np.asarray(drawing)
        if values.ndim != 2:
            raise ValueError("drawing must be a two-dimensional grayscale image")
        if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
            raise ValueError("drawing must contain finite numeric grayscale values")
        if values.size and (np.any(values < 0) or np.any(values > 255)):
            raise ValueError("drawing values must be in the range 0..255")
        grayscale = Image.fromarray(values.astype(np.uint8, copy=False))

    bounds = grayscale.getbbox()
    if bounds is None:
        return None
    crop = grayscale.crop(bounds)
    width, height = crop.size
    if width <= 0 or height <= 0:
        return None

    scale = MODEL_MAX_STROKE / max(width, height)
    resized_width = max(1, min(MODEL_MAX_STROKE, int(round(width * scale))))
    resized_height = max(1, min(MODEL_MAX_STROKE, int(round(height * scale))))
    resized = crop.resize(
        (resized_width, resized_height), resample=Image.Resampling.LANCZOS
    )
    fitted = Image.new("L", (MODEL_SIZE, MODEL_SIZE), color=0)
    left = (MODEL_SIZE - resized_width) // 2
    top = (MODEL_SIZE - resized_height) // 2
    fitted.paste(resized, (left, top))
    return np.asarray(fitted, dtype=np.uint8).reshape(1, MODEL_SIZE * MODEL_SIZE)


__all__ = (
    "CANVAS_SIZE",
    "MODEL_MAX_STROKE",
    "MODEL_SIZE",
    "TRANSFORM_VERSION",
    "prepare_model_input",
)
