from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np


ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from research_v2.preprocessing import (  # noqa: E402
    DEFAULT_TRANSFORM_CONFIG,
    TRANSFORM_VERSION,
    TransformConfig,
    normalize_image,
    transform_images,
)


class TransformConfigTests(unittest.TestCase):
    def test_config_hash_is_canonical_and_polarity_is_explicit(self) -> None:
        white = TransformConfig(polarity="white_ink")
        black = TransformConfig(polarity="black_ink")
        self.assertEqual(white.config_hash, TransformConfig().config_hash)
        self.assertNotEqual(white.config_hash, black.config_hash)
        self.assertEqual(len(white.config_hash), 64)
        self.assertEqual(white.version, TRANSFORM_VERSION)
        with self.assertRaisesRegex(ValueError, "frozen"):
            TransformConfig(max_side=19)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "polarity"):
            TransformConfig(polarity="guess")  # type: ignore[arg-type]


class NormalizeImageTests(unittest.TestCase):
    def test_output_shape_dtype_polarity_and_audit_fields(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[5:22, 12:15] = 200
        output, diagnostics = normalize_image(image)
        self.assertEqual(output.shape, (28, 28))
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(diagnostics["input_shape"], [28, 28])
        self.assertEqual(diagnostics["input_dtype"], "uint8")
        self.assertEqual(diagnostics["output_polarity"], "white_ink")
        self.assertEqual(diagnostics["transform_version"], TRANSFORM_VERSION)
        self.assertEqual(diagnostics["config_hash"], DEFAULT_TRANSFORM_CONFIG.config_hash)
        self.assertEqual(diagnostics["interpolation"], "Pillow.BILINEAR")
        self.assertEqual(diagnostics["resized_shape_yx"], [20, 4])
        self.assertFalse(diagnostics["blank"])
        self.assertFalse(diagnostics["geometry_insufficient"])

    def test_black_ink_contract_matches_white_ink_after_conversion(self) -> None:
        white_ink = np.zeros((28, 28), dtype=np.uint8)
        white_ink[4:24, 8:18] = 230
        black_ink = 255 - white_ink
        expected, _ = normalize_image(white_ink, TransformConfig(polarity="white_ink"))
        actual, diagnostics = normalize_image(
            black_ink, TransformConfig(polarity="black_ink")
        )
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(diagnostics["input_polarity"], "black_ink")

    def test_blank_input_is_deterministic_empty_canvas(self) -> None:
        output, diagnostics = normalize_image(np.zeros(784, dtype=np.uint8))
        self.assertFalse(np.any(output))
        self.assertTrue(diagnostics["blank"])
        self.assertTrue(diagnostics["geometry_insufficient"])
        self.assertIsNone(diagnostics["crop_bbox_yx_inclusive"])
        self.assertEqual(diagnostics["applied_translation_yx"], None)

    def test_crop_includes_small_components_and_faint_nonzero_ink(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[10:14, 10] = 180  # retained core component
        image[1, 2] = 200  # area-one >64 component
        image[25, 26] = 25  # nonzero grayscale ink below the geometry threshold

        output, diagnostics = normalize_image(image)

        self.assertEqual(diagnostics["core_bbox_yx_inclusive"], [10, 13, 10, 10])
        self.assertEqual(diagnostics["crop_bbox_yx_inclusive"], [1, 25, 2, 26])
        self.assertTrue(diagnostics["bbox_expanded"])
        self.assertFalse(diagnostics["geometry_insufficient"])
        self.assertIsNotNone(diagnostics["output_foreground_bbox_yx_inclusive"])
        self.assertTrue(np.any(output))

    def test_no_core_does_not_drop_nonzero_pixels(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[27, 27] = 90
        output, diagnostics = normalize_image(image)
        self.assertTrue(diagnostics["geometry_insufficient"])
        self.assertFalse(diagnostics["blank"])
        self.assertEqual(diagnostics["crop_bbox_yx_inclusive"], [27, 27, 27, 27])
        self.assertTrue(np.any(output))

    def test_centroid_translation_is_clamped_without_canvas_crop(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[:, 27] = 220
        image[14, 0] = 65  # expands the crop while leaving mass at the far edge
        output, diagnostics = normalize_image(image)
        self.assertTrue(diagnostics["center_clamp_flag"])
        self.assertTrue(diagnostics["center_clamped_axes_yx"][1])
        self.assertLess(diagnostics["requested_translation_yx"][1], 0)
        self.assertEqual(diagnostics["applied_translation_yx"][1], 0)
        self.assertEqual(diagnostics["output_foreground_bbox_yx_inclusive"][2], 0)
        self.assertEqual(output.shape, (28, 28))

    def test_dimension_rounding_is_half_up_and_input_float_rounding_is_half_up(self) -> None:
        image = np.zeros((28, 28), dtype=np.float64)
        image[8:15, 4:7] = 2.5
        output, diagnostics = normalize_image(image)
        self.assertEqual(diagnostics["input_dtype"], "float64")
        self.assertEqual(diagnostics["crop_bbox_yx_inclusive"], [8, 14, 4, 6])
        self.assertEqual(diagnostics["resized_shape_yx"], [20, 9])
        self.assertTrue(np.any(output))

    def test_transform_batch_matches_individual_calls_and_preserves_order(self) -> None:
        first = np.zeros((784,), dtype=np.uint8)
        first[6 * 28 + 9] = 180
        second = np.arange(784, dtype=np.uint16).reshape(28, 28) % 256
        batch = np.stack((first, second.reshape(784)))

        result, diagnostics = transform_images(batch)
        first_result, first_diagnostics = normalize_image(first.astype(np.uint16))
        second_result, second_diagnostics = normalize_image(second.reshape(784))

        self.assertEqual(result.shape, (2, 784))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[0].reshape(28, 28), first_result)
        np.testing.assert_array_equal(result[1].reshape(28, 28), second_result)
        self.assertEqual(diagnostics, [first_diagnostics, second_diagnostics])

    def test_empty_batch_has_stable_shapes(self) -> None:
        result, diagnostics = transform_images(np.empty((0, 784), dtype=np.uint8))
        self.assertEqual(result.shape, (0, 784))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(diagnostics, [])

    def test_rejects_bad_shape_dtype_nonfinite_and_range(self) -> None:
        invalid_values = (
            np.zeros((28, 28, 1), dtype=np.uint8),
            np.zeros((1, 784), dtype=np.uint8),
            np.zeros((28, 28), dtype=bool),
            np.full((28, 28), np.nan, dtype=np.float64),
            np.full((28, 28), 256, dtype=np.int16),
        )
        for invalid in invalid_values:
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    normalize_image(invalid)

        for invalid_batch in (
            np.zeros((28, 28), dtype=np.uint8),
            np.zeros((2, 785), dtype=np.uint8),
            np.full((1, 784), -1, dtype=np.int16),
            np.full((1, 784), np.inf, dtype=np.float64),
        ):
            with self.subTest(shape=invalid_batch.shape, dtype=invalid_batch.dtype):
                with self.assertRaises(ValueError):
                    transform_images(invalid_batch)


if __name__ == "__main__":
    unittest.main()
