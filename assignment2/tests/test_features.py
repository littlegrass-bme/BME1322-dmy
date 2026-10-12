"""Contract tests for the frozen MNIST feature extractor."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "bayes_net.py"
SPEC = importlib.util.spec_from_file_location("assignment2_bayes_net", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

FEATURE_CARDINALITIES = MODULE.FEATURE_CARDINALITIES
FEATURE_NAMES = MODULE.FEATURE_NAMES
_bin_continuous = MODULE._bin_continuous
extract_features = MODULE.extract_features


def _flatten(image: np.ndarray) -> np.ndarray:
    return image.astype(np.uint8, copy=False).reshape(1, 784)


def _ring(top: int, left: int, size: int = 5) -> np.ndarray:
    image = np.zeros((28, 28), dtype=np.uint8)
    image[top : top + size, left : left + size] = 255
    image[top + 1 : top + size - 1, left + 1 : left + size - 1] = 0
    return image


def _ring_with_stems(
    top: int, left: int, *, extend_up: bool, extend_down_to: int | None
) -> np.ndarray:
    image = _ring(top, left)
    center_x = left + 2
    if extend_up:
        image[: top + 1, center_x] = 255
    if extend_down_to is not None:
        image[top + 4 : extend_down_to + 1, center_x] = 255
    return image


class FeatureExtractorTests(unittest.TestCase):
    def test_empty_batch_and_blank_encoding(self):
        empty = extract_features(np.empty((0, 784), dtype=np.uint8))
        self.assertEqual(empty.shape, (0, 10))
        self.assertEqual(empty.dtype, np.uint8)

        blank = extract_features(np.zeros((1, 784), dtype=np.uint8))
        np.testing.assert_array_equal(
            blank, np.array([[0, 2, 2, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
        )

    def test_shape_dtype_column_order_and_state_ranges(self):
        images = []
        images.append(np.zeros((28, 28), dtype=np.uint8))

        line = np.zeros((28, 28), dtype=np.uint8)
        line[14, 5:23] = 255
        images.append(line)

        t_shape = np.zeros((28, 28), dtype=np.uint8)
        t_shape[14, 5:23] = 255
        t_shape[14:24, 14] = 255
        images.append(t_shape)

        features = extract_features(np.stack(images).reshape(-1, 784))
        self.assertEqual(features.shape, (3, 10))
        self.assertEqual(features.dtype, np.uint8)
        self.assertEqual(FEATURE_NAMES, ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J"))
        self.assertTrue(np.all(features < np.asarray(FEATURE_CARDINALITIES)))

        for row, image in enumerate(images):
            np.testing.assert_array_equal(
                extract_features(_flatten(image))[0], features[row]
            )
        np.testing.assert_array_equal(
            extract_features(np.stack(images[::-1]).reshape(-1, 784)),
            features[::-1],
        )

    def test_bin_edges_use_searchsorted_right(self):
        for cuts in ((0.45, 0.65, 0.85), (-0.15, 0.0, 0.15), (0.25, 0.40, 0.55)):
            for index, cut in enumerate(cuts):
                self.assertEqual(_bin_continuous(cut, cuts), index + 1)
                below = np.nextafter(float(cut), -np.inf)
                self.assertEqual(_bin_continuous(below, cuts), index)

    def test_aspect_ratio_thresholds(self):
        cases = ((9, 1), (13, 2), (17, 3))
        batch = np.zeros((len(cases), 28, 28), dtype=np.uint8)
        for index, (width, _) in enumerate(cases):
            batch[index, 4:24, 3 : 3 + width] = 255

        features = extract_features(batch.reshape(-1, 784))
        np.testing.assert_array_equal(features[:, 0], np.array([1, 2, 3], dtype=np.uint8))

    def test_mass_partitions_and_exact_bin_edges(self):
        image = np.zeros((28, 28), dtype=np.uint8)
        image[9:19, 8:18] = 255
        features = extract_features(_flatten(image))[0]

        # The ten row centers put four rows in the middle band, so K = 0.40.
        self.assertEqual(int(features[1]), 2)  # V = 0, on the zero cut
        self.assertEqual(int(features[2]), 2)  # L = 0, on the zero cut
        self.assertEqual(int(features[3]), 2)  # K = 0.40, on the cut

    def test_mass_signs_and_local_run_counts(self):
        upper_heavy = np.zeros((28, 28), dtype=np.uint8)
        upper_heavy[4:22, 9:15] = 65
        upper_heavy[4:10, 9:15] = 255
        self.assertEqual(int(extract_features(_flatten(upper_heavy))[0, 1]), 3)

        left_heavy = np.zeros((28, 28), dtype=np.uint8)
        left_heavy[5:23, 5:23] = 65
        left_heavy[5:23, 5:11] = 255
        self.assertEqual(int(extract_features(_flatten(left_heavy))[0, 2]), 3)

        one_run = np.zeros((28, 28), dtype=np.uint8)
        one_run[4:24, 13] = 255
        one_run_features = extract_features(_flatten(one_run))[0]
        self.assertEqual(int(one_run_features[4]), 1)
        self.assertEqual(int(one_run_features[5]), 1)

        three_runs = np.zeros((28, 28), dtype=np.uint8)
        three_runs[4:24, (5, 9, 13)] = 255
        three_run_features = extract_features(_flatten(three_runs))[0]
        self.assertEqual(int(three_run_features[4]), 3)
        self.assertEqual(int(three_run_features[5]), 3)

    def test_threshold_and_small_component_filter(self):
        batch = np.zeros((4, 28, 28), dtype=np.uint8)
        batch[0, 10:13, 10] = 64  # Exactly 64 is background.
        batch[1, 10, 10] = 65  # A singleton is removed.
        batch[2, 10, 10:12] = 255  # A two-pixel component is removed.
        batch[3, 10, 10:13] = 65  # Three pixels survive, even at intensity 65.
        original = batch.copy()

        features = extract_features(batch.reshape(-1, 784))
        blank = np.array([0, 2, 2, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
        np.testing.assert_array_equal(features[:3], np.tile(blank, (3, 1)))
        self.assertEqual(int(features[3, 7]), 1)
        self.assertEqual(int(features[3, 8]), 2)
        np.testing.assert_array_equal(batch, original)

    def test_diagonal_foreground_is_one_eight_connected_component(self):
        image = np.zeros((28, 28), dtype=np.uint8)
        image[10, 10] = 255
        image[11, 11] = 255
        image[12, 12] = 255
        features = extract_features(_flatten(image))[0]
        self.assertEqual(int(features[7]), 1)
        self.assertEqual(int(features[8]), 2)

    def test_hole_count_area_cut_and_relative_vertical_position(self):
        top = _ring_with_stems(2, 10, extend_up=False, extend_down_to=18)
        middle = _ring_with_stems(10, 10, extend_up=True, extend_down_to=27)
        bottom = _ring_with_stems(18, 10, extend_up=True, extend_down_to=None)
        features = extract_features(
            np.stack((top, middle, bottom)).reshape(-1, 784)
        )
        np.testing.assert_array_equal(features[:, 6], np.array([1, 2, 3], dtype=np.uint8))

        two_rings = np.zeros((28, 28), dtype=np.uint8)
        two_rings |= _ring(2, 2)
        two_rings |= _ring(16, 19)
        self.assertEqual(int(extract_features(_flatten(two_rings))[0, 6]), 4)

        one_pixel_hole = np.zeros((28, 28), dtype=np.uint8)
        one_pixel_hole[12:15, 12:15] = 255
        one_pixel_hole[13, 13] = 0
        self.assertEqual(int(extract_features(_flatten(one_pixel_hole))[0, 6]), 0)

    def test_holes_use_four_connected_background(self):
        image = _ring(10, 10)
        image[10, 10] = 0  # A diagonal opening does not connect under 4-neighborhood.
        self.assertEqual(int(extract_features(_flatten(image))[0, 6]), 2)

    def test_component_count_clips_and_discards_small_noise(self):
        image = np.zeros((28, 28), dtype=np.uint8)
        image[2:4, 2:4] = 255
        image[15:17, 15:17] = 255
        image[23, 2:4] = 255  # Discarded two-pixel component.
        self.assertEqual(int(extract_features(_flatten(image))[0, 7]), 2)

        three_components = np.zeros((28, 28), dtype=np.uint8)
        three_components[2:4, 2:4] = 255
        three_components[12:14, 12:14] = 255
        three_components[22:24, 22:24] = 255
        self.assertEqual(int(extract_features(_flatten(three_components))[0, 7]), 3)

    def test_skeleton_endpoints_and_merged_branch_candidates(self):
        line = np.zeros((28, 28), dtype=np.uint8)
        line[14, 5:23] = 255

        t_shape = np.zeros((28, 28), dtype=np.uint8)
        t_shape[14, 5:23] = 255
        t_shape[14:24, 14] = 255

        x_shape = np.zeros((28, 28), dtype=np.uint8)
        for offset in range(-9, 10):
            x_shape[14 + offset, 14 + offset] = 255
            x_shape[14 + offset, 14 - offset] = 255

        thick_t = np.zeros((28, 28), dtype=np.uint8)
        thick_t[13:16, 5:23] = 255
        thick_t[14:24, 13:16] = 255

        features = extract_features(
            np.stack((line, t_shape, x_shape, thick_t)).reshape(-1, 784)
        )
        np.testing.assert_array_equal(
            features[:, 8:10],
            np.array([[2, 0], [3, 1], [4, 1], [3, 1]], dtype=np.uint8),
        )

    def test_input_validation(self):
        invalid_inputs = (
            np.zeros(784, dtype=np.uint8),
            np.zeros((1, 785), dtype=np.uint8),
            np.full((1, 784), np.nan),
            np.full((1, 784), np.inf),
            np.full((1, 784), -1, dtype=np.int16),
            np.full((1, 784), 256, dtype=np.int16),
            np.full((1, 784), 1 + 2j, dtype=np.complex128),
            np.full((1, 784), "x", dtype="<U1"),
        )
        for invalid in invalid_inputs:
            with self.subTest(dtype=invalid.dtype, shape=invalid.shape):
                with self.assertRaises(ValueError):
                    extract_features(invalid)


if __name__ == "__main__":
    unittest.main()
