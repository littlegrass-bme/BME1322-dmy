"""Deterministic toy fixtures for the isolated V2 geometry features."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[2] / "research_v2" / "features.py"
SPEC = importlib.util.spec_from_file_location("assignment2_research_v2_features", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

FROZEN_PATH = Path(__file__).resolve().parents[2] / "bayes_net.py"
FROZEN_SPEC = importlib.util.spec_from_file_location("assignment2_bayes_net_reference", FROZEN_PATH)
FROZEN = importlib.util.module_from_spec(FROZEN_SPEC)
sys.modules[FROZEN_SPEC.name] = FROZEN
FROZEN_SPEC.loader.exec_module(FROZEN)


def _flatten(image):
    return np.asarray(image, dtype=np.uint8).reshape(1, 784)


def _line_image():
    image = np.zeros((28, 28), dtype=np.uint8)
    image[14, 4:24] = 255
    return image


def _plus_image():
    image = np.zeros((28, 28), dtype=np.uint8)
    image[4:25, 14] = 255
    image[14, 4:25] = 255
    return image


def _arc_path():
    # An upper-right arc followed by a downward body. The cap turns clockwise.
    radius = 6.0
    theta = np.linspace(-np.pi / 2.0, -np.pi / 2.0 + 1.35, 101)
    arc = np.column_stack(
        (10.0 + radius * np.sin(theta), 10.0 + radius * np.cos(theta))
    )
    end = arc[-1]
    body_y = np.linspace(end[0], end[0] + 25.0, 101)[1:]
    body = np.column_stack((body_y, np.full_like(body_y, end[1])))
    return np.vstack((arc, body))


def _equal_route_graph():
    # Two equal shortest paths from (0, 0) to (2, 0); coordinate lexicography
    # requires the route through (1, -1).
    coords = ((0, 0), (1, -1), (1, 1), (2, 0))
    edges = {
        (0, 0): (((1, -1), 1.0), ((1, 1), 1.0)),
        (1, -1): (((0, 0), 1.0), ((2, 0), 1.0)),
        (1, 1): (((0, 0), 1.0), ((2, 0), 1.0)),
        (2, 0): (((1, -1), 1.0), ((1, 1), 1.0)),
    }
    return {node: tuple(sorted(edges[node])) for node in coords}


class FeatureMetadataTests(unittest.TestCase):
    def test_feature_names_cards_and_exact_state_semantics(self):
        self.assertEqual(
            MODULE.FEATURE_NAMES,
            ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J", "G", "Q"),
        )
        self.assertEqual(
            MODULE.FEATURE_CARDINALITIES,
            (4, 4, 4, 4, 4, 4, 5, 4, 5, 4, 5, 5),
        )
        self.assertEqual(
            MODULE.G_STATE_SEMANTICS,
            (
                "证据不足",
                "短斜帽接近竖直主干",
                "宽横帽接斜向主干",
                "弧形顶端",
                "混合/其他",
            ),
        )
        self.assertEqual(
            MODULE.Q_STATE_SEMANTICS,
            (
                "路径不可靠、闭合或多分支",
                "近直线",
                "主要顺时针",
                "主要逆时针",
                "转向反复/混合",
            ),
        )

    def test_only_preregistered_cap_ratio_cuts_are_accepted(self):
        self.assertEqual(MODULE.GeometryConfig().cap_ratio_cut, 0.20)
        self.assertEqual(MODULE.GeometryConfig(0.35).cap_ratio_cut, 0.35)
        for value in (0.25, 0.5, True, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MODULE.GeometryConfig(value)


class QCoordinateFixtureTests(unittest.TestCase):
    def test_straight_vertical_path_is_q1(self):
        path = np.column_stack((np.linspace(0.0, 28.0, 57), np.full(57, 13.0)))
        measurement = MODULE.measure_path(path)
        self.assertEqual(measurement["state"], 1)
        self.assertTrue(measurement["valid"])
        self.assertEqual(len(measurement["turns"]), 2)
        self.assertAlmostEqual(measurement["length"], 28.0)

    def test_exact_weak_turn_boundary_is_inclusive(self):
        self.assertEqual(MODULE.classify_q_turns((15.0, -15.0)), 1)
        self.assertEqual(MODULE.classify_q_turns((15.000001, 0.0)), 2)
        self.assertEqual(MODULE.classify_q_turns((-15.000001, 0.0)), 3)
        self.assertEqual(MODULE.classify_q_turns((16.0, -16.0)), 4)
        self.assertEqual(MODULE.classify_q_turns((16.0, 0.0), reliable=False), 0)

    def test_exact_minimum_path_length_is_inclusive(self):
        exact = MODULE.measure_path(((0.0, 0.0), (0.0, 8.0)))
        short = MODULE.measure_path(((0.0, 0.0), (0.0, 7.999999)))
        self.assertEqual(exact["state"], 1)
        self.assertEqual(exact["length"], 8.0)
        self.assertEqual(short["state"], 0)

    def test_clockwise_and_counterclockwise_coordinate_paths(self):
        clockwise = MODULE.measure_path(_arc_path())
        self.assertEqual(clockwise["state"], 2)
        self.assertGreater(clockwise["turns"][0], 15.0)

        # A canonical top-to-bottom path first descends, then turns to the
        # right with only a small downward drift: this has one negative turn.
        counterclockwise_path = np.vstack(
            (
                np.column_stack((np.linspace(0.0, 13.0, 40), np.full(40, 8.0))),
                np.column_stack(
                    (
                        np.linspace(13.0, 16.0, 50)[1:],
                        np.linspace(8.0, 31.0, 50)[1:],
                    )
                ),
            )
        )
        counterclockwise = MODULE.measure_path(counterclockwise_path)
        self.assertEqual(counterclockwise["state"], 3)
        self.assertLess(counterclockwise["turns"][0], -15.0)
        self.assertLessEqual(abs(counterclockwise["turns"][1]), 15.0)

    def test_repeated_opposite_turns_are_q4(self):
        path = np.vstack(
            (
                np.column_stack((np.linspace(0.0, 10.0, 40), np.full(40, 8.0))),
                np.column_stack((np.full(39, 10.0), np.linspace(8.0, 24.0, 40)[1:])),
                np.column_stack((np.linspace(10.0, 27.0, 50)[1:], np.full(49, 24.0))),
            )
        )
        measurement = MODULE.measure_path(path)
        self.assertEqual(measurement["state"], 4)
        self.assertLess(measurement["turns"][0], -15.0)
        self.assertGreater(measurement["turns"][1], 15.0)

    def test_multiple_direction_reversals_remain_mixed(self):
        path = np.array(((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (40.0, 20.0)))
        measurement = MODULE.measure_path(path)
        self.assertEqual(measurement["state"], 4)
        signs = [np.sign(turn) for turn in measurement["turns"]]
        self.assertIn(1.0, signs)
        self.assertIn(-1.0, signs)

    def test_upper_middle_lower_turn_locations_use_the_three_frozen_samples(self):
        for center_t, expected_pattern in (
            (0.20, "upper"),
            (0.50, "middle"),
            (0.80, "lower"),
        ):
            corner_t = center_t + 0.02
            corner_distance = 40.0 * corner_t
            path = np.array(
                ((0.0, 0.0), (0.0, corner_distance), (40.0 - corner_distance, corner_distance))
            )
            measured = MODULE.measure_path(path)
            tangent_angles = tuple(item["angle_deg"] for item in measured["tangents"])
            self.assertEqual(len(tangent_angles), 3)
            self.assertEqual(measured["state"], 2)
            if expected_pattern == "upper":
                self.assertGreater(tangent_angles[1] - tangent_angles[0], 20.0)
                self.assertLessEqual(abs(measured["turns"][1]), 15.0)
            elif expected_pattern == "middle":
                self.assertGreater(measured["turns"][0], 15.0)
                self.assertGreater(measured["turns"][1], 15.0)
            else:
                self.assertLessEqual(abs(measured["turns"][0]), 15.0)
                self.assertGreater(measured["turns"][1], 15.0)
    def test_q_zero_for_short_path_and_unreliable_pca(self):
        short = MODULE.measure_path(((0.0, 0.0), (2.0, 0.0)))
        self.assertEqual(short["state"], 0)
        self.assertFalse(short["valid"])

        closed = MODULE._principal_axis(
            np.array(((0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0), (0.0, 0.0)))
        )
        self.assertFalse(closed["reliable"])
        self.assertEqual(closed["reason"], "ambiguous_forward_orientation")


class GCoordinateFixtureTests(unittest.TestCase):
    def test_short_path_is_g0(self):
        geometry = MODULE.measure_geometry(((0, 0), (2, 2), (4, 4)), 10)
        self.assertEqual(geometry["state"], 0)
        self.assertFalse(geometry["valid"])

    def test_short_slanted_cap_near_vertical_body_is_g1(self):
        path = np.vstack(
            (
                np.column_stack((np.linspace(1.0, 6.0, 41), np.linspace(1.0, 6.0, 41))),
                np.column_stack((np.linspace(6.0, 25.0, 101)[1:], np.full(100, 6.0))),
            )
        )
        geometry = MODULE.measure_geometry(path, clean_bbox_height=25, config=MODULE.GeometryConfig(0.20))
        self.assertEqual(geometry["state"], 1)
        self.assertLess(geometry["cap_ratio"], 0.20)
        self.assertGreater(geometry["cap_horizontal_angle_deg"], 20.0)
        self.assertLess(geometry["body_vertical_angle_deg"], 20.0)

    def test_wide_horizontal_cap_with_slanted_body_is_g2(self):
        path = np.vstack(
            (
                np.column_stack((np.full(40, 2.0), np.linspace(2.0, 10.0, 40))),
                np.column_stack((np.linspace(2.0, 23.0, 101)[1:], np.linspace(10.0, 20.0, 100))),
            )
        )
        geometry = MODULE.measure_geometry(path, clean_bbox_height=21)
        self.assertEqual(geometry["state"], 2)
        self.assertGreaterEqual(geometry["cap_ratio"], 0.20)
        self.assertLessEqual(geometry["cap_horizontal_angle_deg"], 20.0)
        self.assertGreater(geometry["body_vertical_angle_deg"], 20.0)
        self.assertGreaterEqual(geometry["axis_separation_deg"], 20.0)

    def test_arc_cap_has_priority_as_g3(self):
        geometry = MODULE.measure_geometry(_arc_path(), clean_bbox_height=34)
        self.assertEqual(geometry["state"], 3)
        first, second = geometry["arc_turns"]
        self.assertEqual(np.sign(first), np.sign(second))
        self.assertGreater(max(abs(first), abs(second)), 20.0)
        self.assertGreaterEqual(abs(first) + abs(second), 40.0)

    def test_other_geometry_is_g4(self):
        path = np.column_stack((np.linspace(0.0, 25.0, 101), np.full(101, 12.0)))
        geometry = MODULE.measure_geometry(path, clean_bbox_height=26)
        self.assertEqual(geometry["state"], 4)

    def test_ratio_and_angle_boundaries_are_frozen(self):
        metrics = {
            "valid": True,
            "arc_cap": False,
            "cap_ratio": 0.20,
            "cap_horizontal_angle_deg": 0.0,
            "body_vertical_angle_deg": 20.0,
            "axis_separation_deg": 20.0,
        }
        self.assertEqual(MODULE.encode_g_state(metrics, MODULE.GeometryConfig(0.20)), 4)
        metrics["body_vertical_angle_deg"] = np.nextafter(20.0, 21.0)
        self.assertEqual(MODULE.encode_g_state(metrics, MODULE.GeometryConfig(0.20)), 2)
        self.assertEqual(MODULE.encode_g_state(metrics, MODULE.GeometryConfig(0.35)), 4)

        g1_metrics = {
            "valid": True,
            "arc_cap": False,
            "cap_ratio": np.nextafter(0.20, 0.0),
            "cap_horizontal_angle_deg": 20.0,
            "body_vertical_angle_deg": 20.0,
            "axis_separation_deg": 20.0,
        }
        self.assertEqual(MODULE.encode_g_state(g1_metrics, MODULE.GeometryConfig(0.20)), 4)
        g1_metrics["cap_horizontal_angle_deg"] = np.nextafter(20.0, 21.0)
        self.assertEqual(MODULE.encode_g_state(g1_metrics, MODULE.GeometryConfig(0.20)), 1)

    def test_g1_and_g2_use_exact_frozen_ratio_and_angle_boundaries(self):
        g1 = {
            "valid": True,
            "arc_cap": False,
            "cap_ratio": np.nextafter(0.20, 0.0),
            "cap_horizontal_angle_deg": 45.0,
            "body_vertical_angle_deg": 20.0,
            "axis_separation_deg": 20.0,
        }
        self.assertEqual(MODULE.encode_g_state(g1, MODULE.GeometryConfig(0.20)), 1)
        g1["cap_ratio"] = 0.20
        self.assertEqual(MODULE.encode_g_state(g1, MODULE.GeometryConfig(0.20)), 4)
        g1["cap_horizontal_angle_deg"] = 20.0
        g1["cap_ratio"] = 0.10
        self.assertEqual(MODULE.encode_g_state(g1, MODULE.GeometryConfig(0.20)), 4)
        g1["cap_horizontal_angle_deg"] = 70.0
        self.assertEqual(MODULE.encode_g_state(g1, MODULE.GeometryConfig(0.20)), 4)
        g1["cap_horizontal_angle_deg"] = 45.0
        g1["body_vertical_angle_deg"] = np.nextafter(20.0, 21.0)
        self.assertEqual(MODULE.encode_g_state(g1, MODULE.GeometryConfig(0.20)), 4)

        g2 = {
            "valid": True,
            "arc_cap": False,
            "cap_ratio": 0.20,
            "cap_horizontal_angle_deg": 20.0,
            "body_vertical_angle_deg": np.nextafter(20.0, 21.0),
            "axis_separation_deg": 20.0,
        }
        self.assertEqual(MODULE.encode_g_state(g2, MODULE.GeometryConfig(0.20)), 2)
        g2["cap_horizontal_angle_deg"] = np.nextafter(20.0, 21.0)
        self.assertEqual(MODULE.encode_g_state(g2, MODULE.GeometryConfig(0.20)), 4)
        g2["cap_horizontal_angle_deg"] = 20.0
        g2["axis_separation_deg"] = np.nextafter(20.0, 0.0)
        self.assertEqual(MODULE.encode_g_state(g2, MODULE.GeometryConfig(0.20)), 4)

    def test_arc_cap_thresholds_use_strict_max_and_inclusive_sum(self):
        self.assertFalse(MODULE._is_arc_cap((20.0, 20.0)))
        self.assertFalse(MODULE._is_arc_cap((20.1, 19.8)))
        self.assertTrue(MODULE._is_arc_cap((20.1, 19.9)))
        self.assertTrue(MODULE._is_arc_cap((-20.1, -19.9)))
        self.assertFalse(MODULE._is_arc_cap((20.1, -19.9)))
        self.assertFalse(MODULE._is_arc_cap((None, 50.0)))


class SkeletonGraphTests(unittest.TestCase):
    def test_diagonal_edges_are_kept_only_without_orthogonal_pixels(self):
        diagonal = np.zeros((4, 4), dtype=bool)
        diagonal[0, 0] = diagonal[1, 1] = diagonal[2, 2] = True
        graph, components = MODULE._build_skeleton_graph(diagonal)
        self.assertEqual(len(components), 1)
        self.assertEqual(components[0]["edge_count"], 2)
        self.assertAlmostEqual(components[0]["total_edge_length"], 2.0 * np.sqrt(2.0))

        blocked = diagonal.copy()
        blocked[0, 1] = True
        blocked_graph, _ = MODULE._build_skeleton_graph(blocked)
        self.assertNotIn((1, 1), dict(blocked_graph[(0, 0)]))

    def test_components_sort_by_total_edge_length_then_coordinate(self):
        skeleton = np.zeros((12, 12), dtype=bool)
        skeleton[1, 1:5] = True
        skeleton[7, 3:6] = True
        skeleton[9, 5:9] = True
        _, components = MODULE._build_skeleton_graph(skeleton)
        self.assertEqual(components[0]["min_coord"], (1, 1))
        self.assertEqual(components[0]["total_edge_length"], 3.0)
        self.assertEqual(components[1]["min_coord"], (9, 5))
        self.assertEqual(components[1]["total_edge_length"], 3.0)
        self.assertEqual(components[2]["min_coord"], (7, 3))

    def test_equal_shortest_paths_use_full_path_coordinate_lexicography(self):
        graph = _equal_route_graph()
        path = MODULE._lexicographic_shortest_path(
            graph, (0, 0), (2, 0), set(graph)
        )
        self.assertEqual(path, ((0, 0), (1, -1), (2, 0)))

    def test_loop_has_no_endpoints_and_is_closed(self):
        skeleton = np.zeros((10, 10), dtype=bool)
        skeleton[2, 2:8] = True
        skeleton[7, 2:8] = True
        skeleton[2:8, 2] = True
        skeleton[2:8, 7] = True
        _, components = MODULE._build_skeleton_graph(skeleton)
        self.assertEqual(len(components), 1)
        self.assertEqual(len(components[0]["endpoints"]), 0)
        self.assertGreaterEqual(
            components[0]["edge_count"], len(components[0]["nodes"])
        )

    def test_plus_shape_uses_lexicographic_farthest_endpoint_pair_and_q0(self):
        features, diagnostics = MODULE.extract_features(
            _flatten(_plus_image()), return_diagnostics=True
        )
        diagnostic = diagnostics[0]
        self.assertEqual(int(features[0, 11]), 0)
        self.assertEqual(diagnostic["endpoint_pair"], ((4, 14), (14, 4)))
        self.assertEqual(diagnostic["branch_count"], 1)
        self.assertTrue(diagnostic["q_structurally_valid"] is False)


class ExtractorContractTests(unittest.TestCase):
    def test_blank_short_and_empty_batch_states(self):
        empty = MODULE.extract_features(np.empty((0, 784), dtype=np.uint8))
        self.assertEqual(empty.shape, (0, 12))
        self.assertEqual(empty.dtype, np.uint8)

        blank = MODULE.extract_features(np.zeros((1, 784), dtype=np.uint8))
        self.assertEqual(tuple(blank[0, 10:12]), (0, 0))

        short = np.zeros((28, 28), dtype=np.uint8)
        short[13, 12:16] = 255
        result = MODULE.extract_features(_flatten(short))
        self.assertEqual(tuple(result[0, 10:12]), (0, 0))

    def test_original_ten_columns_match_frozen_reference(self):
        images = [
            np.zeros((28, 28), dtype=np.uint8),
            _line_image(),
            _plus_image(),
        ]
        diagonal = np.zeros((28, 28), dtype=np.uint8)
        np.fill_diagonal(diagonal[4:24, 4:24], 255)
        images.append(diagonal)
        ring = np.zeros((28, 28), dtype=np.uint8)
        ring[7:21, 7:21] = 255
        ring[9:19, 9:19] = 0
        images.append(ring)
        images = np.stack(images)
        actual = MODULE.extract_features(images.reshape(-1, 784))
        expected = FROZEN.extract_features(images.reshape(-1, 784))
        np.testing.assert_array_equal(actual[:, :10], expected)

    def test_closed_ring_maps_to_g0_q0(self):
        ring = np.zeros((28, 28), dtype=np.uint8)
        ring[5:23, 5:23] = 255
        ring[7:21, 7:21] = 0
        features, diagnostics = MODULE.extract_features(
            _flatten(ring), return_diagnostics=True
        )
        self.assertEqual(tuple(features[0, 10:12]), (0, 0))
        self.assertTrue(diagnostics[0]["closed"])
        self.assertEqual(diagnostics[0]["endpoint_pair"], None)
    def test_output_ranges_batch_order_and_diagnostics_are_deterministic(self):
        images = np.stack((_line_image(), _plus_image(), np.zeros((28, 28), dtype=np.uint8)))
        matrix = images.reshape(-1, 784)
        first, first_diag = MODULE.extract_features(matrix, return_diagnostics=True)
        second, second_diag = MODULE.extract_features(matrix[::-1], return_diagnostics=True)
        self.assertEqual(first.shape, (3, 12))
        self.assertEqual(first.dtype, np.uint8)
        self.assertTrue(np.all(first < np.asarray(MODULE.FEATURE_CARDINALITIES)))
        np.testing.assert_array_equal(second, first[::-1])
        individual = np.concatenate(
            [MODULE.extract_features(matrix[index : index + 1]) for index in range(len(matrix))]
        )
        np.testing.assert_array_equal(first, individual)
        self.assertEqual(second_diag[0]["path"], first_diag[2]["path"])
        self.assertEqual(second_diag[1]["state"], first_diag[1]["state"])
        for record in first_diag:
            self.assertIn("path", record)
            self.assertIn("length", record)
            self.assertIn("turns", record)
            self.assertIn("valid", record)
            self.assertIn("state", record)
            self.assertIn("g_metrics", record)

    def test_g_can_be_reencoded_from_extraction_diagnostics(self):
        image = _line_image()
        (default_features, diagnostics) = MODULE.extract_features(
            _flatten(image), return_diagnostics=True
        )
        alternate = MODULE.encode_g_state(
            diagnostics[0]["g_metrics"], MODULE.GeometryConfig(0.35)
        )
        rerun = MODULE.extract_features(_flatten(image), config=MODULE.GeometryConfig(0.35))
        self.assertEqual(int(default_features[0, 10]), int(MODULE.encode_g_state(diagnostics[0]["g_metrics"])))
        self.assertEqual(alternate, int(rerun[0, 10]))

    def test_input_validation_and_input_immutability(self):
        valid = _flatten(_line_image())
        before = valid.copy()
        result = MODULE.extract_features(valid)
        np.testing.assert_array_equal(valid, before)
        self.assertEqual(result.shape, (1, 12))
        invalid = (
            np.zeros(784, dtype=np.uint8),
            np.zeros((1, 785), dtype=np.uint8),
            np.full((1, 784), np.nan),
            np.full((1, 784), -1, dtype=np.int16),
            np.full((1, 784), 256, dtype=np.int16),
        )
        for value in invalid:
            with self.subTest(shape=value.shape, dtype=value.dtype), self.assertRaises(ValueError):
                MODULE.extract_features(value)


if __name__ == "__main__":
    unittest.main()




