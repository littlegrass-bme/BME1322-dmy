"""V2's isolated twelve-feature extractor and deterministic skeleton geometry.

Columns A,V,L,K,Ru,Rl,H,C,E,J call the frozen course extractor. G and Q use
only the normalized grayscale image, its >64 cleaned mask, and a Zhang
skeleton. Coordinates are (y, x), with y increasing down the image.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import numpy as np
from skimage.morphology import skeletonize


FROZEN_FEATURE_NAMES = ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J")
FROZEN_FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 4, 5, 4)
FEATURE_NAMES = FROZEN_FEATURE_NAMES + ("G", "Q")
FEATURE_CARDINALITIES = FROZEN_FEATURE_CARDINALITIES + (5, 5)

G_STATE_SEMANTICS = (
    "证据不足",
    "短斜帽接近竖直主干",
    "宽横帽接斜向主干",
    "弧形顶端",
    "混合/其他",
)
Q_STATE_SEMANTICS = (
    "路径不可靠、闭合或多分支",
    "近直线",
    "主要顺时针",
    "主要逆时针",
    "转向反复/混合",
)

_FOREGROUND_THRESHOLD = 64
_MIN_COMPONENT_AREA = 3
_MIN_PATH_LENGTH = 8.0
_PCA_WINDOW_FRACTION = 0.10
_PCA_WINDOW_SAMPLES = 9
_PCA_MIN_LARGEST_EIGENVALUE = 1e-8
_PCA_MIN_EIGENVALUE_RATIO = 2.0
_NUMERIC_TIE_EPSILON = 1e-12
_PATH_EQUAL_EPSILON = 1e-12
_WEAK_TURN_DEGREES = 15.0
_RELATIVE_AXIS_DEGREES = 20.0
_EIGHT_NEIGHBOR_OFFSETS = tuple(
    (dy, dx)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dy, dx) != (0, 0)
)


@dataclass(frozen=True)
class GeometryConfig:
    """The only preregistered G candidate is cap_ratio_cut 0.20 or 0.35."""

    cap_ratio_cut: float = 0.20

    def __post_init__(self) -> None:
        if isinstance(self.cap_ratio_cut, (bool, np.bool_)):
            raise ValueError("cap_ratio_cut must be exactly 0.20 or 0.35")
        try:
            cut = float(self.cap_ratio_cut)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("cap_ratio_cut must be exactly 0.20 or 0.35") from exc
        if cut not in (0.20, 0.35):
            raise ValueError("cap_ratio_cut must be exactly 0.20 or 0.35")
        object.__setattr__(self, "cap_ratio_cut", cut)


DEFAULT_GEOMETRY_CONFIG = GeometryConfig()


def _load_frozen_module():
    """Load assignment2/bayes_net.py by this file's path, independent of cwd."""
    module_name = "_assignment2_frozen_bayes_net_for_research_v2"
    cached = sys.modules.get(module_name)
    frozen_path = Path(__file__).resolve().parents[1] / "bayes_net.py"
    if cached is not None and Path(cached.__file__).resolve() == frozen_path:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, frozen_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen feature source at {frozen_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_FROZEN = _load_frozen_module()


def _coordinate_array(path: object) -> np.ndarray:
    try:
        points = np.asarray(path, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("path must be a finite sequence of (y, x) coordinates") from exc
    if points.size == 0:
        points = np.empty((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("path must have shape (n_points, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError("path coordinates must be finite")
    return points


def _remove_consecutive_duplicates(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 2:
        return points.copy()
    keep = np.ones(points.shape[0], dtype=bool)
    keep[1:] = np.any(points[1:] != points[:-1], axis=1)
    return points[keep]


def _segment_lengths(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 2:
        return np.empty((0,), dtype=np.float64)
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def polyline_length(path: object) -> float:
    """Return the Euclidean arc length of an ordered (y, x) polyline."""
    points = _remove_consecutive_duplicates(_coordinate_array(path))
    return float(_segment_lengths(points).sum())


def sample_path(path: object, t_values: object) -> np.ndarray:
    """Linearly sample an ordered path at normalized arc-length positions."""
    points = _remove_consecutive_duplicates(_coordinate_array(path))
    if points.shape[0] == 0:
        raise ValueError("cannot sample an empty path")
    if points.shape[0] == 1:
        values = np.asarray(t_values, dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
            raise ValueError("t_values must be finite and in [0, 1]")
        return np.repeat(points, values.size, axis=0).reshape(values.shape + (2,))
    t = np.asarray(t_values, dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
        raise ValueError("t_values must be finite and in [0, 1]")
    lengths = _segment_lengths(points)
    total = float(lengths.sum())
    if total <= 0.0:
        return np.repeat(points[:1], t.size, axis=0).reshape(t.shape + (2,))
    cumulative = np.concatenate((np.array((0.0,)), np.cumsum(lengths)))
    distances = t.reshape(-1) * total
    sampled = np.column_stack(
        (
            np.interp(distances, cumulative, points[:, 0]),
            np.interp(distances, cumulative, points[:, 1]),
        )
    )
    return sampled.reshape(t.shape + (2,))


def _wrap_degrees(angle: float) -> float:
    """Wrap degrees to [-180, 180); +180 is represented by -180."""
    return float((float(angle) + 180.0) % 360.0 - 180.0)


def _axis_angle_degrees(axis_yx: np.ndarray) -> float:
    return float(math.degrees(math.atan2(float(axis_yx[0]), float(axis_yx[1]))))


def _principal_axis(points: np.ndarray) -> dict[str, Any]:
    """PCA axis oriented along the point sequence's forward chord."""
    if points.ndim != 2 or points.shape[0] < 2:
        return {
            "axis_yx": None,
            "angle_deg": None,
            "eigenvalues": (),
            "eigenvalue_ratio": None,
            "reliable": False,
            "reason": "too_few_points",
            "orientation_dot": None,
        }
    centered = points - np.mean(points, axis=0)
    covariance = centered.T @ centered / float(points.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    maximum = float(eigenvalues[-1])
    minimum = float(eigenvalues[0])
    ratio = math.inf if minimum <= 0.0 else maximum / minimum
    axis = np.asarray(eigenvectors[:, -1], dtype=np.float64)
    chord = points[-1] - points[0]
    orientation_dot = float(np.dot(axis, chord))
    reliable = True
    reason = "ok"

    if maximum < _PCA_MIN_LARGEST_EIGENVALUE:
        reliable = False
        reason = "low_variance"
    elif ratio < _PCA_MIN_EIGENVALUE_RATIO:
        reliable = False
        reason = "isotropic_or_ambiguous_axis"

    if abs(orientation_dot) <= _NUMERIC_TIE_EPSILON:
        # Canonical tie: make the first nonzero (y, x) component positive.
        if axis[0] < -_NUMERIC_TIE_EPSILON or (
            abs(float(axis[0])) <= _NUMERIC_TIE_EPSILON
            and axis[1] < 0.0
        ):
            axis = -axis
        reliable = False
        reason = "ambiguous_forward_orientation"
    elif orientation_dot < 0.0:
        axis = -axis

    return {
        "axis_yx": (float(axis[0]), float(axis[1])),
        "angle_deg": _axis_angle_degrees(axis),
        "eigenvalues": (float(eigenvalues[0]), float(eigenvalues[1])),
        "eigenvalue_ratio": float(ratio),
        "reliable": bool(reliable),
        "reason": reason,
        "orientation_dot": orientation_dot,
    }


def _local_tangent(path: np.ndarray, center_t: float, half_window: float) -> dict[str, Any]:
    lower = max(0.0, center_t - half_window)
    upper = min(1.0, center_t + half_window)
    samples = sample_path(path, np.linspace(lower, upper, _PCA_WINDOW_SAMPLES))
    result = _principal_axis(samples)
    result["window_t"] = (float(lower), float(upper))
    result["samples_yx"] = tuple(
        (float(point[0]), float(point[1])) for point in samples
    )
    return result


def classify_q_turns(
    turns: Sequence[float | None],
    *,
    reliable: bool = True,

) -> int:
    """Encode two ordered signed turns using the fixed 15 degree weak boundary."""
    if not reliable or len(turns) != 2:
        return 0
    try:
        values = tuple(float(value) for value in turns)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not all(math.isfinite(value) for value in values):
        return 0
    if all(abs(value) <= _WEAK_TURN_DEGREES for value in values):
        return 1
    positive = any(value > _WEAK_TURN_DEGREES for value in values)
    negative = any(value < -_WEAK_TURN_DEGREES for value in values)
    if positive and negative:
        return 4
    if positive:
        return 2
    if negative:
        return 3
    return 1


def measure_path(path: object) -> dict[str, Any]:
    """Measure Q on a canonical ordered coordinate path.

    This public helper permits deterministic coordinate fixtures without
    constructing an image or consulting labels.
    """
    points = _remove_consecutive_duplicates(_coordinate_array(path))
    length = float(_segment_lengths(points).sum())
    base: dict[str, Any] = {
        "path": tuple((float(y), float(x)) for y, x in points),
        "length": length,
        "path_length": length,
        "turns": (None, None),
        "tangents": (),
        "valid": False,
        "reliable": False,
        "state": 0,
        "reason": "short_or_empty_path",
    }
    if points.shape[0] < 2 or length < _MIN_PATH_LENGTH:
        return base

    tangents = tuple(
        _local_tangent(points, center, _PCA_WINDOW_FRACTION)
        for center in (0.2, 0.5, 0.8)
    )
    all_reliable = all(item["reliable"] for item in tangents)
    turns: tuple[float | None, float | None]
    if all_reliable:
        angles = tuple(float(item["angle_deg"]) for item in tangents)
        turns = (
            _wrap_degrees(angles[1] - angles[0]),
            _wrap_degrees(angles[2] - angles[1]),
        )
    else:
        turns = (None, None)
    state = classify_q_turns(turns, reliable=all_reliable)
    base.update(
        {
            "turns": turns,
            "tangents": tangents,
            "valid": state != 0,
            "reliable": all_reliable,
            "state": state,
            "reason": "ok" if state != 0 else "unreliable_local_pca",
        }
    )
    return base


def _acute_axis_angle(angle_deg: float) -> float:
    angle = float(angle_deg) % 180.0
    return min(angle, 180.0 - angle)


def _undirected_axis_separation(first_deg: float, second_deg: float) -> float:
    difference = abs(float(first_deg) - float(second_deg)) % 180.0
    return min(difference, 180.0 - difference)


def _is_arc_cap(turns: Sequence[float | None]) -> bool:
    """Apply the frozen same-sign arc-cap thresholds to two signed turns."""
    if len(turns) != 2 or any(value is None for value in turns):
        return False
    try:
        first, second = (float(value) for value in turns)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(first) or not math.isfinite(second):
        return False
    same_nonzero_sign = (first > 0.0 and second > 0.0) or (
        first < 0.0 and second < 0.0
    )
    return bool(
        same_nonzero_sign
        and max(abs(first), abs(second)) > 20.0
        and abs(first) + abs(second) >= 40.0
    )


def encode_g_state(
    metrics: dict[str, Any], config: GeometryConfig | None = None
) -> int:
    """Apply only the frozen G thresholds to already measured geometry."""
    cfg = DEFAULT_GEOMETRY_CONFIG if config is None else config
    if not isinstance(cfg, GeometryConfig):
        raise ValueError("config must be a GeometryConfig")
    if not metrics.get("valid", False):
        return 0
    if metrics.get("arc_cap", False):
        return 3

    cap_ratio = float(metrics["cap_ratio"])
    cap_angle = float(metrics["cap_horizontal_angle_deg"])
    body_vertical = float(metrics["body_vertical_angle_deg"])
    separation = float(metrics["axis_separation_deg"])

    cap_is_oblique = 20.0 < cap_angle < 70.0
    body_is_vertical = body_vertical <= _RELATIVE_AXIS_DEGREES
    if cap_ratio < cfg.cap_ratio_cut and cap_is_oblique and body_is_vertical:
        return 1

    body_is_slanted = body_vertical > _RELATIVE_AXIS_DEGREES
    cap_is_horizontal = cap_angle <= _RELATIVE_AXIS_DEGREES
    if (
        cap_ratio >= cfg.cap_ratio_cut
        and cap_is_horizontal
        and body_is_slanted
        and separation >= _RELATIVE_AXIS_DEGREES
    ):
        return 2
    return 4


def measure_geometry(
    path: object,
    clean_bbox_height: float,
    config: GeometryConfig | None = None,
) -> dict[str, Any]:
    """Measure G from an ordered canonical path and the clean-mask bbox height."""
    cfg = DEFAULT_GEOMETRY_CONFIG if config is None else config
    if not isinstance(cfg, GeometryConfig):
        raise ValueError("config must be a GeometryConfig")
    try:
        bbox_height = float(clean_bbox_height)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("clean_bbox_height must be a positive finite number") from exc
    if not math.isfinite(bbox_height) or bbox_height <= 0.0:
        raise ValueError("clean_bbox_height must be a positive finite number")

    points = _remove_consecutive_duplicates(_coordinate_array(path))
    length = float(_segment_lengths(points).sum())
    empty: dict[str, Any] = {
        "path": tuple((float(y), float(x)) for y, x in points),
        "length": length,
        "path_length": length,
        "valid": False,
        "state": 0,
        "reason": "short_or_empty_path",
        "config_cap_ratio_cut": cfg.cap_ratio_cut,
        "cap_ratio": None,
        "cap_horizontal_angle_deg": None,
        "body_vertical_angle_deg": None,
        "axis_separation_deg": None,
        "arc_turns": (None, None),
        "arc_cap": False,
    }
    if points.shape[0] < 2 or length < _MIN_PATH_LENGTH:
        return empty

    cap_samples = sample_path(points, np.linspace(0.0, 0.25, 9))
    body_samples = sample_path(points, np.linspace(0.25, 1.0, 25))
    cap_axis = _principal_axis(cap_samples)
    body_axis = _principal_axis(body_samples)
    if not cap_axis["reliable"] or not body_axis["reliable"]:
        empty.update(
            {
                "cap_axis": cap_axis,
                "body_axis": body_axis,
                "reason": "unreliable_cap_or_body_pca",
            }
        )
        return empty

    cap_horizontal = _acute_axis_angle(float(cap_axis["angle_deg"]))
    body_horizontal = _acute_axis_angle(float(body_axis["angle_deg"]))
    body_vertical = abs(90.0 - body_horizontal)
    separation = _undirected_axis_separation(
        float(cap_axis["angle_deg"]), float(body_axis["angle_deg"])
    )
    cap_ratio = float(
        (float(np.max(cap_samples[:, 1])) - float(np.min(cap_samples[:, 1])))
        / max(1.0, bbox_height)
    )

    arc_tangents = tuple(
        _local_tangent(points, center, 0.04) for center in (0.05, 0.125, 0.20)
    )
    arc_reliable = all(item["reliable"] for item in arc_tangents)
    if arc_reliable:
        arc_angles = tuple(float(item["angle_deg"]) for item in arc_tangents)
        arc_turns: tuple[float | None, float | None] = (
            _wrap_degrees(arc_angles[1] - arc_angles[0]),
            _wrap_degrees(arc_angles[2] - arc_angles[1]),
        )
        arc_cap = _is_arc_cap(arc_turns)
    else:
        arc_turns = (None, None)
        arc_cap = False

    result: dict[str, Any] = {
        "path": tuple((float(y), float(x)) for y, x in points),
        "length": length,
        "path_length": length,
        "valid": True,
        "state": 0,
        "reason": "ok",
        "config_cap_ratio_cut": cfg.cap_ratio_cut,
        "cap_ratio": cap_ratio,
        "cap_horizontal_angle_deg": cap_horizontal,
        "body_vertical_angle_deg": body_vertical,
        "axis_separation_deg": separation,
        "cap_axis": cap_axis,
        "body_axis": body_axis,
        "arc_tangents": arc_tangents,
        "arc_turns": arc_turns,
        "arc_cap": arc_cap,
    }
    result["state"] = encode_g_state(result, cfg)
    return result


def _build_skeleton_graph(
    skeleton: np.ndarray,
) -> tuple[dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]], list[dict[str, Any]]]:
    coordinates = sorted(
        (int(y), int(x)) for y, x in np.argwhere(skeleton)
    )
    adjacency_mutable: dict[tuple[int, int], dict[tuple[int, int], float]] = {
        coordinate: {} for coordinate in coordinates
    }
    height, width = skeleton.shape
    for y, x in coordinates:
        for dy, dx in _EIGHT_NEIGHBOR_OFFSETS:
            neighbor = (y + dy, x + dx)
            if neighbor not in adjacency_mutable or neighbor <= (y, x):
                continue
            if dy != 0 and dx != 0:
                # Suppress a diagonal whenever either orthogonal bridge pixel exists.
                if skeleton[y, x + dx] or skeleton[y + dy, x]:
                    continue
                weight = math.sqrt(2.0)
            else:
                weight = 1.0
            adjacency_mutable[(y, x)][neighbor] = weight
            adjacency_mutable[neighbor][(y, x)] = weight
    adjacency = {
        coordinate: tuple(sorted(neighbors.items()))
        for coordinate, neighbors in adjacency_mutable.items()
    }

    unseen = set(coordinates)
    components: list[dict[str, Any]] = []
    while unseen:
        start = min(unseen)
        stack = [start]
        unseen.remove(start)
        members: list[tuple[int, int]] = []
        while stack:
            current = stack.pop()
            members.append(current)
            for neighbor, _ in adjacency[current]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        member_set = set(members)
        edge_count = 0
        total_length = 0.0
        endpoint_nodes: list[tuple[int, int]] = []
        branch_nodes: list[tuple[int, int]] = []
        for node in sorted(members):
            degree = len(adjacency[node])
            if degree == 1:
                endpoint_nodes.append(node)
            if degree >= 3:
                branch_nodes.append(node)
            for neighbor, weight in adjacency[node]:
                if neighbor in member_set and node < neighbor:
                    edge_count += 1
                    total_length += weight
        components.append(
            {
                "nodes": tuple(sorted(members)),
                "min_coord": min(members),
                "edge_count": int(edge_count),
                "total_edge_length": float(total_length),
                "endpoints": tuple(endpoint_nodes),
                "branches": tuple(branch_nodes),
            }
        )
    components.sort(
        key=lambda item: (-item["total_edge_length"], item["min_coord"])
    )
    return adjacency, components


def _dijkstra(
    adjacency: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]],
    start: tuple[int, int],
    allowed: set[tuple[int, int]],
) -> dict[tuple[int, int], float]:
    distances = {start: 0.0}
    queue: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances[node] + _PATH_EQUAL_EPSILON:
            continue
        for neighbor, weight in adjacency[node]:
            if neighbor not in allowed:
                continue
            candidate = distance + weight
            old = distances.get(neighbor, math.inf)
            if candidate < old - _PATH_EQUAL_EPSILON:
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distances


def _lexicographic_shortest_path(
    adjacency: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]],
    start: tuple[int, int],
    end: tuple[int, int],
    allowed: set[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    distances = _dijkstra(adjacency, end, allowed)
    if start not in distances:
        return ()
    path = [start]
    current = start
    maximum_steps = len(allowed) + 1
    while current != end and len(path) <= maximum_steps:
        candidates = [
            neighbor
            for neighbor, weight in adjacency[current]
            if neighbor in allowed
            and neighbor in distances
            and distances[neighbor] < distances[current] - _PATH_EQUAL_EPSILON
            and abs(
                weight + distances[neighbor] - distances[current]
            ) <= _PATH_EQUAL_EPSILON
        ]
        if not candidates:
            return ()
        current = min(candidates)
        path.append(current)
    return tuple(path) if current == end else ()


def _select_diameter_endpoint_path(
    adjacency: dict[tuple[int, int], tuple[tuple[tuple[int, int], float], ...]],
    component: dict[str, Any],
) -> tuple[tuple[tuple[int, int], ...], float, tuple[Any, ...] | None]:
    nodes = set(component["nodes"])
    endpoints = tuple(sorted(component["endpoints"]))
    if len(endpoints) < 2:
        return (), 0.0, None
    best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
    best_distance = -math.inf
    for first_index, first in enumerate(endpoints):
        distances = _dijkstra(adjacency, first, nodes)
        for second in endpoints[first_index + 1 :]:
            distance = distances.get(second)
            if distance is None:
                continue
            pair = (first, second)
            if (
                distance > best_distance + _PATH_EQUAL_EPSILON
                or (
                    abs(distance - best_distance) <= _PATH_EQUAL_EPSILON
                    and (best_pair is None or pair < best_pair)
                )
            ):
                best_distance = float(distance)
                best_pair = pair
    if best_pair is None:
        return (), 0.0, None
    path = _lexicographic_shortest_path(
        adjacency, best_pair[0], best_pair[1], nodes
    )
    if not path:
        return (), 0.0, best_pair
    # The selected pair is already coordinate ordered, so path starts at the
    # endpoint with the smaller (y, x), the frozen canonical orientation.
    return path, float(best_distance), best_pair


def _empty_diagnostic() -> dict[str, Any]:
    return {
        "path": (),
        "length": 0.0,
        "path_length": 0.0,
        "turns": (None, None),
        "valid": False,
        "state": {"G": 0, "Q": 0},
        "g_state": 0,
        "q_state": 0,
        "g_metrics": None,
        "q_measurement": None,
        "component_count": 0,
        "components": (),
        "endpoint_pair": None,
        "branch_count": 0,
        "closed": False,
        "q_structurally_valid": False,
        "reason": "empty_clean_mask",
    }


def _measure_image_geometry(
    image: np.ndarray, config: GeometryConfig
) -> tuple[int, int, dict[str, Any]]:
    raw_foreground = image.reshape(28, 28) > _FOREGROUND_THRESHOLD
    clean, _ = _FROZEN._clean_foreground(raw_foreground)
    bounds = _FROZEN._foreground_bbox(clean)
    if bounds is None:
        return 0, 0, _empty_diagnostic()

    y0, y1, _, _ = bounds
    clean_bbox_height = y1 - y0 + 1
    skeleton = skeletonize(clean, method="zhang").astype(bool, copy=False)
    adjacency, components = _build_skeleton_graph(skeleton)
    if not components:
        diagnostic = _empty_diagnostic()
        diagnostic["reason"] = "empty_skeleton"
        return 0, 0, diagnostic

    main_component = components[0]
    path_integer, graph_path_length, endpoint_pair = _select_diameter_endpoint_path(
        adjacency, main_component
    )
    path = tuple((float(y), float(x)) for y, x in path_integer)
    if path:
        q_measurement = measure_path(path)
        g_metrics = measure_geometry(path, clean_bbox_height, config)
    else:
        q_measurement = measure_path(())
        g_metrics = measure_geometry((), clean_bbox_height, config)
    g_state = encode_g_state(g_metrics, config)

    main_nodes = set(main_component["nodes"])
    main_endpoints = tuple(
        node for node in main_component["endpoints"] if node in main_nodes
    )
    main_branches = tuple(
        node for node in main_component["branches"] if node in main_nodes
    )
    is_closed = main_component["edge_count"] >= len(main_component["nodes"])
    q_structurally_valid = bool(
        len(components) == 1
        and len(main_endpoints) == 2
        and len(main_branches) == 0
        and not is_closed
        and graph_path_length >= _MIN_PATH_LENGTH
    )
    q_state = (
        int(q_measurement["state"])
        if q_structurally_valid
        else 0
    )
    compact_components = tuple(
        {
            "min_coord": item["min_coord"],
            "node_count": len(item["nodes"]),
            "edge_count": item["edge_count"],
            "total_edge_length": item["total_edge_length"],
            "endpoint_count": len(item["endpoints"]),
            "branch_count": len(item["branches"]),
            "closed": item["edge_count"] >= len(item["nodes"]),
        }
        for item in components
    )
    turns = q_measurement["turns"] if q_structurally_valid else (None, None)
    diagnostic = {
        "path": path,
        "length": float(graph_path_length),
        "path_length": float(graph_path_length),
        "turns": turns,
        "valid": bool(g_state != 0 or q_state != 0),
        "state": {"G": int(g_state), "Q": int(q_state)},
        "g_state": int(g_state),
        "q_state": int(q_state),
        "g_metrics": g_metrics,
        "q_measurement": q_measurement,
        "component_count": len(components),
        "components": compact_components,
        "endpoint_pair": endpoint_pair,
        "branch_count": len(main_branches),
        "closed": bool(is_closed),
        "q_structurally_valid": q_structurally_valid,
        "reason": (
            "ok"
            if q_structurally_valid or g_metrics["valid"]
            else g_metrics.get("reason", "unmeasurable_geometry")
        ),
    }
    return int(g_state), int(q_state), diagnostic


def extract_features(
    X: object,
    config: GeometryConfig | None = None,
    return_diagnostics: bool = False,
):
    """Extract the frozen ten features plus G and Q from normalized images.

    Args:
        X: Numeric array shaped (n_samples, 784), values in [0, 255]. Each row
           is a flattened, already normalized 28x28 grayscale image.
        config: GeometryConfig selecting the preregistered cap ratio cut 0.20
           or 0.35. The default is 0.20; Q's 15 degree boundary is fixed.
        return_diagnostics: If true, also return one deterministic geometry
           record per image, including canonical path, path length, turns,
           validity, states, and G metrics useful for the second cut.

    Returns:
        A uint8 (n_samples, 12) array in FEATURE_NAMES order, or
        (features, diagnostics) when return_diagnostics is true.
    """
    cfg = DEFAULT_GEOMETRY_CONFIG if config is None else config
    if not isinstance(cfg, GeometryConfig):
        raise ValueError("config must be a GeometryConfig")
    if not isinstance(return_diagnostics, (bool, np.bool_)):
        raise ValueError("return_diagnostics must be Boolean")

    images = _FROZEN._validate_images(X)
    legacy_features = _FROZEN.extract_legacy_features(images)
    features = np.empty((images.shape[0], len(FEATURE_NAMES)), dtype=np.uint8)
    features[:, : len(FROZEN_FEATURE_NAMES)] = legacy_features
    diagnostics: list[dict[str, Any]] = []
    for index, image in enumerate(images):
        g_state, q_state, record = _measure_image_geometry(image, cfg)
        features[index, 10] = g_state
        features[index, 11] = q_state
        if return_diagnostics:
            diagnostics.append(record)
    if return_diagnostics:
        return features, tuple(diagnostics)
    return features


__all__ = (
    "DEFAULT_GEOMETRY_CONFIG",
    "FEATURE_CARDINALITIES",
    "FEATURE_NAMES",
    "FROZEN_FEATURE_CARDINALITIES",
    "FROZEN_FEATURE_NAMES",
    "G_STATE_SEMANTICS",
    "GeometryConfig",
    "Q_STATE_SEMANTICS",
    "classify_q_turns",
    "encode_g_state",
    "extract_features",
    "measure_geometry",
    "measure_path",
    "polyline_length",
    "sample_path",
)



