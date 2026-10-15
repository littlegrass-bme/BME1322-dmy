"""Short, direction-consistent endpoint bridges with explicit hole protection.

This label-free transform acts on already normalized grayscale images. It
only adds foreground pixels, protects every pixel of existing 4-connected
background holes, and can optionally require an unchanged hole count.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import ndimage
from skimage.draw import line
from skimage.morphology import skeletonize

from assignment2.bayes_net import _clean_foreground
from assignment2.research_v2.features import _build_skeleton_graph


@dataclass(frozen=True)
class RepairConfig:
    max_distance: float = 3.0
    max_angle_degrees: float = 60.0
    tangent_steps: int = 4
    max_bridges: int = 2
    hole_policy: str = "preserve_existing"

    def __post_init__(self):
        if not math.isfinite(self.max_distance) or not 1 < self.max_distance <= 6:
            raise ValueError("max_distance must lie in (1, 6]")
        if not math.isfinite(self.max_angle_degrees) or not 0 <= self.max_angle_degrees < 90:
            raise ValueError("max_angle_degrees must lie in [0, 90)")
        for field in ("tangent_steps", "max_bridges"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(field + " must be a positive integer")
        if self.hole_policy not in {"preserve_existing", "unchanged_count"}:
            raise ValueError("unknown hole policy")


EXPERIMENT_CONFIGS = {
    "distance_2_preserve": RepairConfig(max_distance=2),
    "distance_3_preserve": RepairConfig(max_distance=3),
    "distance_4_preserve": RepairConfig(max_distance=4),
    "distance_3_unchanged": RepairConfig(max_distance=3, hole_policy="unchanged_count"),
}


def hole_regions(mask):
    """Return all enclosed 4-connected background pixels, including tiny holes."""
    background = np.pad(~np.asarray(mask, dtype=bool), 1, constant_values=True)
    labels, _ = ndimage.label(background, ndimage.generate_binary_structure(2, 1))
    outside = int(labels[0, 0])
    inside = labels[1:-1, 1:-1]
    enclosed = (inside != 0) & (inside != outside)
    return enclosed, int(len(np.unique(inside[enclosed])))


def protected_topology(before, after, policy="preserve_existing"):
    """Keep original foreground and every existing hole; optionally keep count."""
    before, after = np.asarray(before, dtype=bool), np.asarray(after, dtype=bool)
    if before.shape != after.shape or np.any(before & ~after):
        return False
    protected, old_count = hole_regions(before)
    if np.any(protected & after):
        return False
    _, new_count = hole_regions(after)
    return new_count == old_count if policy == "unchanged_count" else new_count >= old_count


def _outward_tangent(endpoint, adjacency, steps):
    previous = None
    current = endpoint
    for _ in range(steps):
        candidates = [node for node, _ in adjacency[current] if node != previous]
        if len(candidates) != 1:
            break
        next_node = candidates[0]
        previous, current = current, next_node
        if len(adjacency[current]) != 2:
            break
    vector = np.asarray(endpoint, dtype=float) - np.asarray(current, dtype=float)
    length = float(np.linalg.norm(vector))
    return vector / length if length else None


def _candidate_bridges(image, config):
    clean, _ = _clean_foreground(image > 64)
    adjacency, components = _build_skeleton_graph(skeletonize(clean, method="zhang"))
    endpoints = sorted(node for component in components for node in component["endpoints"])
    tangents = {node: _outward_tangent(node, adjacency, config.tangent_steps) for node in endpoints}
    cosine = math.cos(math.radians(config.max_angle_degrees))
    candidates = []
    for index, first in enumerate(endpoints):
        for second in endpoints[index + 1:]:
            delta = np.asarray(second, dtype=float) - first
            distance = float(np.linalg.norm(delta))
            if not 1 < distance <= config.max_distance:
                continue
            a, b = tangents[first], tangents[second]
            if a is None or b is None:
                continue
            direction = delta / distance
            agreement = min(float(a @ direction), float(b @ -direction))
            if agreement + 1e-12 < cosine:
                continue
            yy, xx = line(first[0], first[1], second[0], second[1])
            if not np.any(image[yy, xx] <= 64):
                continue
            # A bridge follows the two endpoint stubs, without crossing a
            # third skeleton location in the gap.
            if any((int(y), int(x)) in adjacency for y, x in zip(yy[1:-1], xx[1:-1])):
                continue
            candidates.append((distance, -agreement, first, second, yy, xx))
    return sorted(candidates, key=lambda item: item[:4])


def repair_variants(image, configs=EXPERIMENT_CONFIGS):
    """Share skeleton work across fixed configurations; never inspect a label."""
    values = np.asarray(image)
    if values.shape != (28, 28) or values.dtype != np.uint8:
        raise ValueError("repair expects a normalized uint8 (28,28) image")
    if not configs or any(not isinstance(config, RepairConfig) for config in configs.values()):
        raise ValueError("at least one RepairConfig is required")
    shared = max(configs.values(), key=lambda item: item.max_distance)
    if any((item.max_angle_degrees, item.tangent_steps) !=
           (shared.max_angle_degrees, shared.tangent_steps) for item in configs.values()):
        raise ValueError("shared configurations must use the same tangent rules")
    candidates = _candidate_bridges(values, shared)
    original_mask = values > 64
    old_holes = None
    outputs = {}
    for tag, config in configs.items():
        repaired = values.copy()
        current_mask = original_mask.copy()
        used = set()
        bridges = []
        rejected = {"protected_hole": 0, "hole_count": 0}
        for distance, _, first, second, yy, xx in candidates:
            if distance > config.max_distance or first in used or second in used:
                continue
            new = ~current_mask[yy, xx]
            if not np.any(new):
                continue
            if old_holes is None:
                old_holes = hole_regions(original_mask)
            protected, old_count = old_holes
            if np.any(protected[yy[new], xx[new]]):
                rejected["protected_hole"] += 1
                continue
            candidate_mask = current_mask.copy()
            candidate_mask[yy, xx] = True
            _, new_count = hole_regions(candidate_mask)
            if new_count < old_count or (config.hole_policy == "unchanged_count" and new_count != old_count):
                rejected["hole_count"] += 1
                continue
            # Interpolate endpoint intensities; existing gray and foreground
            # pixels are retained. Added pixels exceed the feature threshold.
            intensity = np.rint(np.linspace(float(values[first]), float(values[second]), len(yy))).astype(np.uint8)
            repaired[yy[new], xx[new]] = np.maximum(repaired[yy[new], xx[new]], np.maximum(intensity[new], 65))
            current_mask = candidate_mask
            used.update((first, second))
            bridges.append({"first": list(first), "second": list(second), "distance": distance,
                            "added_pixels": int(new.sum())})
            if len(bridges) >= config.max_bridges:
                break
        before_count = old_holes[1] if old_holes is not None else None
        after_count = hole_regions(current_mask)[1] if bridges else before_count
        outputs[tag] = (repaired, dict(bridges=bridges, rejected=rejected,
                                      holes_before=before_count, holes_after=after_count,
                                      config=asdict(config)))
    return outputs


def repair_image(image, config=RepairConfig()):
    return repair_variants(image, {"single": config})["single"]
