"""Aggregate G/Q state-zero reasons from saved training geometry records."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

Q_PRIORITY = (
    "no_skeleton", "multiple_components", "cycle_in_main_component",
    "branch_in_main_component", "endpoint_count_not_two",
    "path_shorter_than_8", "unreliable_local_tangent",
)


def summarize(source: Path, feature_cache: Path) -> dict:
    g, q, overlaps, axes, g_path = (Counter() for _ in range(5))
    n = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            n += 1
            components = record.get("components") or []
            gm = record.get("g_metrics") or {}
            qm = record.get("q_measurement") or {}
            if record["g_state"] == 0:
                reason = gm.get("reason", record.get("reason", "empty"))
                g[reason] += 1
                for name in ("cap_axis", "body_axis"):
                    axis = gm.get(name) or {}
                    if axis and not axis.get("reliable", False):
                        axes[name + ":" + axis.get("reason", "unknown")] += 1
                if reason == "short_or_empty_path":
                    if components and components[0]["endpoint_count"] < 2:
                        g_path["fewer_than_two_main_endpoints"] += 1
                    elif record.get("path_length", 0) < 8:
                        g_path["path_shorter_than_8_with_endpoints"] += 1
                    else:
                        g_path["other"] += 1
            if record["q_state"] != 0:
                continue
            flags = {
                "no_skeleton": not components,
                "multiple_components": record.get("component_count", 0) > 1,
                "cycle_in_main_component": bool(record.get("closed", False)),
                "branch_in_main_component": record.get("branch_count", 0) > 0,
                "endpoint_count_not_two": bool(components) and components[0]["endpoint_count"] != 2,
                "path_shorter_than_8": record.get("path_length", 0) < 8,
                "unreliable_local_tangent": not qm.get("reliable", False),
            }
            overlaps.update(name for name, failed in flags.items() if failed)
            reason = ("unreliable_local_tangent" if record.get("q_structurally_valid", False)
                      else next((name for name in Q_PRIORITY if flags[name]), "unknown"))
            q[reason] += 1
    with np.load(feature_cache, allow_pickle=False) as cache:
        features = cache["0.2"]
    if (len(features) != n or sum(g.values()) != np.count_nonzero(features[:, 10] == 0)
            or sum(q.values()) != np.count_nonzero(features[:, 11] == 0)):
        raise ValueError("geometry reasons must match the saved G/Q feature cache")
    return dict(n=n, cut=0.20, G_zero=dict(g), G_axis_failures_overlapping=dict(axes),
                G_short_or_empty_breakdown=dict(g_path), Q_zero_primary_reason=dict(q),
                Q_zero_flags_overlapping=dict(overlaps), Q_priority=list(Q_PRIORITY),
                source="saved training geometry_0.2.jsonl; no model rerun")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.source, args.feature_cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G state 0:", sum(result["G_zero"].values()), "; Q state 0:", sum(result["Q_zero_primary_reason"].values()))
