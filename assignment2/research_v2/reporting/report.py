"""Post-evaluation report generation from immutable saved V2 artifacts.

This module does not fit models, select features/cuts, or call an official-test
loader. It verifies runs with the frozen analysis loader, reads extraction
aggregates and cached features, and uses saved validation indices to render a
small train-only error illustration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import numpy as np

from assignment2.research_v2 import analysis


REPORTING_SOURCE_SHA256 = "report.py"
_MARKDOWN_LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^\s)]+)(\))")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_path(root: Path, value: str | Path, stage: str) -> Path:
    resolved = analysis._resolve_run_results(root.resolve(), value, stage=stage)
    if resolved is None:
        raise ValueError(f"{stage} run must be explicit")
    return resolved


def _read_extraction(path: Path, *, expected_n: int | None) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse extraction metadata: {path}") from exc
    if not isinstance(payload, dict) or isinstance(payload.get("n"), bool) or not isinstance(payload.get("n"), int):
        raise ValueError("extraction metadata must include an integer sample count")
    sample_count = int(payload["n"])
    if expected_n is not None and sample_count != expected_n:
        raise ValueError(f"extraction metadata must describe exactly {expected_n} samples")
    validity = payload.get("validity")
    if not isinstance(validity, dict) or set(validity) != {"0.2", "0.35"}:
        raise ValueError("extraction metadata must contain the two registered geometry cuts")
    for cut in ("0.2", "0.35"):
        features = validity[cut]
        if not isinstance(features, dict) or set(features) != {"G", "Q"}:
            raise ValueError(f"extraction validity schema is incomplete for cut {cut}")
        for name in ("G", "Q"):
            item = features[name]
            if not isinstance(item, dict):
                raise ValueError(f"extraction validity values are malformed for {name}")
            valid = item.get("valid")
            unmeasurable = item.get("unmeasurable")
            if (
                isinstance(valid, bool)
                or not isinstance(valid, int)
                or isinstance(unmeasurable, bool)
                or not isinstance(unmeasurable, int)
                or valid < 0
                or unmeasurable < 0
                or valid + unmeasurable != sample_count
            ):
                raise ValueError(f"{name} must partition all {sample_count} samples")
            for key, count in (("valid_rate", valid), ("unmeasurable_rate", unmeasurable)):
                rate = item.get(key)
                expected_rate = count / sample_count
                if (
                    isinstance(rate, bool)
                    or not isinstance(rate, (int, float))
                    or not np.isclose(float(rate), expected_rate, rtol=0.0, atol=1e-12)
                ):
                    raise ValueError(f"{name} {key} does not match its saved counts")
    if validity["0.2"] != validity["0.35"]:
        raise ValueError("registered extraction cuts must share identical G/Q availability counts")
    return payload


def _availability_table(
    extraction: dict[str, Any],
    *,
    source_path: Path,
    repository_root: Path,
) -> str:
    n = int(extraction["n"])
    link = source_path.resolve().relative_to(repository_root.resolve()).as_posix()
    digest = _sha256_file(source_path)
    lines = [
        "Valid and unmeasurable counts below come directly from the saved `extraction.json` `valid` and `unmeasurable` fields. "
        "The frozen legacy analysis formatter looks for `unavailable`, which the runner does not write; its empty value is not used here.",
        "",
        f"Source: [`extraction.json`]({link}); SHA256 `{digest}`; denominator `{n}`.",
        "",
        "| Geometry cut | Feature | Valid | Unmeasurable (state 0) | Valid rate | Unmeasurable rate |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for cut in ("0.2", "0.35"):
        for name in ("G", "Q"):
            item = extraction["validity"][cut][name]
            lines.append(
                f"| {cut} | {name} | {item['valid']} | {item['unmeasurable']} | "
                f"{item['valid_rate']:.4%} | {item['unmeasurable_rate']:.4%} |"
            )
    return "\n".join(lines)


def _replace_section(report: str, heading: str, next_heading: str, replacement: str) -> str:
    start = report.find(heading)
    if start < 0:
        raise ValueError(f"base report has no section {heading!r}")
    end = report.find(next_heading, start + len(heading))
    if end < 0:
        raise ValueError(f"base report has no following section {next_heading!r}")
    return report[:start] + replacement + "\n\n" + report[end:]


def feature_agreement_section(
    run_dir: Path,
    *,
    repository_root: Path,
    require_full_splits: bool = True,
) -> str:
    """Summarize same-sample N0/N1 categorical equality from saved extraction."""
    cache_path = run_dir / "data" / "features.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        if not {"N0", "0.2", "0.35"}.issubset(cache.files):
            raise ValueError("saved feature cache lacks N0 or a registered geometry-cut matrix")
        n0 = np.asarray(cache["N0"])
        expected_n = 60_000 if require_full_splits else (n0.shape[0] if n0.ndim == 2 else -1)
        if n0.shape != (expected_n, 10) or n0.dtype != np.uint8:
            raise ValueError(f"saved N0 feature cache must be uint8 ({expected_n}, 10)")
        lines = [
            f"N0 and N1 are compared row by row on the same {len(n0):,} saved samples. "
            "This is a cache description, not evidence that the normalization causes an accuracy change.",
            "",
            "| Geometry cut | Exact ten-feature rows | Exact row agreement | Total differing cells | A | V | L | K | Ru | Rl | H | C | E | J |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cut in ("0.2", "0.35"):
            matrix = np.asarray(cache[cut])
            if matrix.shape != (expected_n, 12) or matrix.dtype != np.uint8:
                raise ValueError(f"saved feature cache for cut {cut} must be uint8 ({expected_n}, 12)")
            n1 = matrix[:, :10]
            difference_by_column = np.count_nonzero(n0 != n1, axis=0)
            exact_rows = int(np.count_nonzero(np.all(n0 == n1, axis=1)))
            diff_cells = int(np.sum(difference_by_column))
            if cut == "0.2":
                reference = (exact_rows, difference_by_column.copy())
            elif exact_rows != reference[0] or not np.array_equal(difference_by_column, reference[1]):
                raise ValueError("N0/N1 ten-feature comparison changed across geometry cuts")
            row = "| " + " | ".join(
                [
                    cut,
                    str(exact_rows),
                    f"{exact_rows / len(n0):.4%}",
                    str(diff_cells),
                    *(str(int(value)) for value in difference_by_column),
                ]
            ) + " |"
            lines.append(row)
    link = cache_path.resolve().relative_to(repository_root.resolve()).as_posix()
    lines.append("")
    lines.append(f"Feature cache: [`features.npz`]({link}); SHA256 `{_sha256_file(cache_path)}`.")
    return "\n".join(lines)


def select_error_examples(
    run: dict[str, Any],
    feature_cache: Path,
    *,
    maximum: int = 3,
) -> list[dict[str, int]]:
    """Select deterministic fold-0 N1+G+Q SmallBN errors, preferring 1→7/3→5."""
    if maximum < 3:
        raise ValueError("at least three saved outer-validation errors are required")
    item = run["by_key"][(0, "N1+G+Q", "BN")]
    truths = np.asarray(item["y_true"], dtype=np.int64)
    predictions = np.asarray(item["y_pred"], dtype=np.int64)
    indices = np.asarray(item["indices"], dtype=np.int64)
    errors = np.flatnonzero(truths != predictions)
    if indices.shape != truths.shape:
        raise ValueError("fold-0 saved indices do not align with validation predictions")
    chosen: list[int] = []
    for true_label, predicted_label in ((1, 7), (3, 5)):
        candidates = [
            int(position)
            for position in errors
            if truths[position] == true_label and predictions[position] == predicted_label
        ]
        candidates.sort(key=lambda position: int(indices[position]))
        if candidates:
            chosen.append(candidates[0])
    remaining = sorted(
        (int(position) for position in errors if int(position) not in chosen),
        key=lambda position: int(indices[position]),
    )
    chosen.extend(remaining[: max(0, maximum - len(chosen))])
    if len(chosen) < 3:
        raise ValueError("fold-0 N1+G+Q BN validation must contain at least three errors")
    selections = sorted(chosen[:maximum], key=lambda position: int(indices[position]))
    cut = next(
        float(selection["chosen"])
        for selection in run["payload"]["selections"]
        if selection["fold"] == 0
    )
    with np.load(feature_cache, allow_pickle=False) as cache:
        matrix = np.asarray(cache[str(cut)])
        if matrix.ndim != 2 or matrix.shape[1] != 12 or np.any(indices >= len(matrix)):
            raise ValueError("feature cache cannot address saved training indices")
        output = []
        for position in selections:
            source_index = int(indices[position])
            output.append(
                {
                    "index": source_index,
                    "truth": int(truths[position]),
                    "prediction": int(predictions[position]),
                    "G": int(matrix[source_index, 10]),
                    "Q": int(matrix[source_index, 11]),
                    "cut": int(round(cut * 100)),
                }
            )
    return output


def build_teacher_error_figure(
    run: dict[str, Any],
    *,
    run_dir: Path,
    output_path: Path,
) -> list[dict[str, int]]:
    """Render saved outer errors with raw/N1 images from official train IDX only."""
    from matplotlib import pyplot as plt
    from assignment2.research_v2.dataset_roles import load_mnist_training_data
    from assignment2.research_v2.preprocessing import normalize_image

    cache_path = run_dir / "data" / "features.npz"
    examples = select_error_examples(run, cache_path)
    train_images, _train_labels = load_mnist_training_data()
    train_images = np.asarray(train_images)
    if train_images.ndim != 2 or train_images.shape[1] != 784 or train_images.dtype != np.uint8:
        raise ValueError("train-only loader did not return canonical uint8 MNIST images")
    if any(example["index"] < 0 or example["index"] >= len(train_images) for example in examples):
        raise ValueError("saved outer-validation index is outside the train-only dataset")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(examples),
        3,
        figsize=(8.2, 2.65 * len(examples)),
        gridspec_kw={"width_ratios": [1.2, 1, 1]},
        squeeze=False,
    )
    figure.suptitle(
        "Saved teacher outer-validation errors: fold 0, N1+G+Q SmallBN\n"
        "G/Q are cached categorical states; state 0 means unmeasurable",
        fontsize=11,
    )
    for row, example in enumerate(examples):
        raw = train_images[example["index"]].reshape(28, 28)
        normalized, _diagnostics = normalize_image(raw)
        axes[row, 1].imshow(raw, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row, 2].imshow(normalized, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if row == 0:
            axes[row, 1].set_title("Raw train", fontsize=9, pad=5)
            axes[row, 2].set_title("N1 normalized", fontsize=9, pad=5)
        annotation = (
            f"truth {example['truth']} → prediction {example['prediction']}\n"
            f"outer fold 0; G={example['G']}, Q={example['Q']}; cut={example['cut'] / 100:.2f}"
        )
        axes[row, 0].axis("off")
        axes[row, 0].text(1.0, 0.5, annotation, ha="right", va="center", fontsize=9)
        for axis in axes[row, 1:]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
    figure.tight_layout(rect=(0.02, 0, 0.98, 0.94), w_pad=0.35, h_pad=0.75)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return examples


def build_fixed_bn_dag_figure(*, output_path: Path, source_root: Path) -> dict[str, Any]:
    """Draw declarative fixed SmallBN metadata without fitting a model."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from assignment2.research_v2.models import SmallBN

    metadata = SmallBN().metadata
    nodes = tuple(metadata["nodes"])
    edges = tuple(tuple(edge) for edge in metadata["edges"])
    if (
        len(nodes) != 13
        or len(edges) != 14
        or ("G", "Q") in edges
        or ("C", "E") not in edges
        or ("H", "J") not in edges
        or metadata["cpt_probability_cells"] != 840
        or metadata["cpt_free_parameters"] != 649
    ):
        raise ValueError("frozen base SmallBN metadata differs from the registered 13-node graph")

    positions: dict[str, tuple[float, float]] = {"Y": (0.5, 0.9)}
    rows = (
        ("A", "V", "L", "K"),
        ("Ru", "Rl", "H", "J"),
        ("G", "Q", "C", "E"),
    )
    x_positions = (0.12, 0.37, 0.63, 0.88)
    y_positions = (0.68, 0.43, 0.18)
    cards = dict(zip(metadata["feature_names"], metadata["feature_cardinalities"]))
    for row, y in zip(rows, y_positions):
        for node, x in zip(row, x_positions):
            positions[node] = (x, y)

    figure, axis = plt.subplots(figsize=(12.4, 7.6))
    axis.set_xlim(0, 1)
    axis.set_ylim(0.06, 1.0)
    axis.axis("off")
    for parent, child in edges:
        px, py = positions[parent]
        cx, cy = positions[child]
        is_feature_edge = (parent, child) in {("C", "E"), ("H", "J")}
        if is_feature_edge:
            direction = 1 if cx > px else -1
            start = (px + 0.087 * direction, py)
            end = (cx - 0.087 * direction, cy)
            arrow = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=2.0,
                color="#d95f02",
                connectionstyle="arc3,rad=0.0",
                zorder=2,
            )
        else:
            arrow = FancyArrowPatch(
                (px, py - 0.055),
                (cx, cy + 0.055),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.75,
                color="#7b8794",
                alpha=0.64,
                connectionstyle="arc3,rad=0.0",
                zorder=1,
            )
        axis.add_patch(arrow)

    for node in nodes:
        x, y = positions[node]
        if node == "Y":
            text, face, width, height = "Y\n10 classes", "#dbeafe", 0.17, 0.09
        else:
            text, face, width, height = f"{node}\n{cards[node]} states", "#f3f4f6", 0.18, 0.105
        axis.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": face, "edgecolor": "#334155", "linewidth": 1.1},
            zorder=3,
        )

    axis.text(0.5, 0.965, "Fixed V2 SmallBN structure", ha="center", va="center", fontsize=16, weight="bold")
    axis.text(
        0.5,
        0.045,
        "Y → all 12 features; C → E and H → J; G → Q is disabled\n"
        "13 nodes · 14 edges · 840 CPT probability cells · 649 free parameters · metadata only (no fit)",
        ha="center",
        va="center",
        fontsize=10,
    )
    figure.tight_layout(rect=(0.02, 0.08, 0.98, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    metadata_digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    model_source = source_root / "models.py"
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "cells": int(metadata["cpt_probability_cells"]),
        "free_parameters": int(metadata["cpt_free_parameters"]),
        "metadata_sha256": metadata_digest,
        "model_source_sha256": _sha256_file(model_source),
        "metadata": metadata,
    }


def build_locked_confusion_figure(run: dict[str, Any], *, output_path: Path) -> dict[str, Any]:
    """Plot saved once-final GQ-BN truth/prediction counts, without test loading."""
    from matplotlib import pyplot as plt
    from assignment2.research_v2.evaluation import metrics

    item = run["by_key"][(None, "N1+G+Q", "BN")]
    y_true = np.asarray(item["y_true"], dtype=np.int64)
    y_pred = np.asarray(item["y_pred"], dtype=np.int64)
    computed = metrics(y_true, y_pred)
    matrix = np.asarray(computed["confusion_matrix"], dtype=np.int64)
    if matrix.shape != (10, 10) or int(matrix.sum()) != len(y_true):
        raise ValueError("saved GQ-BN predictions do not produce a complete 10-class matrix")
    if not np.array_equal(matrix, np.asarray(item["metrics"]["confusion_matrix"], dtype=np.int64)):
        raise ValueError("saved final confusion matrix differs from the frozen analysis result")
    if len(y_true) != int(item["entry"]["metrics"]["n"]):
        raise ValueError("saved final confusion matrix denominator is inconsistent")

    figure, axis = plt.subplots(figsize=(8.5, 7.2))
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    axis.set_title(
        f"Locked official-final confusion matrix — N1+G+Q SmallBN\n"
        f"Saved predictions only; true rows, predicted columns; n={len(y_true):,}",
        fontsize=12,
        pad=13,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(range(10), labels=range(10))
    axis.set_yticks(range(10), labels=range(10))
    axis.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    axis.tick_params(which="minor", bottom=False, left=False)
    midpoint = float(matrix.max()) / 2.0
    for true_label in range(10):
        for predicted_label in range(10):
            value = int(matrix[true_label, predicted_label])
            axis.text(
                predicted_label,
                true_label,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > midpoint else "#172033",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Count")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "n": len(y_true),
        "accuracy": float(computed["accuracy"]),
        "matrix": matrix,
        "artifact": Path(item["artifact"]),
        "artifact_sha256": item["artifact_sha256"],
    }


def build_teacher_feature_distribution_figure(
    run: dict[str, Any],
    *,
    output_path: Path,
    require_full_splits: bool = True,
) -> dict[str, Any]:
    """Plot saved teacher G/Q state frequencies for the registered 0.20 cache."""
    from matplotlib import pyplot as plt

    cache_path = run["run_dir"] / "data" / "features.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        if not {"0.2", "0.35"}.issubset(cache.files):
            raise ValueError("saved feature cache lacks a registered geometry cut")
        matrix = np.asarray(cache["0.2"])
    if matrix.ndim != 2 or matrix.shape[1] != 12 or matrix.dtype != np.uint8:
        raise ValueError("teacher feature cache must be uint8 with twelve columns")
    if require_full_splits and matrix.shape[0] != 60_000:
        raise ValueError("public teacher feature distribution requires the full 60,000-sample cache")
    cards = {"G": 5, "Q": 5}
    columns = {"G": 10, "Q": 11}
    counts: dict[str, np.ndarray] = {}
    for name, column in columns.items():
        values = matrix[:, column]
        if np.any(values >= cards[name]):
            raise ValueError(f"cached {name} states exceed the registered 0..{cards[name] - 1} range")
        counts[name] = np.bincount(values, minlength=cards[name]).astype(np.int64)

    extraction_path = run["run_dir"] / "extraction.json"
    extraction = _read_extraction(
        extraction_path,
        expected_n=matrix.shape[0] if not require_full_splits else 60_000,
    )
    for name in ("G", "Q"):
        saved_unmeasurable = int(extraction["validity"]["0.2"][name]["unmeasurable"])
        if int(counts[name][0]) != saved_unmeasurable or int(counts[name].sum()) != len(matrix):
            raise ValueError(f"cached {name} state frequencies do not match saved extraction validity")

    figure, axes = plt.subplots(1, 2, figsize=(10.6, 5.4), sharey=True)
    palette = ["#d95f02", "#4c78a8", "#4c78a8", "#4c78a8", "#4c78a8"]
    for axis, name in zip(axes, ("G", "Q")):
        state_counts = counts[name]
        bars = axis.bar(range(5), state_counts, color=palette, width=0.7)
        axis.set_title(f"{name} state distribution", fontsize=12)
        axis.set_xlabel("Categorical state")
        axis.set_xticks(range(5), labels=[str(value) for value in range(5)])
        axis.set_ylabel("Teacher samples" if name == "G" else "")
        axis.grid(axis="y", alpha=0.25, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.set_ylim(0, max(state_counts) * 1.17)
        for bar, value in zip(bars, state_counts):
            axis.annotate(
                f"{int(value):,}\n{value / len(matrix):.1%}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    figure.suptitle(
        f"Teacher feature states from saved cache — cut 0.20, n={len(matrix):,}\n"
        "State 0 = unmeasurable; no manual images or labels included",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.02, 0, 0.98, 0.88), w_pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "n": len(matrix),
        "cut": "0.2",
        "counts": {name: values.tolist() for name, values in counts.items()},
        "cache_path": cache_path,
        "cache_sha256": _sha256_file(cache_path),
        "extraction_path": extraction_path,
        "extraction_sha256": _sha256_file(extraction_path),
    }


def _insert_after(report: str, marker: str, content: str) -> str:
    position = report.find(marker)
    if position < 0:
        raise ValueError(f"base report has no insertion marker {marker!r}")
    return report[: position + len(marker)] + "\n\n" + content + report[position + len(marker) :]


def _insert_before(report: str, marker: str, content: str) -> str:
    position = report.find(marker)
    if position < 0:
        raise ValueError(f"base report has no insertion marker {marker!r}")
    return report[:position] + content + "\n\n" + report[position:]


def _normalize_local_markdown_links(
    report: str,
    *,
    repository_root: Path,
    report_path: Path,
) -> str:
    """Resolve local links and rewrite them relative to the report file."""
    root = repository_root.resolve()
    report_parent = report_path.resolve().parent

    def replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path or parsed.path.startswith("/"):
            return match.group(0)

        relative_target = Path(unquote(parsed.path))
        candidates = (root / relative_target, report_parent / relative_target)
        resolved_target = next(
            (candidate.resolve() for candidate in candidates if candidate.exists()),
            None,
        )
        if resolved_target is None:
            raise ValueError(f"report contains a missing local link target: {target}")
        try:
            resolved_target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"report local link escapes repository root: {target}") from exc

        rebased = os.path.relpath(resolved_target, report_parent).replace(os.sep, "/")
        normalized = urlunsplit(("", "", rebased, parsed.query, parsed.fragment))
        return prefix + normalized + suffix

    return _MARKDOWN_LINK_RE.sub(replace, report)


def render_post_evaluation(
    repository_root: str | Path,
    *,
    development_run: str | Path,
    final_run: str | Path | None,
    output_path: str | Path,
    source_root: str | Path | None = None,
    require_full_splits: bool = True,
) -> str:
    """Verify saved teacher/final artifacts and render corrected aggregate sections."""
    root = Path(repository_root).resolve()
    destination = Path(output_path).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError("report output must stay inside repository_root") from exc
    package_dir = Path(source_root).resolve() if source_root is not None else root / "assignment2/research_v2"
    dev_results_path = _resolve_path(root, development_run, "teacher_development")
    dev = analysis.load_run(
        dev_results_path,
        stage="teacher_development",
        source_root=package_dir,
        require_full_splits=require_full_splits,
    )
    final_results_path = None
    final = None
    if final_run is not None:
        final_results_path = _resolve_path(root, final_run, "official_final")
        final = analysis.load_run(
            final_results_path,
            stage="official_final",
            source_root=package_dir,
            require_full_splits=require_full_splits,
        )

    report = analysis.render_report(
        root,
        source_root=package_dir,
        require_full_splits=require_full_splits,
        development_run=dev_results_path,
        final_run=final_results_path,
    )
    dev_extraction_path = dev["run_dir"] / "extraction.json"
    extraction_n = 60_000 if require_full_splits else None
    dev_extraction = _read_extraction(dev_extraction_path, expected_n=extraction_n)
    dev_availability = _availability_table(
        dev_extraction,
        source_path=dev_extraction_path,
        repository_root=root,
    )
    report = _replace_section(
        report,
        "### G/Q feature availability",
        "### Per-fold results and prediction/CM source artifacts",
        "### G/Q feature availability\n\n" + dev_availability,
    )
    agreement_section = feature_agreement_section(
        dev["run_dir"], repository_root=root, require_full_splits=require_full_splits
    )
    agreement_block = "### N0/N1 same-sample feature agreement\n\n" + agreement_section
    report = _insert_after(
        report,
        "### G/Q feature availability\n\n" + dev_availability,
        agreement_block,
    )

    figure_path = root / "assignment2/research_v2/figures/teacher_outer_errors.png"
    error_examples = build_teacher_error_figure(dev, run_dir=dev["run_dir"], output_path=figure_path)
    figure_relative = figure_path.relative_to(root / "assignment2").as_posix()
    figure_section = (
        "### Saved outer-fold error examples\n\n"
        f"![Three saved teacher validation errors]({figure_relative})\n\n"
        "The examples are the earliest fold-0 N1+G+Q SmallBN errors by saved training index, "
        "with actual 1→7 and 3→5 examples preferred when present. Raw images were recovered "
        "from the official train IDX files at the saved validation indices; N1 views use the "
        "frozen deterministic normalizer. G/Q codes are the saved feature states, with 0 meaning "
        "unmeasurable. These examples illustrate outer-validation errors and do not establish causes. "
        f"Figure SHA256 `{_sha256_file(figure_path)}`; selected error examples `{len(error_examples)}`."
    )
    report = _insert_after(report, agreement_block, figure_section)

    figures_dir = root / "assignment2/research_v2/figures"
    dag_path = figures_dir / "v2_dag.png"
    dag_info = build_fixed_bn_dag_figure(output_path=dag_path, source_root=package_dir)
    feature_distribution_path = figures_dir / "teacher_feature_distributions.png"
    feature_distribution_info = build_teacher_feature_distribution_figure(
        dev,
        output_path=feature_distribution_path,
        require_full_splits=require_full_splits,
    )
    cm_path = None
    cm_info = None
    if final is not None:
        cm_path = figures_dir / "locked_official_confusion.png"
        cm_info = build_locked_confusion_figure(final, output_path=cm_path)

    if final is not None and final_results_path is not None:
        final_extraction_path = final["run_dir"] / "official_test" / "extraction.json"
        final_extraction = _read_extraction(
            final_extraction_path,
            expected_n=10_000 if require_full_splits else None,
        )
        final_availability = _availability_table(
            final_extraction,
            source_path=final_extraction_path,
            repository_root=root,
        )
        report = _insert_before(
            report,
            "### Final results and NPZ source artifacts",
            "### Official-final G/Q feature availability\n\n" + final_availability,
        )

    reporter_path = Path(__file__).resolve()
    reporter_hash = _sha256_file(reporter_path)
    analysis_hash = analysis.sha256_file(package_dir / "analysis.py")
    provenance_lines = [
        "## Post-evaluation verification and report provenance",
        "",
        "The saved prediction artifacts, hashes, recomputed metrics, split indices, and source maps were validated by the frozen analysis loader. "
        "This post-evaluation renderer reads saved JSON/NPZ/extraction metadata; it does not fit models or call the official-test loader. "
        "The error illustration reads only official train IDX images at saved outer-validation indices.",
        "",
        f"- Frozen `analysis.py` SHA256: `{analysis_hash}`; the nine-module package source map in each run matches its locked value.",
        f"- Post-evaluation reporter SHA256 (separate report stage): `{reporter_hash}`.",
        f"- Teacher `results.json` SHA256: `{dev['results_sha256']}`; config SHA256: `{dev['config']['config_sha256']}`.",
        f"- Teacher extraction SHA256: `{_sha256_file(dev_extraction_path)}`.",
    ]
    if final is not None and final_results_path is not None:
        final_payload = final["payload"]
        final_extraction_path = final["run_dir"] / "official_test" / "extraction.json"
        provenance_lines.extend(
            [
                f"- Locked-final `results.json` SHA256: `{final['results_sha256']}`; config SHA256: `{final['config']['config_sha256']}`.",
                f"- `final_lock.json` SHA256: `{final_payload['lock_sha256']}`; final extraction SHA256: `{_sha256_file(final_extraction_path)}`.",
                "- The official-test set is reported as a locked acceptance evaluation. Frozen V1 had already used this set, so it is not historically unseen and was not used for feature or cut selection.",
            ]
        )
    provenance_lines.extend(
        [
            "- The paired six-fold summaries are development results, not nested or untouched final estimates. Paired differences are descriptive; no significance or causal claim follows.",
            "- The N0/N1 cache comparison shows their actual same-sample feature agreement; it is not a controlled explanation for their observed metric differences.",
            "- Manual B0 is the fixed snapshot of 55 training examples and has no held-out score. B1–B4 scoring remains pending real collection; B4 stays locked-final. No synthetic fixture is counted as manual data.",
            "- On locked-final BN accuracy, N1 − N0 = −0.03 percentage points (82.29% vs 82.32%). This is no observed gain for N1 and is descriptive, not evidence of a controlled effect.",
            "- No claim is made that V2 is the best project recognizer: frozen V1 pixel baselines P-B and P-C have previously reported 84.33% and 84.64% accuracy, above the V2 full BN result. Those historical results were not rerun here.",
            "- Q=0 is the defined unmeasurable state. A measurable Q value and any performance association do not establish that the classifier has learned curvature causally.",
        ]
    )
    report_parent = destination.parent
    local_artifact_notice = (
        "Run JSON, NPZ, split, cache, and extraction links in this report refer to ignored local reproduction artifacts. "
        "They were checked in this workspace and are not guaranteed to resolve on GitHub. The PNGs in "
        "`research_v2/figures/` are separate aggregate figures intended for the public whitelist."
    )
    dag_link = dag_path.relative_to(root).as_posix()
    feature_distribution_link = feature_distribution_path.relative_to(root).as_posix()
    models_source_link = (package_dir / "models.py").resolve().relative_to(root).as_posix()
    feature_cache_link = feature_distribution_info["cache_path"].resolve().relative_to(root).as_posix()
    public_figures_lines = [
        "### Public aggregate figures",
        "",
        local_artifact_notice,
        "",
        "#### Fixed SmallBN structure",
        "",
        f"![Fixed V2 base SmallBN DAG]({dag_link})",
        "",
        f"Computed from declarative `SmallBN().metadata` without fitting: {dag_info['nodes']} nodes, {dag_info['edges']} edges, "
        f"{dag_info['cells']} CPT probability cells, {dag_info['free_parameters']} free parameters; G→Q is disabled. "
        f"`models.py` SHA256 `{dag_info['model_source_sha256']}`, metadata SHA256 `{dag_info['metadata_sha256']}`, "
        f"figure SHA256 `{_sha256_file(dag_path)}`. Source: [`models.py`]({models_source_link}).",
        "",
        "#### Locked-final confusion matrix",
        "",
    ]
    if cm_info is not None and cm_path is not None:
        cm_link = cm_path.relative_to(root).as_posix()
        saved_final_npz_link = cm_info["artifact"].resolve().relative_to(root).as_posix()
        public_figures_lines.extend(
            [
                f"![Locked official-final GQ-BN confusion matrix]({cm_link})",
                "",
                f"True labels are rows and predicted labels are columns. This is the saved once-final N1+G+Q SmallBN prediction artifact "
                f"({cm_info['n']:,} cases; accuracy {cm_info['accuracy']:.4%}), already validated by the frozen analysis loader; "
                f"no official images were opened and evaluation was not rerun. Source NPZ SHA256 `{cm_info['artifact_sha256']}`, "
                f"figure SHA256 `{_sha256_file(cm_path)}`: [`N1+G+Q__BN.npz`]({saved_final_npz_link}).",
                "",
            ]
        )
    else:
        public_figures_lines.extend(["Final confusion figure is pending a verified saved official-final run.", ""])
    public_figures_lines.extend(
        [
            "#### Teacher G/Q feature states",
            "",
            f"![Teacher G and Q feature-state distributions]({feature_distribution_link})",
            "",
            f"Marginal state counts use only the saved teacher feature cache at fixed cut {feature_distribution_info['cut']} "
            f"({feature_distribution_info['n']:,} samples). State 0 means unmeasurable. G counts `{feature_distribution_info['counts']['G']}`; "
            f"Q counts `{feature_distribution_info['counts']['Q']}`. Cache SHA256 `{feature_distribution_info['cache_sha256']}`, "
            f"extraction SHA256 `{feature_distribution_info['extraction_sha256']}`, figure SHA256 `{_sha256_file(feature_distribution_path)}`: "
            f"[`features.npz`]({feature_cache_link}). These are teacher-data aggregates, not manual-data results.",
            "",
        ]
    )
    provenance_lines.extend(["", "\n".join(public_figures_lines)])
    python_path = Path(sys.executable).resolve()
    reproduction_script = "\n".join(
        [
            "from pathlib import Path",
            "import sys",
            f"repository = Path({str(root)!r})",
            "sys.path.insert(0, str(repository))",
            "from assignment2.research_v2.reporting.report import render_post_evaluation",
            f"teacher_run = Path({str(dev['run_dir'])!r})",
            *([f"final_run = Path({str(final['run_dir'])!r})"] if final is not None else ["final_run = None"]),
            "render_post_evaluation(",
            "    repository,",
            "    development_run=teacher_run,",
            "    final_run=final_run,",
            f"    output_path=Path({str(destination)!r}),",
            f"    source_root=Path({str(package_dir)!r}),",
            ")",
        ]
    )
    reproduction_block = "\n".join(
        [
            "### Regenerate this report",
            "",
            "This command reads saved run JSON/NPZ, extraction metadata, the teacher feature cache, and frozen model metadata to regenerate this report and all four aggregate figures. It does not fit models or rerun evaluation.",
            "",
            "```powershell",
            "Set-Location -LiteralPath $env:TEMP",
            "@'",
            reproduction_script,
            "'@ | & " + repr(str(python_path)) + " -B -",
            "```",
        ]
    )
    provenance_lines.extend(["", reproduction_block])
    report = _insert_after(report, "# Assignment 2 — V2 research report", "\n" + "\n".join(provenance_lines))

    report = _normalize_local_markdown_links(
        report,
        repository_root=root,
        report_path=destination,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--final-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    render_post_evaluation(
        args.root,
        development_run=args.development_run,
        final_run=args.final_run,
        output_path=args.output,
        source_root=args.source_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
