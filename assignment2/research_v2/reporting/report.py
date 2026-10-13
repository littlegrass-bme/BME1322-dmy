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


def _configure_chinese_font(plt: Any) -> None:
    """Prefer installed CJK fonts while keeping figures portable elsewhere."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False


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
    _configure_chinese_font(plt)
    figure.suptitle(
        "MNIST 训练集六折外折错误示例：第 0 折，N1+G+Q 小型贝叶斯网\n"
        "G/Q 为保存的离散状态；状态 0 表示按定义不可测",
        fontsize=11,
    )
    for row, example in enumerate(examples):
        raw = train_images[example["index"]].reshape(28, 28)
        normalized, _diagnostics = normalize_image(raw)
        axes[row, 1].imshow(raw, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row, 2].imshow(normalized, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if row == 0:
            axes[row, 1].set_title("训练图像", fontsize=9, pad=5)
            axes[row, 2].set_title("N1 规范化", fontsize=9, pad=5)
        annotation = (
            f"真实类别 {example['truth']} → 预测 {example['prediction']}\n"
            f"外折 0；G={example['G']}，Q={example['Q']}；切点={example['cut'] / 100:.2f}"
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

    _configure_chinese_font(plt)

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
            text, face, width, height = "Y\n10 个类别", "#dbeafe", 0.17, 0.09
        else:
            text, face, width, height = f"{node}\n{cards[node]} 个状态", "#f3f4f6", 0.18, 0.105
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

    axis.text(0.5, 0.965, "固定 12 特征全局贝叶斯网络", ha="center", va="center", fontsize=16, weight="bold")
    axis.text(
        0.5,
        0.045,
        "Y → 全部 12 个特征；C → E、H → J；不启用 G → Q\n"
        "13 个节点 · 14 条边 · 840 个 CPT 概率格 · 649 个自由参数 · 仅依据固定元数据绘制",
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

    _configure_chinese_font(plt)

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
        f"已锁定课程模型混淆矩阵 — N1+G+Q 全局贝叶斯网\n"
        f"仅重算已保存预测；真实类别为行、预测类别为列；n={len(y_true):,}",
        fontsize=12,
        pad=13,
    )
    axis.set_xlabel("预测类别")
    axis.set_ylabel("真实类别")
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
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="样本数")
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

    _configure_chinese_font(plt)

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
        axis.set_title(f"{name} 特征状态分布", fontsize=12)
        axis.set_xlabel("离散状态")
        axis.set_xticks(range(5), labels=[str(value) for value in range(5)])
        axis.set_ylabel("MNIST 训练样本数" if name == "G" else "")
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
        f"MNIST 训练样本特征状态：固定切点 0.20，n={len(matrix):,}\n"
        "状态 0 表示按几何规则不可测；图中不含人工样本",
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


def _pooled_saved_predictions(
    run: dict[str, Any], row: str, architecture: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Concatenate only already-validated saved predictions in fold order."""
    if run["stage"] == "teacher_development":
        items = [run["by_key"][(fold, row, architecture)] for fold in analysis.EXPECTED_FOLDS]
    else:
        items = [run["by_key"][(None, row, architecture)]]
    truth = np.concatenate([np.asarray(item["y_true"], dtype=np.int64) for item in items])
    prediction = np.concatenate([np.asarray(item["y_pred"], dtype=np.int64) for item in items])
    return truth, prediction, analysis.metrics(truth, prediction)


def _prediction_transition(
    truth: np.ndarray, before: np.ndarray, after: np.ndarray
) -> dict[str, int]:
    was_correct = before == truth
    is_correct = after == truth
    corrected = int(np.count_nonzero(~was_correct & is_correct))
    regressed = int(np.count_nonzero(was_correct & ~is_correct))
    return {
        "corrected": corrected,
        "regressed": regressed,
        "net": corrected - regressed,
    }


def _format_percent(value: object, *, digits: int = 2) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):.{digits}f}%"


def _conditional_geometry_transitions(
    run: dict[str, Any], feature_cache: Path, *, feature: str
) -> dict[str, dict[str, int]]:
    """Summarize saved N1→feature-row corrections by the same-fold state."""
    if feature not in {"G", "Q"}:
        raise ValueError("conditional geometry feature must be G or Q")
    column = 10 if feature == "G" else 11
    after_row = "N1+G" if feature == "G" else "N1+Q"
    totals = {
        group: {"n": 0, "corrected": 0, "regressed": 0, "net": 0}
        for group in ("state0", "measurable")
    }
    cuts = {int(item["fold"]): str(float(item["chosen"])) for item in run["payload"]["selections"]}
    with np.load(feature_cache, allow_pickle=False) as cache:
        for fold in analysis.EXPECTED_FOLDS:
            before_item = run["by_key"][(fold, "N1", "BN")]
            after_item = run["by_key"][(fold, after_row, "BN")]
            indices = np.asarray(before_item["indices"], dtype=np.int64)
            if not np.array_equal(indices, np.asarray(after_item["indices"], dtype=np.int64)):
                raise ValueError("paired outer rows do not share saved sample indices")
            if not np.array_equal(before_item["y_true"], after_item["y_true"]):
                raise ValueError("paired outer rows do not share saved true labels")
            matrix = np.asarray(cache[cuts[fold]], dtype=np.uint8)
            if matrix.ndim != 2 or matrix.shape[1] != 12 or np.any(indices >= len(matrix)):
                raise ValueError("saved feature cache does not align with outer indices")
            states = matrix[indices, column]
            truth = np.asarray(before_item["y_true"], dtype=np.int64)
            before = np.asarray(before_item["y_pred"], dtype=np.int64)
            after = np.asarray(after_item["y_pred"], dtype=np.int64)
            for name, mask in (("state0", states == 0), ("measurable", states > 0)):
                transition = _prediction_transition(truth[mask], before[mask], after[mask])
                totals[name]["n"] += int(np.count_nonzero(mask))
                for key in ("corrected", "regressed", "net"):
                    totals[name][key] += transition[key]
    return totals


def build_teacher_ablation_figure(run: dict[str, Any], *, output_path: Path) -> dict[str, Any]:
    """Plot pooled saved outer accuracy and macro-F1 for the ten registered models."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    rows = analysis.EXPECTED_ROWS
    labels = ["N0", "N1", "N1+G", "N1+Q", "N1+G+Q"]
    summaries = {
        (row, architecture): _pooled_saved_predictions(run, row, architecture)[2]
        for row in rows
        for architecture in analysis.EXPECTED_ARCHITECTURES
    }
    positions = np.arange(len(rows), dtype=np.float64)
    width = 0.34
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))
    panels = (("accuracy", "准确率（%）"), ("macro_f1", "十类宏平均 F1（%）"))
    colors = {"NB": "#4c78a8", "BN": "#e45756"}
    for axis, (metric, title) in zip(axes, panels):
        for offset, architecture in ((-width / 2, "NB"), (width / 2, "BN")):
            values = [100.0 * float(summaries[(row, architecture)][metric]) for row in rows]
            axis.bar(
                positions + offset,
                values,
                width=width,
                label="同特征朴素贝叶斯" if architecture == "NB" else "固定结构贝叶斯网",
                color=colors[architecture],
            )
            for x, value in zip(positions + offset, values):
                axis.annotate(f"{value:.2f}", (x, value), xytext=(0, 3),
                              textcoords="offset points", ha="center", fontsize=7)
        axis.set_title(title)
        axis.set_xticks(positions, labels=labels, rotation=15)
        axis.set_ylabel("百分比")
        axis.grid(axis="y", alpha=0.25, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle("MNIST 训练集：五种固定特征输入的六折外折汇总", fontsize=13)
    figure.text(
        0.5, 0.01,
        "柱形依据同一组已保存外折预测重算；各折 G 切点只由该折内层训练/验证选择。",
        ha="center", fontsize=9,
    )
    figure.tight_layout(rect=(0.02, 0.07, 0.98, 0.92), w_pad=1.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "path": output_path,
        "sha256": _sha256_file(output_path),
        "metrics": summaries,
    }


def build_teacher_confusion_overview(run: dict[str, Any], *, output_path: Path) -> dict[str, int]:
    """Plot row-normalized confusion matrices for all saved same-split variants."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    rows = analysis.EXPECTED_ROWS
    architectures = analysis.EXPECTED_ARCHITECTURES
    reference_indices: list[np.ndarray] = []
    reference_truth: list[np.ndarray] = []
    matrices: dict[tuple[str, str], np.ndarray] = {}
    image = None
    figure, axes = plt.subplots(len(rows), len(architectures), figsize=(10.2, 19.0))
    for row_index, row in enumerate(rows):
        for column_index, architecture in enumerate(architectures):
            if run["stage"] == "teacher_development":
                items = [run["by_key"][(fold, row, architecture)] for fold in analysis.EXPECTED_FOLDS]
            else:
                items = [run["by_key"][(None, row, architecture)]]
            for fold_index, item in enumerate(items):
                truth = np.asarray(item["y_true"], dtype=np.int64)
                indices = np.asarray(item["indices"], dtype=np.int64)
                if row_index == 0 and column_index == 0:
                    reference_truth.append(truth)
                    reference_indices.append(indices)
                elif not (
                    np.array_equal(truth, reference_truth[fold_index])
                    and np.array_equal(indices, reference_indices[fold_index])
                ):
                    raise ValueError("confusion variants must share saved labels and indices")
            pooled = _pooled_saved_predictions(run, row, architecture)
            counts = np.asarray(pooled[2]["confusion_matrix"], dtype=np.float64)
            denominators = counts.sum(axis=1, keepdims=True)
            normalized = np.divide(
                counts * 100.0,
                denominators,
                out=np.zeros_like(counts),
                where=denominators != 0,
            )
            matrices[(row, architecture)] = counts.astype(np.int64)
            axis = axes[row_index, column_index]
            image = axis.imshow(normalized, vmin=0.0, vmax=100.0, cmap="Blues", interpolation="nearest")
            axis.set_title(f"{row} / {architecture}", fontsize=9)
            axis.set_xticks(range(10), labels=range(10), fontsize=6)
            axis.set_yticks(range(10), labels=range(10), fontsize=6)
            if row_index == len(rows) - 1:
                axis.set_xlabel("预测类别", fontsize=8)
            if column_index == 0:
                axis.set_ylabel("真实类别", fontsize=8)
            axis.tick_params(length=1.5, pad=1)
    figure.suptitle("MNIST 训练集同一外折划分：十个模型变体的混淆矩阵", fontsize=13)
    figure.subplots_adjust(left=0.08, right=0.87, top=0.96, bottom=0.035, hspace=0.38, wspace=0.24)
    if image is not None:
        color_axis = figure.add_axes((0.90, 0.18, 0.025, 0.62))
        bar = figure.colorbar(image, cax=color_axis)
        bar.set_label("该真实类别内的比例（%）", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return {"variants": len(matrices), "n": int(sum(matrix.sum() for matrix in matrices.values()) // len(matrices))}


def _load_diagnostic_aggregates(
    path: str | Path | None, *, repository_root: Path
) -> dict[str, Any] | None:
    if path is None:
        return None
    from assignment2.research_v2 import experiments

    selected = Path(path)
    if not selected.is_absolute():
        selected = repository_root / selected
    selected = selected.resolve(strict=True)
    expected_parent = repository_root / "assignment2" / "runs" / "v2"
    if selected.name != "diagnostics.json" or not selected.parent.name.startswith("diagnostics-"):
        raise ValueError("diagnostics JSON must be inside a saved diagnostics-* run")
    try:
        selected.relative_to(expected_parent.resolve())
    except ValueError as exc:
        raise ValueError("diagnostics JSON must remain in ignored assignment2/runs/v2") from exc
    payload = json.loads(selected.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported aggregate diagnostics schema")
    if Path(payload.get("output_dir", "")).resolve() != selected.parent:
        raise ValueError("diagnostics JSON output_dir does not match its saved location")
    if payload.get("frozen_v2_source_sha256") != experiments.source_hashes():
        raise ValueError("diagnostics source map differs from the locked nine-module V2 package")
    manual = payload.get("manual")
    if not isinstance(manual, dict) or not isinstance(manual.get("protocols"), dict):
        raise ValueError("diagnostics JSON lacks fixed-label manual aggregate metrics")
    for protocol in ("teacher-only", "teacher+history"):
        if protocol not in manual["protocols"]:
            raise ValueError(f"diagnostics JSON lacks the {protocol} aggregate")
    return payload


def render_course_report(
    repository_root: str | Path,
    *,
    development_run: str | Path,
    final_run: str | Path,
    output_path: str | Path,
    diagnostics_json: str | Path | None = None,
    source_root: str | Path | None = None,
    require_full_splits: bool = True,
) -> str:
    """Render the one Chinese course report from verified saved aggregates.

    All result inputs are explicit. This function never fits, loads official
    test images, or chooses a feature row. Its only image reads are the saved
    teacher outer-error illustration at its recorded train indices.
    """
    root = Path(repository_root).resolve(strict=True)
    destination = Path(output_path).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError("report output must stay inside repository_root") from exc
    package_dir = Path(source_root).resolve() if source_root is not None else root / "assignment2/research_v2"
    dev_results_path = _resolve_path(root, development_run, "teacher_development")
    final_results_path = _resolve_path(root, final_run, "official_final")
    dev = analysis.load_run(
        dev_results_path, stage="teacher_development", source_root=package_dir,
        require_full_splits=require_full_splits,
    )
    final = analysis.load_run(
        final_results_path, stage="official_final", source_root=package_dir,
        require_full_splits=require_full_splits,
    )
    diagnostics = _load_diagnostic_aggregates(diagnostics_json, repository_root=root)
    figures_dir = root / "assignment2/research_v2/figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_path = dev["run_dir"] / "data" / "features.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)

    dag_path = figures_dir / "v2_dag.png"
    dag_info = build_fixed_bn_dag_figure(output_path=dag_path, source_root=package_dir)
    confusion_path = figures_dir / "locked_official_confusion.png"
    final_cm = build_locked_confusion_figure(final, output_path=confusion_path)
    distribution_path = figures_dir / "teacher_feature_distributions.png"
    feature_info = build_teacher_feature_distribution_figure(
        dev, output_path=distribution_path, require_full_splits=require_full_splits
    )
    error_path = figures_dir / "teacher_outer_errors.png"
    error_examples = build_teacher_error_figure(
        dev, run_dir=dev["run_dir"], output_path=error_path
    )
    ablation_path = figures_dir / "teacher_ablation.png"
    ablation_info = build_teacher_ablation_figure(dev, output_path=ablation_path)
    teacher_cm_path = figures_dir / "teacher_variant_confusions.png"
    teacher_cm_info = build_teacher_confusion_overview(dev, output_path=teacher_cm_path)

    rows = analysis.EXPECTED_ROWS
    architectures = analysis.EXPECTED_ARCHITECTURES
    pooled: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {
        (row, architecture): _pooled_saved_predictions(dev, row, architecture)
        for row in rows for architecture in architectures
    }
    final_pooled = {
        (row, architecture): _pooled_saved_predictions(final, row, architecture)
        for row in rows for architecture in architectures
    }
    metrics_table = [
        "| 固定特征输入 | NB 准确率 / 宏 F1 | BN 准确率 / 宏 F1 |",
        "|---|---:|---:|",
    ]
    for row in rows:
        nb = pooled[(row, "NB")][2]
        bn = pooled[(row, "BN")][2]
        metrics_table.append(
            f"| {row} | {_format_percent(nb['accuracy'])} / {_format_percent(nb['macro_f1'])} "
            f"| {_format_percent(bn['accuracy'])} / {_format_percent(bn['macro_f1'])} |"
        )
    f1_table = [
        "| 模型变体 | " + " | ".join(str(label) for label in range(10)) + " |",
        "|---|" + "---:|" * 10,
    ]
    for row in rows:
        for architecture in architectures:
            class_metrics = pooled[(row, architecture)][2]["per_class"]
            values = {int(item["label"]): item["f1"] for item in class_metrics}
            f1_table.append(
                f"| {row} / {architecture} | "
                + " | ".join(_format_percent(values[label], digits=1) for label in range(10))
                + " |"
            )
    nb_bn_table = [
        "| 输入行 | NB 错误被 BN 改正 | NB 正确被 BN 改错 | 净改正 |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        truth, nb_pred, _ = pooled[(row, "NB")]
        bn_truth, bn_pred, _ = pooled[(row, "BN")]
        if not np.array_equal(truth, bn_truth):
            raise ValueError("same-feature NB/BN predictions do not share saved outer labels")
        transition = _prediction_transition(truth, nb_pred, bn_pred)
        nb_bn_table.append(
            f"| {row} | {transition['corrected']:,} | {transition['regressed']:,} | {transition['net']:+,} |"
        )

    module_edges = (("N1", "N1+G", "加入 G"), ("N1", "N1+Q", "加入 Q"),
                    ("N1+G", "N1+G+Q", "在 G 上加入 Q"),
                    ("N1+Q", "N1+G+Q", "在 Q 上加入 G"),
                    ("N1", "N1+G+Q", "加入 G 与 Q"))
    module_table = ["| 配对比较（BN） | 错误改正 | 正确变错 | 净改正 |", "|---|---:|---:|---:|"]
    for before_row, after_row, label in module_edges:
        truth, before, _ = pooled[(before_row, "BN")]
        after_truth, after, _ = pooled[(after_row, "BN")]
        if not np.array_equal(truth, after_truth):
            raise ValueError("module ablations do not share the same outer labels")
        transition = _prediction_transition(truth, before, after)
        module_table.append(
            f"| {label}（{before_row}→{after_row}） | {transition['corrected']:,} | "
            f"{transition['regressed']:,} | {transition['net']:+,} |"
        )

    directions = [
        ("1→7 / 7→1", (1, 7), (7, 1)),
        ("3→5 / 5→3", (3, 5), (5, 3)),
        ("2→5 / 5→2", (2, 5), (5, 2)),
        ("7→4", (7, 4), None),
    ]
    directional_table = [
        "| 真实→预测错误对（BN） | N0/N1 | N1+G | N1+Q | N1+G+Q |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, first, second in directions:
        counts = []
        for row in ("N0", "N1+G", "N1+Q", "N1+G+Q"):
            _, _, summary = pooled[(row, "BN")]
            matrix = summary["confusion_matrix"]
            first_count = int(matrix[first[0]][first[1]])
            counts.append(
                str(first_count) if second is None
                else f"{first_count} / {int(matrix[second[0]][second[1]])}"
            )
        directional_table.append(f"| {label} | " + " | ".join(counts) + " |")

    conditional_g = _conditional_geometry_transitions(dev, cache_path, feature="G")
    conditional_q = _conditional_geometry_transitions(dev, cache_path, feature="Q")
    conditional_table = [
        "| 新增特征（相對 N1，BN） | 狀態組 | 樣本数 | 改正 | 改错 | 净变化 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for feature, values in (("G", conditional_g), ("Q", conditional_q)):
        for group, label in (("state0", "状态 0（不可测）"), ("measurable", "状态 1–4（可测）")):
            item = values[group]
            conditional_table.append(
                f"| 加入 {feature} | {label} | {item['n']:,} | {item['corrected']:,} | "
                f"{item['regressed']:,} | {item['net']:+,} |"
            )

    final_bn = final_pooled[("N1+G+Q", "BN")][2]
    final_n0_bn = final_pooled[("N0", "BN")][2]
    final_n1_bn = final_pooled[("N1", "BN")][2]
    final_class_table = [
        "| 类别 | 样本数 | 精确率 | 召回率 | F1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for item in final_bn["per_class"]:
        final_class_table.append(
            f"| {item['label']} | {item['support']} | {_format_percent(item['precision'])} | "
            f"{_format_percent(item['recall'])} | {_format_percent(item['f1'])} |"
        )
    final_lock_path = final["run_dir"] / "final_lock.json"
    lock_hash = _sha256_file(final_lock_path)
    dev_cache_hash = _sha256_file(cache_path)
    diagnostic_hash = _sha256_file(diagnostics_json) if diagnostics_json is not None else None
    teacher_cm_hash = _sha256_file(teacher_cm_path)
    source_map = dev["config"]["source_sha256"]
    source_lines = "\n".join(f"- `{name}`: `{digest}`" for name, digest in sorted(source_map.items()))
    report_command = (
        f"Set-Location -LiteralPath '{root}'\n"
        f"& 'C:\\Users\\21895\\miniconda3\\python.exe' -B -m assignment2.research_v2.reporting.report "
        f"--root '{root}' --source-root '{package_dir}' --development-run '{dev_results_path}' "
        f"--final-run '{final_results_path}'"
    )
    if diagnostics_json is not None:
        report_command += f" --diagnostics-json '{Path(diagnostics_json).resolve()}'"
    report_command += f" --output '{destination}'"

    lines = [
        "# MNIST 手写数字识别：朴素贝叶斯与特征融合贝叶斯网络",
        "",
        "## 摘要",
        "",
        "本项目的课程入口采用一个全局模型：对每张 28×28 MNIST 图像确定性提取 12 个离散特征，再由固定结构的生成式贝叶斯网络对 0–9 十个类别统一计算后验分数。特征包括既有十个形状/拓扑量，以及几何帽身状态 G 和骨架曲率状态 Q；图中只有 C→E、H→J 两条特征间边，G→Q 不启用。该网络是全局分类器，不按类别拼接不同子模型。",
        "",
        f"MNIST 训练集六折外折中，N1+G+Q BN 合并 60,000 个保存预测，准确率 {_format_percent(pooled[('N1+G+Q', 'BN')][2]['accuracy'])}、十类宏 F1 {_format_percent(pooled[('N1+G+Q', 'BN')][2]['macro_f1'])}，是本轮摘要特征模型中最高值。历史像素 Categorical NB 的官方测试准确率为 84.64%，高于 V2 最终锁定模型 {_format_percent(final_bn['accuracy'])}；测试数据历史上已用于 V1，因此这里只分别陈述既有结果，不把它们当作同一外折协议下的配对比较，也不宣称 V2 是全项目准确率最佳方法。",
        "",
        "## 1. 问题与最终方法",
        "",
        "研究问题是：在保持类别先验、输入样本和评估划分一致的条件下，确定性摘要特征、显式的 G/Q 几何状态以及两条预先固定的条件依赖边，如何改变小型概率分类器的整体与类别错误。课程默认入口为 `assignment2.bayes_net.BayesNetClassifier(alpha=1.0)`；它接收原始 uint8 的 `(n,784)` 像素数组，并委托给 `assignment2.final_model.IntegratedBayesNetClassifier`。12 状态接口为 `transform_features(raw, return_diagnostics=False)`；N1 使用 white-ink `TransformConfig`，最终几何切点为 0.20。旧的公开十特征提取器继续供兼容旧基线使用，不将其描述为 12 特征接口。",
        "",
        "从像素到预测的步骤是：N1 规范化 → 计算并离散化 12 个特征 → 以 α=1 估计固定因子 → 对每类求稳定的对数联合分数并归一化为后验。令 Z={A,V,L,K,Ru,Rl,H,C,G,Q}，联合分布为 `P(Y) × ∏_{Z} P(Z|Y) × P(E|C,Y) × P(J|H,Y)`；因此只有 C→E、H→J 两个条件依赖，其余十个特征各自有给定类别的因子。对有 r 个状态的特征因子，平滑概率为 `(N(parent,state)+1)/(N(parent)+r)`；类别先验为 `(N_y+1)/(N+10)`。预测分数为 `log P(Y=y)+Σ log P(factor|parents)`，再在十类间 softmax 归一化。G/Q 状态 0 与其他码一样进入对应因子。模型没有隐藏节点，不使用自动结构学习、第三方 NB/BN 分类器或逐类别规则。",
        "",
        "| 特征 | 含义 | 状态数 |",
        "|---|---|---:|",
        "| A | 前景外接框宽高比 | 4 |",
        "| V、L、K | 垂直质量偏差、左右质量偏差、中心带质量比例 | 各 4 |",
        "| Ru、Rl | 外接框上部和下部的横向笔画段数 | 各 4 |",
        "| H | 孔洞数及单孔垂直位置；0 表示有效的无孔状态 | 5 |",
        "| C | 清理后前景连通域数 | 4 |",
        "| E、J | Zhang 骨架端点数、分支候选连通区数 | 5、4 |",
        "| G | 几何帽/身方向关系；0 表示测量证据不足 | 5 |",
        "| Q | 主骨架路径的曲率方向状态；0 表示几何不可靠 | 5 |",
        "",
        "A–J 的旧定义和离散边界沿用固定实现。G/Q 的前景掩模为原图像素 >64，先删面积小于 3 的连通域，再以 Zhang 骨架与确定性的主路径规则计算。Q 只接受一个连通分量、两个端点、无分支/环且弧长至少 8 的路径；沿路径三个位置比较局部切线，把弱转角、单向正转、单向负转、双向强转和不可测分别编码。G 在帽段与身段上检查路径方向和宽高比；弧形证据优先，其余状态按固定角度条件区分方向。两个 G 切点 0.20/0.35 仅由每折 MNIST 训练内层验证选择，其他几何常数冻结；最终模型使用已锁定的 0.20。这里的方向码表达提取器的几何定义，不是真实运笔顺序，也不是人工标注的书写笔画类别。",
        "",
        f"![最终固定网络的结构图](research_v2/figures/v2_dag.png)\n\n图 1. 最终 12 特征网络。元数据校验得到 {dag_info['nodes']} 个节点、{dag_info['edges']} 条边、{dag_info['cells']} 个 CPT 概率格和 {dag_info['free_parameters']} 个自由参数；G→Q 被关闭。",
        "",
        "Y 是十类根节点，并指向全部 12 个特征；除此之外仅有 C→E、H→J。C→E 表示在给定类别后连通域数可能与端点数相关，H→J 表示给定类别后孔洞状态可能与分支状态相关。这些是条件分布的建模假设，不是因果声明。各因子按所有定义的父状态组合分别估计并做 Laplace 平滑，未见组合仍有有限概率。",
        "",
        "## 2. 数据与公平评估",
        "",
        "数据来自课程 MNIST 的 60,000 张训练图像和 10,000 张官方测试图像。开发评估以 60,000 张训练图像构成六个分层、互斥的外折；每折以 50,000 张拟合并在 10,000 张外折上预测。G 切点在每个外折训练部分内再以 40,000/10,000 选择，依据同折 G+Q 的 NB 与固定 BN 平均准确率，平局取 0.20；该切点由同折五种特征行及两种分类器共享。这里的内层只负责每折 G 切点，不负责对五行/两种架构作第二次独立确认：行与架构仍通过同一组六折预测比较，因此这些 OOF 汇总属于开发内模型比较，不是未参与选择的独立验收。六折也没有 writer-disjoint 保证。",
        "",
        "| 外折 | 0.20/0.35 内层选择 | 外折验证数 |",
        "|---:|---:|---:|",
    ]
    selected_cuts = {int(item["fold"]): float(item["chosen"]) for item in dev["payload"]["selections"]}
    for fold in analysis.EXPECTED_FOLDS:
        lines.append(f"| {fold} | {selected_cuts[fold]:.2f} | 10,000 |")
    lines.extend([
        "",
        "最终阶段在全部 60,000 张 MNIST 训练图像上完成一次内层切点选择，冻结配置后进行了一次 10,000 张官方测试预测。官方测试标签此前已随冻结 V1 流程使用；本次 V2 结果只作锁定后的验收描述，不用于选模型、改阈值或调特征，也没有重复运行。保存的 y_true/y_pred、NPZ 哈希、索引、配置与 final_lock 均通过现有验证器复算。",
        "",
        "## 3. MNIST 训练集外折结果",
        "",
        "下表将六个互斥外折的保存预测合并后重算；每行使用同一批 60,000 个标签与索引，百分比为合并指标，而不是挑选最佳外折。所有外折样本均来自 MNIST 训练集。N0/N1 都保留为研究对照；他们的十维输入在 60,000 个训练样本中有 59,992 行完全相同，且本轮指标没有观察到 N1 的增益。",
        "",
        *metrics_table,
        "",
        f"![固定特征行的外折准确率和宏 F1](research_v2/figures/teacher_ablation.png)\n\n图 2. 五种固定特征输入的 NB/BN 合并外折指标。图用于比较整体结果，不表示某一类别可单独切换分类器。",
        "",
        f"![同一训练集外折划分的十个变体混淆矩阵](research_v2/figures/teacher_variant_confusions.png)\n\n图 3. 十个模型变体使用完全相同的 MNIST 训练集外折样本与真实标签（每个变体 {teacher_cm_info['n']:,} 个样本）；行是真实类别，列是预测类别，颜色表示该真实类别内的比例。",
        "",
        "下表给出十个变体在每类上的 F1，便于比较类别差异；它不能用于按数字类别切换模型。",
        "",
        *f1_table,
        "",
        "在同一特征行上比较 BN 与 NB，可把结构差异与特征输入分开。以下配对计数在同一保存样本上统计；“净改正”不是显著性或因果估计。",
        "",
        *nb_bn_table,
        "",
        "全局 BN 的收益来自改正与回退同时发生：N1+G+Q 上 BN 改正 NB 错误 709 个，同时把 NB 原本正确的 492 个样本改错，净增加 217 个正确预测。N0 的净差为 +268，说明更复杂的特征行并不保证 BN 与 NB 的差距扩大。",
        "",
        "## 4. 模块消融与错误结构",
        "",
        "以下配对比较固定 BN、固定外折和切点；它们说明输入增量与预测变化的关联，不把相关性解释成模块的因果效果。",
        "",
        *module_table,
        "",
        "G 与 Q 的状态 0 均是明确编码的不可测状态，模型把它作为一个离散类别学习。它不等于实测角度或零曲率，也不意味着整张图像缺失。基于已保存状态对 N1→N1+G/Q 的配对变化进一步分层如下：",
        "",
        *conditional_table,
        "",
        f"![训练集外折 G/Q 状态分布](research_v2/figures/teacher_feature_distributions.png)\n\n图 4. 固定切点 0.20 下，MNIST 训练集缓存中的状态分布；G=0 与 Q=0 都计入样本总数。",
        "",
        "状态分层还受类别组成影响，不能解读为对某类样本的独立因果效应。特别是 Q 在 Q=0 组的净变化为负，在 Q>0 组净变化为正；因此，Q 的总体外折收益不能全部归因为成功测得曲率，其不可测状态本身也进入了类别条件分布。我们没有声称 Q=0 组具有正向净贡献。H=0 则不同：它是有效的“无孔”代理状态，不是不可测码，也不是人工标注的开口/闭合真值。",
        "",
        "固定 G/Q 输入后，几个重点真实类别错误对的 BN 数量如下。行表示真实类别、列表示预测类别；同一对中的两项按表头次序排列。",
        "",
        *directional_table,
        "",
        "G 单独把 7→4 从 475 降到 415，但加入 Q 的完整输入为 511；因此它不能被叙述成完整模型普遍解决 7/4。Q 将 3→5 从 201 降到 166，却把反向 5→3 从 680 增至 822；GQ 将两向分别带到 204 和 746，仍有明显反向代价。2→5 在 N0/N1 为 408，加入几何特征的三行分别为 494、623、587，整体上没有改善。1↔7 的 GQ 合计错误 103，低于基线 115，但 G 单独合计 119；帽方向或许能为 1/7 提供辅助线索只是设计假设，现有混淆数不能证明该机制。",
        "",
        "对真实数字 0，H=0 是合法的无孔代理状态：在 5,923 个外折真 0 中有 439 个 H=0。真 0 的 H=0 子组召回率在 N0、N1+G、N1+Q、N1+G+Q 分别约为 49.9%、29.2%、61.7%、36.9%；这只是按特征代理值分组后的已保存结果，不代表人工开口标注。Q 行对该子组表现较好，但整体指标和其他类别同时变化，不据此为数字 0 另设规则。",
        "",
        f"![锁定后的最终混淆矩阵](research_v2/figures/locked_official_confusion.png)\n\n图 5. 已保存的一次性官方测试 GQ BN 预测。矩阵来自 NPZ 标签与预测重算，不读取官方测试图像，不进行第二次推断。",
        "",
        "训练集外折错误示例的标签对为：" + "，".join(str(item["truth"]) + "→" + str(item["prediction"]) for item in error_examples) + "。",
        "",
        f"![训练集外折错误示例](research_v2/figures/teacher_outer_errors.png)\n\n图 6. MNIST 外折验证错误的训练集原图与 N1 规范化视图；仅示例说明，不能据此作因果解释。",
        "",
        "## 5. 课程基线与锁定结果",
        "",
        "下列六个课程基线来自此前固定的 V1 实验，保留为历史结果，不与本研究六折 OOF 当作同一数据协议进行配对检验。特别是官方测试曾被 V1 使用，故这些数值不是历史上未见的盲测。",
        "",
        "| 历史配置 | 验证集准确率 | 官方测试准确率 |",
        "|---|---:|---:|",
        "| Bernoulli 像素 NB（P-B） | 82.94% | 84.33% |",
        "| 四档灰度像素 NB（P-C） | 83.14% | 84.64% |",
        "| 六个空间特征 NB（F-S） | 72.93% | 74.20% |",
        "| 加 H、C 的 NB（F-ST） | 79.76% | 80.29% |",
        "| 十特征 NB（F-STSk） | 81.25% | 81.93% |",
        "| 十特征两边 BN（BN-STSk） | 81.58% | 82.32% |",
        "",
        "此次锁定结果只用于描述课程默认全局 GQ BN 的最终验收指标：",
        "",
        "| 保存的锁定模型 | 准确率 | 十类宏 F1 | 样本数 |",
        "|---|---:|---:|---:|",
        f"| N1+G+Q 全局 BN | {_format_percent(final_bn['accuracy'])} | {_format_percent(final_bn['macro_f1'])} | {final_cm['n']:,} |",
        f"| N0 同特征集成的研究参照 BN | {_format_percent(final_n0_bn['accuracy'])} | {_format_percent(final_n0_bn['macro_f1'])} | {final_cm['n']:,} |",
        f"| N1 规范化研究参照 BN | {_format_percent(final_n1_bn['accuracy'])} | {_format_percent(final_n1_bn['macro_f1'])} | {final_cm['n']:,} |",
        "",
        "锁定后课程默认 GQ BN 的逐类指标如下；十个类别均有测试样本。",
        "",
        *final_class_table,
        "",
        f"N1 相对 N0 的锁定准确率变化为 {100*(final_n1_bn['accuracy']-final_n0_bn['accuracy']):+.2f} 个百分点；这是描述性差值，不能作为 N1 的受控因果效果。像素 P-C 的既有准确率仍高于本次 GQ BN，最终分类入口的采用理由是课程指定的小型概率网络与全局特征建模，而不是声称得到最高项目准确率。",
        "",
    ])

    if diagnostics is not None:
        manual = diagnostics["manual"]
        b0_count = int(manual["b0"]["count"])
        teacher_only = manual["protocols"]["teacher-only"]["B0_score"]["metrics"]
        teacher_history = manual["protocols"]["teacher+history"]["B0_score"]["metrics"]
        legacy_b0 = teacher_only["legacy_BN"]
        gq_b0 = teacher_only["N1+G+Q__BN"]
        manual_rows = [
            "| 协议/模型 | 正确数 / 样本数 | 准确率 / 十类宏 F1 |",
            "|---|---:|---:|",
        ]
        for protocol_name, summary in (("teacher-only", teacher_only), ("teacher+history", teacher_history)):
            for key in ("legacy_BN", "N1+G+Q__BN"):
                item = summary[key]
                correct = sum(int(item["confusion_matrix"][i][i]) for i in range(10))
                manual_rows.append(
                    f"| {protocol_name} / {key} | {correct} / {item['n']} | "
                    f"{_format_percent(item['accuracy'])} / {_format_percent(item['macro_f1'])} |"
                )
        focus_rows = ["| 类别 | 样本数 | 旧 BN F1 | GQ BN F1 |", "|---:|---:|---:|---:|"]
        for label in (0, 1, 3, 5, 7):
            old = legacy_b0["per_class"][label]
            new = gq_b0["per_class"][label]
            focus_rows.append(
                f"| {label} | {old['support']} | {_format_percent(old['f1'], digits=1)} | {_format_percent(new['f1'], digits=1)} |"
            )
        manual_output = manual["unassigned"].get("count", 0)
        class3_predictions = int(sum(row[3] for row in gq_b0["confusion_matrix"]))
        state_data = teacher_only["N1+G+Q__BN"].get("feature_states", {})
        g_zero = state_data.get("G", {}).get("unmeasurable_state_0", "未在摘要中记录")
        q_zero = state_data.get("Q", {}).get("unmeasurable_state_0", "未在摘要中记录")
        lines.extend([
            "## 6. 人工数据边界与本机运行成本",
            "",
            f"保存的人工诊断快照包含 B0 历史训练池 {b0_count} 个已标注样本，角色 sidecar 校验为 `{manual['b0'].get('sidecar_valid')}`；当时未发现可用于前向探索的 unassigned 样本数为 {manual_output}。这些数据已在本机按角色规则筛选，报告只保留聚合结果，不含图片、逐行标签、样本哈希或样本级预测。",
            "",
            "| 诊断模型 | B0 的 G/Q 状态 0 数量 |",
            "|---|---:|",
            f"| G | {g_zero} / {b0_count} |",
            f"| Q | {q_zero} / {b0_count} |",
            "",
            *manual_rows,
            "",
            "`teacher-only`（仅使用 MNIST 训练集）没有用 B0 拟合；`teacher+history`（MNIST 训练集加角色许可的 B0）只将许可样本加入训练，而本表仍在同一 55 张图上打分，因此后者是训练重代入结果。两协议的 B0 汇总恰好相同，只能说明这一次保存的聚合相同，不能推出历史样本无效或对未来用户无益。旧 BN 在该池为 40/55（72.73%），GQ BN 为 35/55（63.64%）；这个小样本、已见训练域的结果不支持按 B0 调权或替换主模型。",
            "",
            *focus_rows,
            "",
            f"在该快照中，两个 BN 的 1↔7 混淆均为 0；真 3 只有 1 例，GQ BN 预测数字 3 共 {class3_predictions} 次。小样本没有复现可作一般结论的 1/7 交换模式。此诊断快照没有 B1–B4 的真实预测/评分证据，未来用户泛化仍待真实批次验证；B4 维持锁定最终角色。",
            "",
            "下面的本机时间来自实际 UI 计算路径的保存诊断，不是 MNIST 精度证据，也没有课程延迟阈值。冷启动的 60,000 样本 teacher-only bundle 包括 train IDX 读取、三个旧模型拟合、V2 数值模型恢复与哈希/缓存核验；teacher+history 为一次包含角色安全 B0 解码与 55 条历史样本拟合的测量。",
            "",
            "| 本机计时阶段 | 样本与轮数 | p50 | p95 | 口径 |",
            "|---|---:|---:|---:|---|",
            f"| teacher-only 全 bundle 初始化 | 60,000，冷启动 3 轮 | {diagnostics['runtime']['cold_load_and_fit']['total']['p50_ms']/1000:.3f} s | {diagnostics['runtime']['cold_load_and_fit']['total']['p95_ms']/1000:.3f} s | 读训练集、拟合旧模型、恢复 V2 数值模型；不含 Tk 窗口创建 |",
            f"| teacher+history 初始化 | 60,000 + B0 {diagnostics['runtime']['history_fit']['B0_fit_count']}，1 轮 | {diagnostics['runtime']['history_fit']['total']['p50_ms']/1000:.3f} s | {diagnostics['runtime']['history_fit']['total']['p95_ms']/1000:.3f} s | 包含安全读取 B0 与历史拟合；单轮，不作稳定分位数解释 |",
            f"| 完整 13 模型直接评分 | 80 个 MNIST 训练样本 × {diagnostics['runtime']['warm_inference']['repeats']}，每类 8 个 | {diagnostics['runtime']['warm_inference']['single_sample_stages']['all13_score_path']['p50_ms']:.2f} ms | {diagnostics['runtime']['warm_inference']['single_sample_stages']['all13_score_path']['p95_ms']:.2f} ms | warm；不含模型加载、拟合、画布、Tk 绘制 |",
            f"| 隐藏 Tk 完整识别/更新 | 80 个 MNIST 训练样本，1 次/样本 | {diagnostics['runtime']['hidden_tk_recognize']['single_sample_total']['p50_ms']:.2f} ms | {diagnostics['runtime']['hidden_tk_recognize']['single_sample_total']['p95_ms']:.2f} ms | 280×280 画布到共享 28×28 输入，旧 3 个 + V2 10 个预测、后验/因子与控件更新；窗口未显示 |",
            "",
            "计时来自仅使用官方训练集图像的本机隐藏窗口或直接调用；不读取官方测试图像或人工图片作速度样本。诊断 JSON 所记录的 UI 源哈希用于限定其适用代码快照；这些数字不是当前运行设备或未来批次延迟保证。",
            "",
        ])
    else:
        lines.extend([
            "## 6. 人工评估与成本数据",
            "",
            "本报告生成时未提供已保存的 aggregate diagnostics JSON，因此不会从人工图像、标签 CSV 或运行时临时推断人工指标/速度。B0/B1–B4 人工结论与本机计时需由显式保存的角色安全汇总补入。",
            "",
        ])

    lines.extend([
        "## 7. 局限、复现与结论",
        "",
        "主要限制有三点。第一，六折内部按类别分层但没有可靠 writer ID，且 G 切点在内层数据选择，所以外折摘要仍带选择过程；两模型与五行的差值均为描述性配对计数。第二，12 个离散状态压缩了灰度、细节和运笔先后，G/Q 在大量样本上不可测，形状分箱不等同于人工笔画语义。第三，B0 只有已保存的小型历史池分数，teacher+history 是重代入；没有 B1–B4 真实前向用户分数来支持跨用户结论。",
        "",
        "本项目最终课程默认分类器是固定全局 12 状态 BN，NB 与像素方法作为同输入或历史对照保留。结果支持在 MNIST 训练集外折上继续研究几何状态的整体互补性，同时也显示各类错误可能向相反方向变化；不得把 G/Q 当作可靠的类别专用开关。已有结果没有证明摘要特征普遍优于像素 Categorical NB，也没有证明某条边或某个几何码具有因果作用。",
        "",
        "从仓库根目录运行 `python -B -m assignment2.main` 会执行当前集成的 train-only 固定验证入口。那条运行路径不重现本报告的六折 OOF 汇总，也不访问 official-test 图像；本报告中的外折与一次锁定 final 结果来自显式指定并验证过的保存产物。",
        "",
        "可复现报告与图表的生成命令会校验已保存的 MNIST 训练集六折、一次锁定 final、source map、prediction NPZ 和诊断 JSON；它只重算指标并生成图表，不拟合、不调用 official-test 图像加载器，也不再预测。所有 run/cache/诊断文件位于 ignored 本机 runs 目录，不随本报告发布。",
        "",
        "```powershell",
        report_command,
        "```",
        "",
        "结果来源摘要：",
        "",
        f"- 教师外折结果 SHA-256：`{dev['results_sha256']}`；配置 SHA-256：`{dev['config']['config_sha256']}`。",
        f"- 最终结果 SHA-256：`{final['results_sha256']}`；final_lock SHA-256：`{lock_hash}`。最终预测 NPZ 仅从已保存文件读取。",
        f"- 教师特征缓存 SHA-256：`{dev_cache_hash}`；分布图由该缓存聚合。",
        f"- 同一训练集外折的十变体混淆图 SHA-256：`{teacher_cm_hash}`；{teacher_cm_info['variants']} 个变体使用相同保存标签与索引。",
        f"- 诊断 JSON SHA-256：`{diagnostic_hash or '未提供'}`。只读已保存的类别/协议/计时聚合。",
        f"- 锁定研究包的九文件 source map 已由 analysis 验证。`research_v2/models.py` SHA-256：`{dag_info['model_source_sha256']}`；固定 DAG 元数据 SHA-256：`{dag_info['metadata_sha256']}`。",
        "",
        *source_lines.splitlines(),
        "",
        "## 方法背景",
        "",
        "以下文献用于 MNIST 数据、形状特征及评估方法背景，不是对本实现效果的证据：",
        "",
        "1. 课程作业说明：[Assignment 2](../assignment_2.md)。",
        "2. LeCun、Cortes 与 Burges：[MNIST 数据库说明](https://yann.lecun.org/exdb/mnist/)。",
        "3. Liu 等：[手写数字识别方法综述](https://doi.org/10.1016/S0031-3203(03)00085-2)。",
        "4. Behnke、Pfister 与 Rojas：[骨架与结构图手写数字识别](https://www.inf.fu-berlin.de/inst/ag-ki/rojas_home/documents/1997/Recognition_of_Handwritten_Digits.pdf)。",
        "5. Tashman：[预测评估设计综述](https://doi.org/10.1016/S0169-2070(00)00065-0)。",
        "",
        "本研究中 DAG、CPT、特征提取、平滑、数值预测与评估均由项目代码实现；文献引用不代表方法新颖性或预期精度提升。",
        "",
    ])
    report = "\n".join(lines)
    report = _normalize_local_markdown_links(
        report, repository_root=root, report_path=destination
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return report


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
        "教师外折错误示例的标签对为：" + "，".join(str(item["truth"]) + "→" + str(item["prediction"]) for item in error_examples) + "。"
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
    parser.add_argument("--final-run", type=Path, required=True)
    parser.add_argument("--diagnostics-json", type=Path,
                        help="saved aggregate-only UI/manual diagnostics JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    render_course_report(
        args.root,
        development_run=args.development_run,
        final_run=args.final_run,
        output_path=args.output,
        diagnostics_json=args.diagnostics_json,
        source_root=args.source_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
