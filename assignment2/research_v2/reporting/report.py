"""Post-evaluation report generation from immutable saved V2 artifacts.

This module does not fit models, select features/cuts, or call an official-test
loader. It verifies runs with the frozen analysis loader, reads extraction
aggregates and cached features, and uses saved validation indices to render a
small train-only error illustration.
"""

from __future__ import annotations

import argparse
import csv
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
FONT_BODY = 11
FONT_TITLE = 13
FONT_HEADING = 15
FONT_NOTE = 10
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
    plt.rcParams.update({
        "font.size": FONT_BODY, "axes.labelsize": FONT_BODY,
        "xtick.labelsize": FONT_BODY, "ytick.labelsize": FONT_BODY,
        "axes.titlesize": FONT_TITLE, "figure.titlesize": FONT_HEADING,
        "legend.fontsize": FONT_BODY, "savefig.dpi": 190,
    })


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
        figsize=(11.5, 2.65 * len(examples)),
        gridspec_kw={"width_ratios": [1.2, 1, 1]},
        squeeze=False,
    )
    _configure_chinese_font(plt)
    figure.suptitle(
        "MNIST 训练集六折外折错误示例：第 0 折，完整 V2 贝叶斯网\n"
        "G/Q 为保存的离散状态；状态 0 表示按定义不可测",
        fontsize=FONT_BODY,
    )
    for row, example in enumerate(examples):
        raw = train_images[example["index"]].reshape(28, 28)
        normalized, _diagnostics = normalize_image(raw)
        axes[row, 1].imshow(raw, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row, 2].imshow(normalized, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if row == 0:
            axes[row, 1].set_title("训练图像", fontsize=FONT_BODY, pad=5)
            axes[row, 2].set_title("基础归一化", fontsize=FONT_BODY, pad=5)
        annotation = (
            f"真实类别 {example['truth']} → 预测 {example['prediction']}\n"
            f"外折 0；G={example['G']}，Q={example['Q']}；切点={example['cut'] / 100:.2f}"
        )
        axes[row, 0].axis("off")
        axes[row, 0].text(1.0, 0.5, annotation, ha="right", va="center", fontsize=FONT_BODY)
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

    figure, axis = plt.subplots(figsize=(11.5, 7.6))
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
            fontsize=FONT_BODY,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": face, "edgecolor": "#334155", "linewidth": 1.1},
            zorder=3,
        )

    axis.text(0.5, 0.965, "固定 12 特征全局贝叶斯网络", ha="center", va="center", fontsize=FONT_HEADING, weight="bold")
    axis.text(
        0.5,
        0.045,
        "Y → 全部 12 个特征；特征间依赖为 C → E、H → J\n"
        "13 个节点 · 14 条边 · 840 个条件概率格 · 649 个自由参数",
        ha="center",
        va="center",
        fontsize=FONT_BODY,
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

    figure, axis = plt.subplots(figsize=(11.5, 8.5))
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    axis.set_title(
        f"锁定的十二特征全局贝叶斯网\n"
        f"官方测试：真实类别为行、预测类别为列；n={len(y_true):,}",
        fontsize=FONT_TITLE,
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
                fontsize=FONT_BODY,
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

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)
    state_labels = {
        "G": ("不可测", "短斜帽\n竖主体", "横帽\n斜主体", "弧形\n顶端", "其他\n可测形态"),
        "Q": ("不可测", "近直线", "偏顺时针\n弯曲", "偏逆时针\n弯曲", "双向\n转折"),
    }
    palette = ["#d95f02", "#4c78a8", "#4c78a8", "#4c78a8", "#4c78a8"]
    for axis, name in zip(axes, ("G", "Q")):
        state_counts = counts[name]
        bars = axis.bar(range(5), state_counts, color=palette, width=0.7)
        axis.set_title(f"{name} 特征状态分布", fontsize=FONT_TITLE)
        axis.set_xlabel("离散状态")
        axis.set_xticks(range(5), labels=state_labels[name])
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
                fontsize=FONT_BODY,
            )
    figure.suptitle(
        f"训练集 G/Q 形态状态分布（n={len(matrix):,}）\n"
        "固定几何切点 0.20；橙色为测量保留状态，蓝色为可测形态；柱高为图像数量。",
        fontsize=FONT_TITLE,
    )
    figure.tight_layout(rect=(0.02, 0, 0.98, 0.86), w_pad=1.2)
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
    """Compare four matched feature sets and both classifiers on the same OOF cases."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    rows = ("N1", "N1+G", "N1+Q", "N1+G+Q")
    labels = ["十特征", "+ G", "+ Q", "+ G 与 Q"]
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    reference_truth: np.ndarray | None = None
    sample_count = 0
    for row in rows:
        for architecture in analysis.EXPECTED_ARCHITECTURES:
            truth, _, summary = _pooled_saved_predictions(run, row, architecture)
            if reference_truth is None:
                reference_truth = truth
                sample_count = len(truth)
            elif not np.array_equal(reference_truth, truth):
                raise ValueError("ablation comparisons must share saved labels and indices")
            summaries[(row, architecture)] = summary
    positions = np.arange(len(rows), dtype=np.float64)
    width = 0.34
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    panels = (("accuracy", "准确率（%）"), ("macro_f1", "十类宏平均 F1（%）"))
    colors = {"NB": "#4c78a8", "BN": "#e45756"}
    all_values = [100.0 * float(summary[metric]) for summary in summaries.values()
                  for metric, _ in panels]
    lower = max(0.0, float(np.floor(min(all_values) - 0.7)))
    upper = min(100.0, float(np.ceil(max(all_values) + 1.5)))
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
                              textcoords="offset points", ha="center", fontsize=FONT_BODY)
        axis.set_title(title)
        axis.set_xticks(positions, labels=labels, rotation=15)
        axis.set_ylabel("百分比")
        axis.grid(axis="y", alpha=0.25, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.set_ylim(lower, upper)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=2,
                  bbox_to_anchor=(0.5, 0.925), frameon=False)
    figure.suptitle("MNIST 训练集六折外折：几何特征与分类结构对比", fontsize=FONT_TITLE)
    figure.text(
        0.5, 0.01,
        f"同一组 {sample_count:,} 个外折样本；全部采用基础预处理。纵轴从 {lower:g}% 起，以便观察差异。",
        ha="center", fontsize=FONT_BODY,
    )
    figure.tight_layout(rect=(0.02, 0.09, 0.98, 0.82), w_pad=1.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "path": output_path,
        "sha256": _sha256_file(output_path),
        "metrics": summaries,
        "n": sample_count,
        "ylimits": (lower, upper),
    }


def build_method_pipeline_figure(*, output_path: Path) -> None:
    """Draw the pixel-to-posterior path without implying stroke tracking."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _configure_chinese_font(plt)
    steps = (
        ("输入图像", "28×28 灰度像素\n目标：识别 0–9"),
        ("轻量归一化", "裁出前景\n等比缩放至 20px\n居中并保留灰度"),
        ("提取视觉线索", "位置与外形\n孔洞与连通域\n骨架与静态几何"),
        ("离散特征向量", "12 个离散特征\nG/Q 的 0 表示不可测"),
        ("固定全局 BN", "Y 指向全部特征\n另有 C→E、H→J"),
        ("类别后验", "计算十类后验概率\n输出概率最高的一类"),
    )
    figure, axis = plt.subplots(figsize=(11.5, 4.4))
    axis.set_xlim(0, 6)
    axis.set_ylim(0, 1)
    axis.axis("off")
    width = 0.83
    height = 0.54
    y = 0.56
    for index, (title, detail) in enumerate(steps):
        x = index + 0.08
        box = FancyBboxPatch(
            (x, y - height / 2), width, height,
            boxstyle="round,pad=0.025,rounding_size=0.035",
            linewidth=1.3,
            edgecolor="#334155",
            facecolor=("#dbeafe" if index in (0, 5) else "#f1f5f9"),
        )
        axis.add_patch(box)
        axis.text(x + width / 2, y + 0.11, title, ha="center", va="center", fontsize=FONT_BODY, weight="bold")
        axis.text(x + width / 2, y - 0.09, detail, ha="center", va="center", fontsize=FONT_NOTE, linespacing=1.3)
        if index < len(steps) - 1:
            axis.add_patch(FancyArrowPatch(
                (x + width + 0.015, y), (x + 1.0 - 0.02, y),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#64748b",
            ))
    axis.text(
        3.0, 0.13,
        "预处理保留孔洞拓扑；G/Q 表示静态几何形态，路径方向采用确定性坐标约定。",
        ha="center", va="center", fontsize=FONT_BODY, color="#334155",
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(figure)


def build_official_accuracy_figure(
    historical: dict[str, float],
    *,
    full_nb_accuracy: float,
    full_bn_accuracy: float,
    output_path: Path,
) -> None:
    """Compare verified official-test accuracies while labeling their history."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    labels = (
        "Bernoulli 像素 NB（P-B）",
        "四档灰度像素 NB（P-C）",
        "旧十特征 BN",
        "十二特征 NB",
        "十二特征 BN",
    )
    values = np.asarray([
        historical["P-B"], historical["P-C"], historical["BN-STSk"],
        full_nb_accuracy, full_bn_accuracy,
    ], dtype=np.float64) * 100.0
    y = np.arange(len(labels))
    colors = ["#8aa0b8", "#8aa0b8", "#8aa0b8", "#4c78a8", "#e45756"]
    figure, axis = plt.subplots(figsize=(11.5, 5.3))
    bars = axis.barh(y, values, height=0.56, color=colors, edgecolor="white")
    for bar, value in zip(bars, values):
        axis.annotate(f"{value:.2f}%", (value, bar.get_y() + bar.get_height() / 2),
                      xytext=(5, 0), textcoords="offset points", va="center", fontsize=FONT_BODY)
    axis.axhline(2.5, color="#94a3b8", linestyle="--", linewidth=0.9)
    axis.set_yticks(y, labels=labels)
    axis.invert_yaxis()
    axis.set_xlim(0.0, 100.0)
    axis.set_xlabel("官方测试准确率（%）")
    axis.set_title("五种方法的官方测试准确率", fontsize=FONT_TITLE, pad=12)
    axis.grid(axis="x", alpha=0.25, linewidth=0.7)
    axis.set_axisbelow(True)
    figure.text(
        0.5, 0.005,
        "灰色为历史课程结果；蓝/红色为本次锁定结果。横轴从 0% 起；差值是描述性比较。",
        ha="center", fontsize=FONT_NOTE,
    )
    figure.tight_layout(rect=(0.02, 0.055, 0.98, 0.99))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(figure)


def build_teacher_error_pair_figure(
    run: dict[str, Any], *, output_path: Path
) -> dict[str, Any]:
    """Plot selected directional confusions from the same 60,000 OOF cases."""
    from matplotlib import pyplot as plt

    _configure_chinese_font(plt)
    if run.get("stage") != "teacher_development":
        raise ValueError("error-pair figure requires the shared teacher outer folds")
    rows = ("N1", "N1+G", "N1+Q", "N1+G+Q")
    pairs = (
        ("1 与 7", ((1, 7), (7, 1))),
        ("3 与 5", ((3, 5), (5, 3))),
        ("2 与 5", ((2, 5), (5, 2))),
        ("7 误判为 4", ((7, 4),)),
    )
    summaries: dict[str, dict[str, list[int]]] = {}
    confusion_by_row: dict[str, np.ndarray] = {}
    reference_truth: np.ndarray | None = None
    reference_indices: list[np.ndarray] | None = None
    sample_count: int | None = None
    for row in rows:
        indices = [
            np.asarray(run["by_key"][(fold, row, "BN")]["indices"], dtype=np.int64)
            for fold in analysis.EXPECTED_FOLDS
        ]
        if reference_indices is None:
            reference_indices = indices
        elif any(
            not np.array_equal(reference, candidate)
            for reference, candidate in zip(reference_indices, indices)
        ):
            raise ValueError("error-pair comparisons must share saved labels and indices")
        truth, _, summary = _pooled_saved_predictions(run, row, "BN")
        if reference_truth is None:
            reference_truth = truth
            sample_count = len(truth)
        elif not np.array_equal(reference_truth, truth):
            raise ValueError("error-pair comparisons must share saved labels and indices")
        matrix = np.asarray(summary["confusion_matrix"], dtype=np.int64)
        confusion_by_row[row] = matrix

    additions = ("N1+G", "N1+Q", "N1+G+Q")
    addition_labels = ("加入 G", "加入 Q", "加入 G 与 Q")
    for title, directions in pairs:
        summaries[title] = {}
        for pair in directions:
            baseline = int(confusion_by_row["N1"][pair[0]][pair[1]])
            summaries[title][f"{pair[0]}→{pair[1]}"] = [
                int(confusion_by_row[row][pair[0]][pair[1]]) - baseline for row in additions
            ]

    figure, axes = plt.subplots(2, 2, figsize=(11.6, 7.2), sharex=False)
    colors = ("#4c78a8", "#f28e2b", "#59a14f")
    for axis, (title, directions) in zip(axes.flat, pairs):
        y_positions = np.arange(len(directions), dtype=np.float64) if len(directions) > 1 else np.array([0.5])
        bar_height = 0.22
        for addition_index, (row, addition_label) in enumerate(zip(additions, addition_labels)):
            values = [
                int(confusion_by_row[row][pair[0]][pair[1]])
                - int(confusion_by_row["N1"][pair[0]][pair[1]])
                for pair in directions
            ]
            offsets = y_positions + (addition_index - 1) * bar_height
            bars = axis.barh(
                offsets, values, height=bar_height, color=colors[addition_index],
                label=addition_label,
            )
            for bar, value in zip(bars, values):
                axis.annotate(
                    f"{value:+d}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if value >= 0 else "right", va="center", fontsize=FONT_BODY,
                )
        # Reserve space inside each panel for labels at both ends of the bars.
        values = [value for deltas in summaries[title].values() for value in deltas]
        lower, upper = min(0, min(values)), max(0, max(values))
        padding = max(3.0, (upper - lower) * 0.15)
        axis.set_xlim(lower - padding, upper + padding)
        axis.axvline(0, color="#334155", linewidth=0.9)
        axis.set_title(title, fontsize=FONT_BODY)
        axis.set_yticks(y_positions, labels=[f"{a}→{b}" for a, b in directions])
        # Identical coordinate spans give identical physical bar thickness,
        # including the one-direction panel in the lower-right corner.
        axis.set_ylim(-0.55, 1.55)
        axis.set_xlabel("相对基础十特征 BN 的错误数变化（个）")
        axis.grid(axis="x", alpha=0.25, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.invert_yaxis()
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.975), fontsize=FONT_BODY)
    figure.suptitle("加入几何特征后，几组错误如何变化", y=1.025, fontsize=FONT_HEADING)
    figure.text(
        0.5, 0.005,
        f"负值表示错误减少；全部采用基础预处理，同一组 {sample_count:,} 个训练集外折样本。",
        ha="center", fontsize=FONT_NOTE,
    )
    figure.tight_layout(rect=(0.02, 0.055, 0.98, 0.91), h_pad=1.3, w_pad=1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return {"n": int(sample_count or 0), "pairs": summaries}


def _load_historical_final_accuracy(repository_root: Path) -> dict[str, float]:
    """Read only the three aggregate accuracy rows needed for the comparison plot."""
    path = repository_root / "assignment2" / "results" / "results.csv"
    required = {"P-B", "P-C", "BN-STSk"}
    found: dict[str, float] = {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row.get("experiment")
            if row.get("stage") != "final-test" or name not in required:
                continue
            if int(row.get("n_eval", 0)) != 10_000:
                raise ValueError("historical official-test aggregates must describe 10,000 cases")
            if int(row.get("seed", -1)) != 2026:
                raise ValueError("historical official-test aggregate seed differs from 2026")
            if name in found:
                raise ValueError(f"duplicate historical accuracy row for {name}")
            found[name] = float(row["accuracy"])
    if set(found) != required:
        raise ValueError("historical official-test accuracy aggregates are incomplete")
    return found


def _n0_n1_feature_agreement(run_dir: Path, *, require_full_splits: bool) -> tuple[int, int]:
    """Count exact N0/N1 feature rows from the saved teacher cache."""
    cache_path = run_dir / "data" / "features.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        if not {"N0", "0.2", "0.35"}.issubset(cache.files):
            raise ValueError("saved feature cache lacks N0 or a registered geometry-cut matrix")
        n0 = np.asarray(cache["N0"])
        expected_n = 60_000 if require_full_splits else n0.shape[0]
        if n0.shape != (expected_n, 10) or n0.dtype != np.uint8:
            raise ValueError("saved N0 feature cache has an invalid shape or type")
        results: list[int] = []
        for cut in ("0.2", "0.35"):
            n1 = np.asarray(cache[cut])
            if n1.shape != (expected_n, 12) or n1.dtype != np.uint8:
                raise ValueError(f"saved N1 feature cache for cut {cut} has an invalid shape or type")
            results.append(int(np.count_nonzero(np.all(n0 == n1[:, :10], axis=1))))
    if results[0] != results[1]:
        raise ValueError("N0/N1 feature agreement must be stable across geometry cuts")
    return expected_n, results[0]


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
            axis.set_title(f"{row} / {architecture}", fontsize=FONT_BODY)
            axis.set_xticks(range(10), labels=range(10), fontsize=FONT_NOTE)
            axis.set_yticks(range(10), labels=range(10), fontsize=FONT_NOTE)
            if row_index == len(rows) - 1:
                axis.set_xlabel("预测类别", fontsize=FONT_NOTE)
            if column_index == 0:
                axis.set_ylabel("真实类别", fontsize=FONT_NOTE)
            axis.tick_params(length=1.5, pad=1)
    figure.suptitle("MNIST 训练集同一外折划分：十个模型变体的混淆矩阵", fontsize=FONT_TITLE)
    figure.subplots_adjust(left=0.08, right=0.87, top=0.96, bottom=0.035, hspace=0.38, wspace=0.24)
    if image is not None:
        color_axis = figure.add_axes((0.90, 0.18, 0.025, 0.62))
        bar = figure.colorbar(image, cax=color_axis)
        bar.set_label("该真实类别内的比例（%）", fontsize=FONT_NOTE)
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


def geometry_availability_details(path: Path, feature_info: dict[str, Any]) -> str:
    """Explain state-zero coverage from saved, mutually exclusive train reasons."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    n = int(feature_info["n"])
    if payload.get("n") != n or n <= 0:
        raise ValueError("geometry reason sample count differs from the feature cache")
    g = payload["G_zero"]
    q = payload["Q_zero_primary_reason"]
    g_path = payload["G_short_or_empty_breakdown"]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
           for group in (g, q, g_path) for value in group.values()):
        raise ValueError("geometry reason counts must be nonnegative integers")
    if (sum(g.values()) != feature_info["counts"]["G"][0]
            or sum(q.values()) != feature_info["counts"]["Q"][0]
            or sum(g_path.values()) != g["short_or_empty_path"]):
        raise ValueError("geometry reason counts differ from saved state-zero frequencies")
    rows = (
        ("G", "主骨架少于两个端点", g_path.get("fewer_than_two_main_endpoints", 0)),
        ("G", "已有端点，但路径长度小于 8 像素", g_path.get("path_shorter_than_8_with_endpoints", 0)),
        ("G", "帽段或主体缺少明确主轴", g.get("unreliable_cap_or_body_pca", 0)),
        ("Q", "存在多个骨架连通块", q.get("multiple_components", 0)),
        ("Q", "主骨架含环", q.get("cycle_in_main_component", 0)),
        ("Q", "主骨架含分支", q.get("branch_in_main_component", 0)),
        ("Q", "通过拓扑条件后，局部切线方向仍不明确", q.get("unreliable_local_tangent", 0)),
    )
    if sum(value for name, _, value in rows if name == "G") != feature_info["counts"]["G"][0] or sum(
        value for name, _, value in rows if name == "Q"
    ) != feature_info["counts"]["Q"][0]:
        raise ValueError("the report contains an unrecognized geometry reason")
    lines = [
        "### 几何适用条件与覆盖范围", "",
        "以下计数来自训练集保存的骨架诊断记录。G 按路径与主轴条件归类；Q 按多连通块、环、分支、局部切线的顺序归类。同一图像在每个特征中归入一个主要原因，保证计数互斥。", "",
        "| 特征 | 状态 0 的主要原因 | 样本数 | 占全部训练图像 |",
        "|---|---|---:|---:|",
    ]
    lines.extend(f"| {name} | {label} | {value:,} | {value / n:.2%} |" for name, label, value in rows)
    lines.extend([
        "",
        "闭环数字和带交汇的写法在二维图像中保留完整形状，但其骨架超出简单开放路径的适用范围。G 的主要限制来自端点主路径的构造；Q 的主要限制来自环和分支的拓扑筛选。28×28 图像的骨架化也会将局部粘连或像素化交汇编码为分支。",
        "",
        "局部主轴以像素坐标的协方差估计。当帽段或主体近似圆弧、各方向分散程度相近时，两个特征值较接近，主轴方向归入测量保留状态。新候选的凹口与梯度方向直接在归一化图像上测量，覆盖闭环和多分支形态，补充主路径特征的覆盖范围。", "",
    ])
    return "\n".join(lines)


def render_course_report(
    repository_root: str | Path,
    *,
    development_run: str | Path,
    final_run: str | Path,
    output_path: str | Path,
    diagnostics_json: str | Path | None = None,
    geometry_diagnostics_json: str | Path | None = None,
    repair_summary_json: str | Path | None = None,
    source_root: str | Path | None = None,
    require_full_splits: bool = True,
) -> str:
    """Render the Chinese reader-focused report from saved aggregate predictions."""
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

    pipeline_path = figures_dir / "method_pipeline.png"
    build_method_pipeline_figure(output_path=pipeline_path)
    dag_path = figures_dir / "v2_dag.png"
    dag_info = build_fixed_bn_dag_figure(output_path=dag_path, source_root=package_dir)
    ablation_path = figures_dir / "teacher_ablation.png"
    ablation_info = build_teacher_ablation_figure(dev, output_path=ablation_path)
    error_pair_path = figures_dir / "teacher_error_pairs.png"
    error_pair_info = build_teacher_error_pair_figure(dev, output_path=error_pair_path)
    feature_path = figures_dir / "teacher_feature_distributions.png"
    feature_info = build_teacher_feature_distribution_figure(
        dev, output_path=feature_path, require_full_splits=require_full_splits,
    )
    geometry_details = ""
    if geometry_diagnostics_json is not None:
        geometry_path = Path(geometry_diagnostics_json)
        if not geometry_path.is_absolute():
            geometry_path = root / geometry_path
        geometry_path.resolve().relative_to(root)
        geometry_details = geometry_availability_details(geometry_path, feature_info)
    repair_details = ""
    if repair_summary_json is not None:
        from assignment2.research_v3.repair_report import read_summary, compact_summary
        repair_path = Path(repair_summary_json)
        if not repair_path.is_absolute():
            repair_path = root / repair_path
        repair_path.resolve().relative_to(root / "assignment2/runs")
        repair_details = compact_summary(read_summary(repair_path))
    final_cm_path = figures_dir / "locked_official_confusion.png"
    final_cm = build_locked_confusion_figure(final, output_path=final_cm_path)
    error_path = figures_dir / "teacher_outer_errors.png"
    error_examples = build_teacher_error_figure(
        dev, run_dir=dev["run_dir"], output_path=error_path,
    )

    dev_nb = _pooled_saved_predictions(dev, "N1+G+Q", "NB")[2]
    dev_bn = _pooled_saved_predictions(dev, "N1+G+Q", "BN")[2]
    final_nb = _pooled_saved_predictions(final, "N1+G+Q", "NB")[2]
    final_bn = _pooled_saved_predictions(final, "N1+G+Q", "BN")[2]
    history = _load_historical_final_accuracy(root)
    accuracy_path = figures_dir / "official_accuracy_comparison.png"
    build_official_accuracy_figure(
        history,
        full_nb_accuracy=float(final_nb["accuracy"]),
        full_bn_accuracy=float(final_bn["accuracy"]),
        output_path=accuracy_path,
    )

    selected_cuts = {
        int(item["fold"]): float(item["chosen"])
        for item in dev["payload"]["selections"]
    }
    if set(selected_cuts) != set(analysis.EXPECTED_FOLDS):
        raise ValueError("development report requires one saved geometry-cut choice per fold")
    selections = dev["payload"]["selections"]
    outer_entries = dev["payload"]["results"]
    development_n = len(_pooled_saved_predictions(dev, "N1+G+Q", "BN")[0])
    fit_sizes = sorted({int(item["fit_n"]) for item in outer_entries})
    validation_sizes = sorted({int(item["validation_n"]) for item in outer_entries})
    inner_fit_sizes = sorted({int(item["fit_n"]) for item in selections})
    inner_validation_sizes = sorted({int(item["validation_n"]) for item in selections})
    if any(len(sizes) != 1 for sizes in (
        fit_sizes, validation_sizes, inner_fit_sizes, inner_validation_sizes,
    )):
        raise ValueError("report requires consistent saved inner and outer split sizes")
    final_cut = float(final["payload"]["config"]["cut"])
    structure_delta = 100.0 * (float(final_bn["accuracy"]) - float(final_nb["accuracy"]))
    legacy_delta = 100.0 * (float(final_bn["accuracy"]) - history["BN-STSk"])
    if len(error_examples) < 3:
        raise ValueError("the report needs at least three saved outer-fold error examples")

    lines = [
        "# MNIST 手写数字识别：从像素到概率分类",
        "",
        "## 任务与方法概览",
        "",
        "输入为 28×28 灰度手写数字图像，输出为 0 到 9 共十类数字。本研究比较像素朴素贝叶斯与语义特征贝叶斯网络，通过特征消融和固定结构建模优化整体准确率。研究包括 V2 锁定评估、训练集特征优化，以及 Bonus 条件门控扩展三个部分。",
        "",
        f"![像素到类别概率的流程](research_v2/figures/method_pipeline.png)",
        "",
        "图 1. 前景提取与归一化作为各特征模型固定使用的基础操作：用像素 >64 的前景掩模定位外框，清理面积 <3 的孤立连通块；灰度裁切区域按比例缩放，最长边为 20 像素，再按灰度质心放到 28×28 画布中心。测量掩模与灰度输入分开处理，保留有效灰度和原有孔洞拓扑。特征测量基于归一化后的静态图像。",
        "",
        "像素朴素贝叶斯假设：给定类别后，各像素彼此独立，",
        "",
        "$$P(Y, X_1,\\ldots,X_{784}) = P(Y)\\prod_{i=1}^{784}P(X_i\\mid Y).$$",
        "",
        "Bernoulli 版本用像素 >128 编码前景/背景；Categorical 版本把灰度分成 0、1–63、64–159、160–255 四档。两者保留整幅图的像素位置，以类条件独立分解估计各像素的概率。",
        "",
        "摘要特征网络则显式保留少量形状线索。给定数字类别后，默认认为不同特征大体条件独立，只为两组可能相关的形状量加入依赖：",
        "",
        "$$P(Y,\\mathbf X)=P(Y)\\prod_{Z\\in\\{A,V,L,K,R_u,R_l,H,C,G,Q\\}}P(Z\\mid Y)P(E\\mid C,Y)P(J\\mid H,Y).$$",
        "",
        "每个条件概率使用拉普拉斯平滑：观察次数加 1，避免未见组合得到零概率；分类时把各因子的对数概率相加并归一化为十类后验。和同一组特征上的朴素贝叶斯比较，可以观察增加这两条依赖是否带来收益。",
        "",
        "对 r 个状态、父状态为 p 的变量，CPT 估计为 $P(F=s\\mid p)=(N_{p,s}+1)/(N_p+r)$；类别先验为 $(N_y+1)/(N+10)$。所有因子按同一个全局网络对十类统一评分。",
        "",
        "![十二特征网络结构](research_v2/figures/v2_dag.png)",
        "",
        f"图 2. 类别节点 Y 指向全部 12 个特征；另外两条边是 C→E 和 H→J。网络共有 {dag_info['nodes']} 个节点、{dag_info['edges']} 条边。",
        "",
        "## 特征表示与网络设计",
        "",
        "下表逐一给出 V2 的十二个特征。空间分区均相对于清理后的前景外框；连续量按切点从小到大编码，等于切点时进入后一档。",
        "",
        "| 特征 | 含义与测量方式 | 离散化/状态含义 | 设计目的 |",
        "|---|---|---|---|",
        "| A | 外框宽度/高度 | 切点 0.45、0.65、0.85，4 档 | 区分窄长与宽扁形状 |",
        "| V | （上 1/3 灰度墨量 − 下 1/3 墨量）/总墨量 | 切点 −0.15、0、0.15，4 档 | 记录墨迹偏上或偏下 |",
        "| L | （左半墨量 − 右半墨量）/总墨量 | 切点 −0.15、0、0.15，4 档 | 记录墨迹偏左或偏右 |",
        "| K | 中间 1/3 高度范围的墨量/总墨量 | 切点 0.25、0.40、0.55，4 档 | 记录中部的笔画密度 |",
        "| Ru | 外框高度 30% 处及相邻两行的前景连续段数中位数 | 0、1、2、≥3 | 描述上部横向截面穿过几段墨迹 |",
        "| Rl | 外框高度 70% 处及相邻两行的同类计数 | 0、1、2、≥3 | 描述下部横向截面 |",
        "| H | 背景中的封闭区域，忽略面积 <2 的小孔 | 0 无孔；1 单孔偏上；2 单孔居中；3 单孔偏下；4 至少两孔 | 记录孔洞数量与位置 |",
        "| C | 面积 ≥3 的八连通前景块数量 | 0、1、2、≥3 | 描述断开的墨迹 |",
        "| E | Zhang 骨架上八邻域中仅有一个邻居的端点数量 | 0、1、2、3、≥4 | 描述线条末端 |",
        "| J | 骨架邻域交叉数 ≥3 的候选像素，合并相邻候选后计区域数 | 0、1、2、≥3 | 描述线条交汇，避免邻近分支重复计数 |",
        "| G | 确定性主路径前 1/4 与余下 3/4 的方向关系 | 0 不可测；1 短斜帽接近竖直主体；2 横帽接斜主体；3 弧形顶端；4 其他可测形态 | 补充整体姿态 |",
        "| Q | 主骨架路径上三处局部切线的转角符号 | 0 不可测；1 近直线；2 偏顺时针；3 偏逆时针；4 双向强转 | 补充弯曲方向 |",
        "",
        "G/Q 补充主路径姿态与曲率信息。G/Q 状态 0 表示按当前几何规则保留的不可测状态，并作为离散类别参与 CPT 学习；H=0 表示有效的无孔状态。路径方向由端点坐标确定，测量含义为静态几何方向。",
        "",
        "G 将主路径划分为前 1/4 的“帽段”与后 3/4 的“主体”。主路径采用骨架端点间最长的最短路径，端点坐标约定保证测量可复现。G 优先编码顶端弧形，其余形态由帽段水平跨度/外框高度、帽段与水平的角度、主体与竖直的角度共同确定。帽宽切点在训练内从 0.20/0.35 选择，其余角度规则固定。",
        "",
        "Q 的适用对象为单连通块、两端点、简单开放且长度至少 8 像素的骨架路径。在弧长 20%、50%、80% 处估计局部切线，15° 以内的转角视为弱转，其余按符号编码。闭环、分支和方向不明确的形状归入状态 0。局部主轴的可靠性要求最大/最小特征值之比至少为 2，使方向估计具有明确的主轴。",
        "",
        f"![训练集中的 G/Q 状态分布](research_v2/figures/teacher_feature_distributions.png)",
        "",
        f"图 3. 固定切点 0.20 下的训练集形态状态分布。G/Q 各柱数量均合计 {feature_info['n']:,} 张；状态 0 的 G 有 {feature_info['counts']['G'][0]:,} 张（{feature_info['counts']['G'][0] / feature_info['n']:.1%}），Q 有 {feature_info['counts']['Q'][0]:,} 张（{feature_info['counts']['Q'][0] / feature_info['n']:.1%}）。覆盖率衡量几何定义的适用范围，删除重训的消融衡量特征对整体分类的作用。",
        "",
        *geometry_details.splitlines(),
        "",
        "C 与 E 分别描述连通块与端点，H 与 J 分别描述孔洞和分支。固定边 C→E、H→J 对这些类条件关系进行建模。所有数字共享同一个 DAG，并通过各类别的 CPT 参数体现形状分布差异。",
        "",
        "## 实验设计与结果",
        "",
        f"开发比较使用 MNIST 训练集的 {development_n:,} 张图像，按类别分层分成 {len(selections)} 个互斥外折，随机种子为 2026。每折用 {fit_sizes[0]:,} 张训练、在 {validation_sizes[0]:,} 张外折样本上预测，再合并各折结果。选切点时，将该折训练部分再分为 {inner_fit_sizes[0]:,} 张内层训练与 {inner_validation_sizes[0]:,} 张内层验证，比较 G 的 0.20/0.35 两个切点；选择标准是 G+Q 的 NB 与 BN 平均准确率，平局选 0.20。选定后用全部外折训练样本重新拟合，该折切点供所有特征组合和分类器共用。",
        "",
        f"六折结果用于开发阶段的候选比较，划分单位为图像样本。锁定阶段在全部训练集上选定切点 {final_cut:.2f} 后，评估 {final_cm['n']:,} 张官方测试图像。该测试集也用于早期 V1 评估；V2 的特征与切点选择使用训练集内部划分。本文分别列示开发外折结果与锁定测试结果。",
        "",
        f"![六折外折中的特征与模型对比](research_v2/figures/teacher_ablation.png)",
        "",
        f"图 4. 四种特征输入的六折合并准确率与宏 F1。蓝色为同特征朴素贝叶斯，红色为固定网络，纵轴下界为 {ablation_info['ylimits'][0]:g}%。完整 BN 的准确率为 {_format_percent(dev_bn['accuracy'])}、宏 F1 为 {_format_percent(dev_bn['macro_f1'])}；同输入 NB 分别为 {_format_percent(dev_nb['accuracy'])}、{_format_percent(dev_nb['macro_f1'])}。",
        "",
        f"相同十二特征和相同锁定测试样本上的 BN/NB 准确率差为 {structure_delta:+.2f} 个百分点，衡量固定依赖结构的作用。旧十特征 BN 与十二特征 BN 的准确率分别为 {_format_percent(history['BN-STSk'])} 和 {_format_percent(final_bn['accuracy'])}，差值为 {legacy_delta:+.2f} 个百分点，反映输入组合与模型版本的整体变化。",
        "",
        f"![官方测试准确率比较](research_v2/figures/official_accuracy_comparison.png)",
        "",
        f"图 5. 五种方法的官方测试准确率：Bernoulli 像素 NB {_format_percent(history['P-B'])}、四档灰度像素 NB {_format_percent(history['P-C'])}、旧十特征 BN {_format_percent(history['BN-STSk'])}、完整十二特征 NB {_format_percent(final_nb['accuracy'])}、最终 BN {_format_percent(final_bn['accuracy'])}。历史四档灰度像素 NB 的准确率仍高于本次锁定模型。",
        "",
        f"![锁定十二特征 BN 的官方测试混淆矩阵](research_v2/figures/locked_official_confusion.png)",
        "",
        f"图 6. 锁定 V2 在 {final_cm['n']:,} 张官方测试图像上的混淆矩阵。行是真实类别，列是预测类别，格内数字与颜色条均以样本数计。准确率为 {_format_percent(final_cm['accuracy'])}，误分类主要集中于外形相近的数字对。",
        "",
        f"![同一六折外折中的方向性错误变化](research_v2/figures/teacher_error_pairs.png)",
        "",
        f"图 7. 加入 G、Q 和 G+Q 相对基础十特征 BN 的方向性混淆变化。计数来自相同的 {error_pair_info['n']:,} 个训练集外折样本；负值表示错误减少，正值表示错误增加。",
        "",
        "几何特征产生整体收益，也改变局部错误分布。G 单独加入时减少 7→4；G+Q 组合中该混淆回升。Q 减少 3→5，同时增加反向 5→3。2→5 在几何版本中增加。后续特征优化结合完整混淆矩阵和整体指标选择统一配置。",
        "",
        "以下三个外折误分类样本的真实数字为 " + "、".join(str(item["truth"]) for item in error_examples) + "，预测为 " + "、".join(str(item["prediction"]) for item in error_examples) + "。样本展示了离散摘要中较难区分的局部轮廓与整体姿态。",
        "",
        "![三个 MNIST 外折错误示例](research_v2/figures/teacher_outer_errors.png)",
        "",
        "同特征 NB/BN 对照用于评价概率结构，不同特征组合用于评价输入表示。结果分析结合准确率、宏 F1 和方向性混淆，以描述性比较呈现整体表现及类别差异。",
        "",
        "## 特征取舍与新模块探索",
        "",
        "在固定基础预处理下，逐项删除特征并重训 CPT，再比较背景凹口、局部方向与二阶矩等替换模块。候选保持十二个语义特征和两条固定依赖边，使用训练集六折比较准确率、宏 F1 和完整混淆结构。各特征的状态、消融结果、网络结构及相关研究基准见[特征消融与设计说明](feature_review.md)。该阶段结果用于开发选型，后续评估采用冻结候选。",
        "",
        "## Bonus：基于形状的条件门控",
        "",
        "门控扩展根据可观察的孔洞状态分配端点与分支信息：H=0 时编码端点 GE，H>0 时编码分支 GJ。关闭状态设为独立编码 0，固定依赖为 H→GE、H→GJ，两个变量各有五个状态。训练与预测采用相同编码，并由平滑 CPT 统一计算十类后验。",
        "",
        "该扩展关联[上下文特定独立性](https://arxiv.org/abs/1302.3562)与[门控贝叶斯网络](https://www.ida.liu.se/department/news/2017.en.shtml)研究。本项目采用固定网络中的条件特征编码，作为 Bonus 展示其设计与训练集对照；课程采用方式待与助教确认。文献依据和完整实验见[Bonus 设计说明](feature_review.md)。",
        "",
    ]

    from assignment2.research_v3.gating_visualization import report_section as gating_report_section
    lines.extend(gating_report_section(root))
    from assignment2.research_v3.core_gating_report import report_section as core_gating_report_section
    lines.extend(core_gating_report_section(root))
    if repair_details:
        lines.extend(["## 额外实验：保留孔洞的端点连接", "", repair_details, ""])

    if diagnostics is not None:
        manual = diagnostics["manual"]
        sample_count = int(manual["b0"]["count"])
        teacher_only = manual["protocols"]["teacher-only"]["B0_score"]["metrics"]
        old_manual = teacher_only["legacy_BN"]
        full_manual = teacher_only["N1+G+Q__BN"]
        old_correct = int(sum(int(old_manual["confusion_matrix"][i][i]) for i in range(10)))
        full_correct = int(sum(int(full_manual["confusion_matrix"][i][i]) for i in range(10)))
        lines.extend([
            "## 人工输入诊断",
            "",
            f"一份历史人工标注池共有 {sample_count} 张图像。只用 MNIST 训练的旧十特征 BN 在这批样本上答对 {old_correct}/{sample_count}（{_format_percent(old_manual['accuracy'])}），十二特征 BN 答对 {full_correct}/{sample_count}（{_format_percent(full_manual['accuracy'])}）。",
            "",
            "该历史反馈池用于检查模型对人工输入形态的响应。部分样本也参与过其他诊断流程的训练，故本文将这些结果列为探索性诊断；用户输入上的泛化评价采用后续独立批次。",
            "",
        ])
    else:
        lines.extend([
            "## 人工输入诊断",
            "",
            "历史人工反馈池用于探索性诊断；用户输入上的泛化评价采用独立批次。",
            "",
        ])

    lines.extend([
        "## 局限与结论",
        "",
        "V2 通过十二个离散状态形成小型、可解释的概率模型。G/Q 的覆盖范围由主路径和拓扑约束决定，状态 0 的类条件分布也参与分类。开发外折显示几何状态对整体识别有补充作用；锁定测试中，四档灰度像素 NB 表现更高。",
        "",
        "后续特征优化以背景凹口、局部方向和整体斜向分布补充轮廓信息，在相同训练外折上取得更高的全局准确率。核心方案采用固定语义特征与统一 DAG；Bonus 研究条件门控。候选筛选使用开发外折，因此后续独立评估是检验泛化表现的下一阶段。",
        "",
        "## 参考资料",
        "",
        "1. LeCun、Cortes 与 Burges：[MNIST 数据库说明](https://yann.lecun.org/exdb/mnist/)。",
        "2. Liu 等：[手写数字识别技术的基准比较](https://doi.org/10.1016/S0031-3203(03)00085-2)。",
        "3. Behnke、Pfister 与 Rojas：[骨架与结构图手写数字识别](https://www.inf.fu-berlin.de/inst/ag-ki/rojas_home/documents/1997/Recognition_of_Handwritten_Digits.pdf)。",
        "4. Tashman：[预测评估设计综述](https://doi.org/10.1016/S0169-2070(00)00065-0)。",
        "",
        "参考资料支持数据来源、特征设计与评估方法；本项目结果来自保存预测的复算。",
        "",
    ])

    report = _normalize_local_markdown_links(
        "\n".join(lines), repository_root=root, report_path=destination,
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
    """Compatibility entry that writes the same single course report."""
    if final_run is None:
        raise ValueError("the reader-focused course report requires a locked final aggregate")
    return render_course_report(
        repository_root,
        development_run=development_run,
        final_run=final_run,
        output_path=output_path,
        source_root=source_root,
        require_full_splits=require_full_splits,
    )

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--final-run", type=Path, required=True)
    parser.add_argument("--diagnostics-json", type=Path,
                        help="saved aggregate-only UI/manual diagnostics JSON")
    parser.add_argument("--geometry-diagnostics-json", type=Path,
                        help="saved aggregate G/Q availability reasons from train geometry records")
    parser.add_argument("--repair-summary-json", type=Path,
                        help="completed train-only endpoint-repair ablation summary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() == (args.root.resolve() / "assignment2/report.md").resolve():
        parser.error("the canonical report is generated by assignment2.research_v3.report")
    render_course_report(
        args.root,
        development_run=args.development_run,
        final_run=args.final_run,
        output_path=args.output,
        diagnostics_json=args.diagnostics_json,
        geometry_diagnostics_json=args.geometry_diagnostics_json,
        repair_summary_json=args.repair_summary_json,
        source_root=args.source_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
