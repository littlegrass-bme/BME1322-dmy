"""Generate fixed Assignment 2 figures and auditable evidence.

The training-statistic figures use only the official MNIST training split.
The official test split is opened separately and only for final-prediction
checks and deterministic misclassification examples. Importing this module
does not load data or create files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

if __package__:
    from . import data_pipeline
    from .bayes_net import (
        BN_DAG_EDGES,
        BN_NODE_NAMES,
        FEATURE_CARDINALITIES,
        FEATURE_NAMES,
        _clean_foreground,
        _foreground_bbox,
        extract_legacy_features as extract_features,
    )
    from .evaluation import compute_classification_metrics
else:
    import sys

    _parent = str(Path(__file__).resolve().parent.parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)
    from assignment2 import data_pipeline
    from assignment2.bayes_net import (
        BN_DAG_EDGES,
        BN_NODE_NAMES,
        FEATURE_CARDINALITIES,
        FEATURE_NAMES,
        _clean_foreground,
        _foreground_bbox,
        extract_legacy_features as extract_features,
    )
    from assignment2.evaluation import compute_classification_metrics


EXPERIMENT_IDS = ("P-B", "P-C", "F-S", "F-ST", "F-STSk", "BN-STSk")
PIXEL_THRESHOLD = 128
STRUCTURE_THRESHOLD = 64
BERNOULLI_ALPHA = 1.0
ERROR_CASE_COUNT = 3
FIGURE_FILENAMES = {
    "confusion_matrices": "confusion_matrices_final_test.png",
    "dag": "bayesian_network_dag.png",
    "feature_distribution": "training_feature_distribution.png",
    "bernoulli_likelihood": "bernoulli_likelihood.png",
    "errors": "bn_error_cases.png",
}
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ASSIGNMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = _ASSIGNMENT_DIR / "runs"
DEFAULT_FIGURES_DIR = _ASSIGNMENT_DIR / "figures"
_SOURCE_FILES = (
    "data_pipeline.py",
    "naive_bayes.py",
    "bayes_net.py",
    "evaluation.py",
    "experiments.py",
    "main.py",
    "assignment2_plan.md",
    "assignment_2.md",
)


class VisualizationInputError(ValueError):
    """Raised when saved T5 artifacts do not match the frozen run."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_path(root: Path, name: str) -> Path:
    if name.endswith(".py"):
        return root / "assignment2" / name
    return root / name


def verify_source_hashes(
    project_root: str | Path, configs: dict[str, Any]
) -> dict[str, str]:
    """Require all T5 source hashes recorded in configs.json to still match."""
    root = Path(project_root).resolve()
    expected = configs.get("source_sha256")
    run_expected = configs.get("run_identity", {}).get("source_sha256")
    if not isinstance(expected, dict) or expected != run_expected:
        raise VisualizationInputError(
            "configs.json source hashes are missing or disagree with run_identity"
        )
    missing = sorted(set(_SOURCE_FILES) - set(expected))
    if missing:
        raise VisualizationInputError(
            "configs.json lacks required source hashes: " + ", ".join(missing)
        )
    actual: dict[str, str] = {}
    for name in _SOURCE_FILES:
        path = _source_path(root, name)
        if not path.is_file():
            raise VisualizationInputError(f"required source file is missing: {path}")
        actual[name] = sha256_file(path)
        if actual[name] != expected[name]:
            raise VisualizationInputError(
                f"source hash mismatch for {name}; saved results do not match current code"
            )
    return actual


def validate_frozen_dag(
    node_names: Iterable[str] = BN_NODE_NAMES,
    edges: Iterable[tuple[str, str]] = BN_DAG_EDGES,
) -> dict[str, Any]:
    """Validate and return the exact hand-authored 11-node, 12-edge DAG."""
    nodes = tuple(node_names)
    edge_list = tuple(tuple(edge) for edge in edges)
    expected_nodes = ("Y",) + tuple(FEATURE_NAMES)
    expected_edges = tuple(("Y", name) for name in FEATURE_NAMES) + (
        ("C", "E"),
        ("H", "J"),
    )
    if nodes != expected_nodes or edge_list != expected_edges:
        raise VisualizationInputError("DAG does not match the frozen feature graph")
    if len(nodes) != 11 or len(edge_list) != 12 or len(set(edge_list)) != 12:
        raise VisualizationInputError("frozen DAG must contain 11 nodes and 12 edges")
    parents = {node: [] for node in nodes}
    for source, target in edge_list:
        if source not in parents or target not in parents:
            raise VisualizationInputError("DAG edge references an unknown node")
        parents[target].append(source)
    if any(len(parents[name]) > 2 for name in FEATURE_NAMES):
        raise VisualizationInputError("DAG feature has more than two parents")
    return {
        "node_names": list(nodes),
        "edges": [list(edge) for edge in edge_list],
        "feature_parent_map": {
            name: list(parents[name]) for name in FEATURE_NAMES
        },
    }


def feature_distribution_statistics(
    features: object,
    labels: object,
    cardinalities: Iterable[int] = FEATURE_CARDINALITIES,
) -> dict[str, Any]:
    """Count and normalize discrete feature states using supplied train rows."""
    values = np.asarray(features)
    y = np.asarray(labels)
    cards = tuple(int(value) for value in cardinalities)
    if values.ndim != 2 or values.shape[1] != len(cards):
        raise ValueError("features must have shape (n_samples, number of cardinalities)")
    if y.ndim != 1 or y.shape[0] != values.shape[0]:
        raise ValueError("labels must have shape (n_samples,)")
    if values.dtype.kind not in "iu" or y.dtype.kind not in "iu":
        raise ValueError("features and labels must have integer dtypes")
    if np.any(y < 0) or np.any(y > 9):
        raise ValueError("labels must be in the range 0..9")
    if values.size and (np.any(values < 0) or np.any(values >= np.asarray(cards))):
        raise ValueError("feature states exceed their frozen cardinalities")

    class_counts = np.bincount(y.astype(np.int64, copy=False), minlength=10)
    counts: list[list[list[int]]] = []
    probabilities: list[list[list[float]]] = []
    for feature_index, cardinality in enumerate(cards):
        per_class: list[list[int]] = []
        per_class_probabilities: list[list[float]] = []
        for class_id in range(10):
            selected = values[y == class_id, feature_index]
            state_counts = np.bincount(
                selected.astype(np.int64, copy=False), minlength=cardinality
            )[:cardinality]
            per_class.append([int(count) for count in state_counts])
            denominator = int(class_counts[class_id])
            if denominator:
                per_class_probabilities.append(
                    [float(count / denominator) for count in state_counts]
                )
            else:
                per_class_probabilities.append([0.0] * cardinality)
        counts.append(per_class)
        probabilities.append(per_class_probabilities)
    return {
        "class_counts": [int(value) for value in class_counts],
        "state_counts": counts,
        "conditional_probabilities": probabilities,
    }


def compute_bernoulli_likelihood(
    X_train: object,
    y_train: object,
    *,
    threshold: int = PIXEL_THRESHOLD,
    alpha: float = BERNOULLI_ALPHA,
) -> dict[str, Any]:
    """Compute P(pixel > threshold | class) with Bernoulli Laplace smoothing."""
    X = np.asarray(X_train)
    y = np.asarray(y_train)
    if X.ndim != 2 or X.shape[1] != 784 or X.dtype != np.uint8:
        raise ValueError("X_train must be raw uint8 pixels with shape (n, 784)")
    if y.ndim != 1 or y.shape[0] != X.shape[0] or y.dtype.kind not in "iu":
        raise ValueError("y_train must be an integer vector aligned with X_train")
    if y.size == 0 or np.any(y < 0) or np.any(y > 9):
        raise ValueError("y_train must contain labels 0..9 and at least one sample")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
        raise ValueError("threshold must be an integer")
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError("alpha must be a finite positive number")
    y64 = y.astype(np.int64, copy=False)
    binary = X > int(threshold)
    class_counts = np.bincount(y64, minlength=10).astype(np.int64)
    foreground_counts = np.zeros((10, 784), dtype=np.int64)
    for class_id in range(10):
        selected = binary[y64 == class_id]
        if selected.size:
            foreground_counts[class_id] = selected.sum(axis=0, dtype=np.int64)
    probabilities = (foreground_counts + float(alpha)) / (
        class_counts[:, None] + 2.0 * float(alpha)
    )
    return {
        "class_counts": class_counts,
        "foreground_counts": foreground_counts,
        "probabilities": probabilities,
        "threshold": int(threshold),
        "alpha": float(alpha),
    }


def select_error_cases(
    y_true: object,
    bn_predictions: object,
    *,
    n_cases: int = ERROR_CASE_COUNT,
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    """Choose top-count BN error pairs, with distinct true digits.

    Error pairs are sorted by descending observed count, then ascending true
    and predicted label. For each selected pair, the first official test index
    is used. At most one pair per true digit is selected.
    """
    truth = np.asarray(y_true)
    pred = np.asarray(bn_predictions)
    if truth.ndim != 1 or pred.shape != truth.shape or truth.size == 0:
        raise ValueError("truth and predictions must be aligned non-empty vectors")
    if truth.dtype.kind not in "iu" or pred.dtype.kind not in "iu":
        raise ValueError("truth and predictions must have integer dtypes")
    if np.any(truth < 0) or np.any(truth > 9) or np.any(pred < 0) or np.any(pred > 9):
        raise ValueError("truth and predictions must be in the range 0..9")
    if n_cases <= 0:
        raise ValueError("n_cases must be positive")
    wrong = truth != pred
    pair_values = truth[wrong].astype(np.int64) * 10 + pred[wrong].astype(np.int64)
    pair_counts = np.bincount(pair_values, minlength=100).reshape(10, 10)
    candidates: list[dict[str, int]] = []
    for true_label in range(10):
        for predicted_label in range(10):
            count = int(pair_counts[true_label, predicted_label])
            if count:
                candidates.append(
                    {
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "count": count,
                    }
                )
    candidates.sort(
        key=lambda item: (
            -item["count"],
            item["true_label"],
            item["predicted_label"],
        )
    )
    selected: list[dict[str, int]] = []
    used_true: set[int] = set()
    for pair in candidates:
        if pair["true_label"] in used_true:
            continue
        index = int(
            np.flatnonzero(
                (truth == pair["true_label"])
                & (pred == pair["predicted_label"])
            )[0]
        )
        selected.append({**pair, "official_test_index": index})
        used_true.add(pair["true_label"])
        if len(selected) == n_cases:
            break
    if len(selected) != n_cases:
        raise VisualizationInputError(
            f"only {len(selected)} distinct true-label error pairs are available"
        )
    return candidates, selected


def _resolve_path(path: str | Path | None, default: Path, project_root: Path) -> Path:
    if path is None:
        return default.resolve()
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = project_root / value
    return value.resolve()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise VisualizationInputError(f"cannot read JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise VisualizationInputError(f"JSON artifact must contain an object: {path}")
    return value


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _load_and_verify_train(
    runs_dir: Path, configs: dict[str, Any], data_dir: str | Path | None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    validation = data_pipeline.load_validation_data(data_dir)
    metadata = validation.metadata
    if int(metadata["train_samples"]) != 60000:
        raise VisualizationInputError("official training set must contain 60,000 rows")
    if int(metadata["seed"]) != 2026:
        raise VisualizationInputError("saved training split does not use seed 2026")
    config_data = configs.get("data_identity", {})
    identity = configs.get("run_identity", {})
    if metadata["manifest_sha256"] != config_data.get("manifest_sha256"):
        raise VisualizationInputError("current MNIST manifest differs from T5 run")
    if metadata["verified_file_sha256"] != config_data.get(
        "verified_train_file_sha256"
    ):
        raise VisualizationInputError("current train files differ from T5 run")
    if metadata["fit_indices_sha256"] != identity.get("fit_indices_sha256"):
        raise VisualizationInputError("fit split indices differ from T5 run")
    if metadata["validation_indices_sha256"] != identity.get(
        "validation_indices_sha256"
    ):
        raise VisualizationInputError("validation split indices differ from T5 run")
    digest_payload = {
        "manifest_sha256": metadata["manifest_sha256"],
        "verified_train_file_sha256": metadata["verified_file_sha256"],
    }
    if _canonical_json_sha256(digest_payload) != identity.get("train_data_sha256"):
        raise VisualizationInputError("training data identity differs from T5 run")

    indices_path = runs_dir / "mnist_split_seed-2026.npz"
    metadata_path = runs_dir / "mnist_split_seed-2026.json"
    if not indices_path.is_file() or not metadata_path.is_file():
        raise VisualizationInputError("saved T5 split artifacts are missing")
    with np.load(indices_path, allow_pickle=False) as saved:
        if not np.array_equal(saved["fit_indices"], validation.fit_indices):
            raise VisualizationInputError("saved fit indices differ from current split")
        if not np.array_equal(
            saved["validation_indices"], validation.validation_indices
        ):
            raise VisualizationInputError(
                "saved validation indices differ from current split"
            )
    if _load_json(metadata_path) != metadata:
        raise VisualizationInputError("saved split metadata differs from current data")

    fit_indices = validation.fit_indices.astype(np.int64, copy=False)
    validation_indices = validation.validation_indices.astype(np.int64, copy=False)
    all_indices = np.concatenate((fit_indices, validation_indices))
    if (
        all_indices.size != 60000
        or np.unique(all_indices).size != 60000
        or int(all_indices.min()) != 0
        or int(all_indices.max()) != 59999
    ):
        raise VisualizationInputError("fit/validation split does not cover 60,000 rows")
    X_train = np.empty((60000, 784), dtype=np.uint8)
    y_train = np.empty((60000,), dtype=np.int64)
    X_train[fit_indices] = validation.X_fit
    X_train[validation_indices] = validation.X_validation
    y_train[fit_indices] = validation.y_fit
    y_train[validation_indices] = validation.y_validation
    return X_train, y_train, metadata


def _load_and_verify_final_artifacts(
    runs_dir: Path,
    configs: dict[str, Any],
    results: list[dict[str, str]],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    stage = configs.get("stages", {}).get("final-test", {})
    if stage.get("test_loaded") is not True or int(stage.get("n_eval", -1)) != 10000:
        raise VisualizationInputError("T5 final-test stage metadata is incomplete")
    predictions_path = runs_dir / "predictions_final-test.npz"
    if not predictions_path.is_file():
        raise VisualizationInputError("saved final-test predictions are missing")
    with np.load(predictions_path, allow_pickle=False) as saved:
        ids = saved["experiment_ids"].tolist()
        if tuple(ids) != EXPERIMENT_IDS:
            raise VisualizationInputError("saved prediction order differs from T5 config")
        matrix = np.asarray(saved["predictions"])
        truth = np.asarray(saved["y_true"])
    if matrix.shape != (len(EXPERIMENT_IDS), 10000) or matrix.dtype.kind not in "iu":
        raise VisualizationInputError("saved final predictions have an invalid shape/dtype")
    if truth.shape != (10000,) or truth.dtype.kind not in "iu":
        raise VisualizationInputError("saved final test labels have an invalid shape/dtype")
    predictions = {
        experiment_id: matrix[index].astype(np.int64, copy=False)
        for index, experiment_id in enumerate(EXPERIMENT_IDS)
    }
    truth = truth.astype(np.int64, copy=False)
    result_by_id = {
        row["experiment"]: row
        for row in results
        if row.get("stage") == "final-test"
    }
    if tuple(result_by_id) != EXPERIMENT_IDS:
        raise VisualizationInputError("final-test result rows do not contain six configs")
    for experiment_id in EXPERIMENT_IDS:
        prediction = predictions[experiment_id]
        metrics = compute_classification_metrics(truth, prediction)
        row = result_by_id[experiment_id]
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            if not np.isclose(float(row[key]), float(metrics[key]), rtol=0.0, atol=1e-15):
                raise VisualizationInputError(
                    f"saved metrics disagree with predictions for {experiment_id}: {key}"
                )
        cm_path = runs_dir / row["confusion_matrix_path"]
        if not cm_path.is_file() or cm_path.parent.name != "confusion_matrix":
            raise VisualizationInputError(
                f"saved confusion matrix is missing or outside its directory: {cm_path}"
            )
        with cm_path.open("r", encoding="utf-8", newline="") as stream:
            cm_rows = list(csv.reader(stream))
        expected_header = ["true_label"] + [f"predicted_{label}" for label in range(10)]
        if len(cm_rows) != 11 or cm_rows[0] != expected_header:
            raise VisualizationInputError(f"invalid confusion matrix CSV: {cm_path}")
        saved_cm = np.asarray(
            [[int(value) for value in row[1:]] for row in cm_rows[1:]],
            dtype=np.int64,
        )
        if not np.array_equal(saved_cm, metrics["confusion_matrix"]):
            raise VisualizationInputError(
                f"confusion matrix disagrees with saved predictions for {experiment_id}"
            )
    return predictions, truth, result_by_id


def plot_final_confusion_matrices(
    matrix_by_id: dict[str, np.ndarray],
    metric_by_id: dict[str, dict[str, float]],
    output_path: str | Path,
) -> None:
    if tuple(matrix_by_id) != EXPERIMENT_IDS:
        raise ValueError("confusion matrices must follow the fixed six-config order")
    for experiment_id in EXPERIMENT_IDS:
        matrix = np.asarray(matrix_by_id[experiment_id])
        if matrix.shape != (10, 10) or matrix.dtype.kind not in "iu":
            raise ValueError("each confusion matrix must be an integer 10x10 array")
    common_vmax = max(
        1,
        max(int(np.asarray(matrix_by_id[experiment_id]).max()) for experiment_id in EXPERIMENT_IDS),
    )
    common_text_cutoff = common_vmax / 2.0
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    images = []
    for axis, experiment_id in zip(axes.flat, EXPERIMENT_IDS):
        matrix = np.asarray(matrix_by_id[experiment_id])
        image = axis.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=common_vmax,
            interpolation="nearest",
        )
        images.append(image)
        axis.set_title(
            f"{experiment_id}  |  Accuracy {metric_by_id[experiment_id]['accuracy']:.4f}",
            fontsize=11,
        )
        axis.set_xticks(range(10), labels=range(10), fontsize=8)
        axis.set_yticks(range(10), labels=range(10), fontsize=8)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        for true_label in range(10):
            for predicted_label in range(10):
                axis.text(
                    predicted_label,
                    true_label,
                    f"{int(matrix[true_label, predicted_label])}",
                    ha="center",
                    va="center",
                    color="white"
                    if matrix[true_label, predicted_label] > common_text_cutoff
                    else "black",
                    fontsize=6,
                )
    figure.suptitle(
        "Final-test confusion matrices (rows: true labels; columns: predictions)",
        fontsize=14,
    )
    figure.colorbar(images[-1], ax=list(axes.flat), shrink=0.83, label="Count")
    _save_figure(figure, output_path)


def plot_frozen_dag(output_path: str | Path) -> dict[str, Any]:
    graph = validate_frozen_dag()
    positions: dict[str, tuple[float, float]] = {"Y": (0.5, 0.91)}
    for index, name in enumerate(FEATURE_NAMES):
        positions[name] = (0.05 + index * 0.10, 0.45)

    figure, axis = plt.subplots(figsize=(16, 7.2), constrained_layout=True)
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(-0.13, 1.04)
    axis.axis("off")
    feature_edges = {("C", "E"), ("H", "J")}
    for source, target in BN_DAG_EDGES:
        start, end = positions[source], positions[target]
        edge_shrink = 39 if (source, target) == ("C", "E") else 54
        if (source, target) in feature_edges:
            rad = 0.72 if source == "H" else 0.0
            color, width, alpha = "#c65f00", 2.6, 1.0
        else:
            rad = 0.0
            color, width, alpha = "#52677d", 1.35, 0.62
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": width,
                "alpha": alpha,
                "shrinkA": edge_shrink,
                "shrinkB": edge_shrink,
                "connectionstyle": f"arc3,rad={rad}",
            },
            zorder=4,
        )
    for name, (x, y) in positions.items():
        root = name == "Y"
        circle = plt.Circle(
            (x, y),
            0.055 if root else 0.037,
            facecolor="#f4cb68" if root else "#dce8f2",
            edgecolor="#29445e",
            linewidth=1.6,
            zorder=3,
        )
        axis.add_patch(circle)
        axis.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            fontsize=12 if root else 10,
            fontweight="bold" if root else "normal",
            zorder=5,
        )
    axis.text(
        0.5,
        0.04,
        "Amber feature edges: C → E and H → J. All other arrows are Y → feature.",
        ha="center",
        va="center",
        fontsize=10,
        color="#703700",
    )
    axis.set_title("Frozen hand-authored Bayesian network (11 nodes, 12 edges)", fontsize=15)
    _save_figure(figure, output_path)
    return graph


def plot_training_feature_distributions(
    statistics: dict[str, Any], output_path: str | Path
) -> None:
    counts = statistics["state_counts"]
    probabilities = statistics["conditional_probabilities"]
    if len(counts) != len(FEATURE_NAMES) or len(probabilities) != len(FEATURE_NAMES):
        raise ValueError("feature statistics must include all ten frozen features")
    figure, axes = plt.subplots(2, 5, figsize=(16, 8), constrained_layout=True)
    image = None
    for feature_index, (axis, name, cardinality) in enumerate(
        zip(axes.flat, FEATURE_NAMES, FEATURE_CARDINALITIES)
    ):
        values = np.asarray(probabilities[feature_index], dtype=np.float64)
        feature_counts = np.asarray(counts[feature_index], dtype=np.int64)
        if values.shape != (10, cardinality) or feature_counts.shape != values.shape:
            raise ValueError(f"invalid state table for feature {name}")
        image = axis.imshow(values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        axis.set_title(f"{name} ({cardinality} states)")
        axis.set_xticks(range(cardinality), labels=range(cardinality), fontsize=8)
        axis.set_yticks(range(10), labels=range(10), fontsize=8)
        axis.set_xlabel("Discrete state")
        axis.set_ylabel("True digit")
    assert image is not None
    figure.suptitle(
        "Training-set feature distributions  |  P(state | digit), 60,000 train images",
        fontsize=14,
    )
    figure.colorbar(image, ax=list(axes.flat), shrink=0.84, label="Conditional proportion")
    _save_figure(figure, output_path)


def plot_bernoulli_likelihood(
    likelihood: dict[str, Any], output_path: str | Path
) -> None:
    probabilities = np.asarray(likelihood["probabilities"], dtype=np.float64)
    if probabilities.shape != (10, 784):
        raise ValueError("Bernoulli likelihood must have shape (10, 784)")
    figure, axes = plt.subplots(2, 5, figsize=(15, 7), constrained_layout=True)
    image = None
    for class_id, axis in enumerate(axes.flat):
        image = axis.imshow(
            probabilities[class_id].reshape(28, 28),
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axis.set_title(f"Digit {class_id}  (n={int(likelihood['class_counts'][class_id])})")
        axis.set_xticks([])
        axis.set_yticks([])
    assert image is not None
    figure.suptitle(
        f"Bernoulli foreground likelihood  |  P(pixel > {likelihood['threshold']} | Y), "
        f"Laplace α={likelihood['alpha']:g}, official train only",
        fontsize=14,
    )
    figure.colorbar(image, ax=list(axes.flat), shrink=0.84, label="Probability")
    _save_figure(figure, output_path)


def _error_case_visual_data(
    X_test: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    selected_cases: list[dict[str, int]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    selected_indices = np.asarray(
        [case["official_test_index"] for case in selected_cases], dtype=np.int64
    )
    feature_vectors = extract_features(X_test[selected_indices])
    for row, case in enumerate(selected_cases):
        index = int(case["official_test_index"])
        image = X_test[index].reshape(28, 28)
        clean_mask, skeleton = _clean_mask_and_skeleton(image)
        all_predictions = {
            experiment_id: int(predictions[experiment_id][index])
            for experiment_id in EXPERIMENT_IDS
        }
        feature_vector = {
            name: int(feature_vectors[row, feature_index])
            for feature_index, name in enumerate(FEATURE_NAMES)
        }
        records.append(
            {
                **case,
                "raw_pixel_sha256": hashlib.sha256(
                    np.asarray(image, dtype=np.uint8).tobytes(order="C")
                ).hexdigest(),
                "all_model_predictions": all_predictions,
                "feature_vector": feature_vector,
                "clean_mask_pixels": int(clean_mask.sum()),
                "skeleton_pixels": int(skeleton.sum()),
            }
        )
    return records


def _clean_mask_and_skeleton(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the fixed clean mask and skeletonize its foreground-bbox crop."""
    pixels = np.asarray(image)
    if pixels.shape != (28, 28):
        raise ValueError("error visualization expects a 28x28 image")
    clean_mask, _ = _clean_foreground(pixels > STRUCTURE_THRESHOLD)
    skeleton_full = np.zeros((28, 28), dtype=bool)
    bounds = _foreground_bbox(clean_mask)
    if bounds is not None:
        y0, y1, x0, x1 = bounds
        crop = clean_mask[y0 : y1 + 1, x0 : x1 + 1]
        skeleton_full[y0 : y1 + 1, x0 : x1 + 1] = skeletonize(
            crop, method="zhang"
        )
    return clean_mask, skeleton_full


def plot_error_cases(
    X_test: np.ndarray,
    selected_cases: list[dict[str, int]],
    case_evidence: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    if len(selected_cases) != ERROR_CASE_COUNT or len(case_evidence) != ERROR_CASE_COUNT:
        raise ValueError("exactly three error cases are required for the assignment")
    figure, axes = plt.subplots(
        ERROR_CASE_COUNT, 4, figsize=(16, 11), constrained_layout=True
    )
    for row_index, (axis_row, case, evidence) in enumerate(
        zip(axes, selected_cases, case_evidence)
    ):
        index = int(case["official_test_index"])
        image = X_test[index].reshape(28, 28)
        clean_mask, skeleton = _clean_mask_and_skeleton(image)
        titles = (
            f"Test index {index}\nTrue {case['true_label']} → BN {case['predicted_label']}\n"
            f"P-B predicts {evidence['all_model_predictions']['P-B']}",
            "Clean foreground mask\n(pixel > 64; remove components < 3)",
            "Skeleton\n(Zhang method)",
            "Discrete features",
        )
        images = (image, clean_mask, skeleton)
        for col, axis in enumerate(axis_row):
            axis.set_title(titles[col], fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
            if col < 3:
                axis.imshow(
                    images[col],
                    cmap="gray",
                    vmin=0 if col == 0 else 0,
                    vmax=255 if col == 0 else 1,
                    interpolation="nearest",
                )
            else:
                vector = evidence["feature_vector"]
                lines = [
                    f"{name:>2} = {vector[name]}"
                    for name in FEATURE_NAMES
                ]
                axis.axis("off")
                axis.text(
                    0.08,
                    0.98,
                    "\n".join(lines),
                    transform=axis.transAxes,
                    va="top",
                    ha="left",
                    family="monospace",
                    fontsize=10,
                )
    figure.suptitle(
        "Deterministically selected BN final-test errors (one per true digit)",
        fontsize=14,
    )
    _save_figure(figure, output_path)


def _save_figure(figure: plt.Figure, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def generate_figures(
    *,
    project_root: str | Path = _PROJECT_ROOT,
    runs_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify T5 artifacts, compute train-only statistics, and write five figures."""
    root = Path(project_root).resolve()
    runs_path = _resolve_path(runs_dir, root / "assignment2" / "runs", root)
    output_path = _resolve_path(
        output_dir, root / "assignment2" / "figures", root
    )
    config_path = runs_path / "configs.json"
    config = _load_json(config_path)
    source_hashes = verify_source_hashes(root, config)
    dag_record = validate_frozen_dag()

    # The training statistics receive only the 60,000 official training rows.
    X_train, y_train, train_metadata = _load_and_verify_train(
        runs_path, config, data_dir
    )
    train_features = extract_features(X_train)
    if train_features.shape != (60000, 10) or train_features.dtype != np.uint8:
        raise VisualizationInputError("fixed extractor returned unexpected train features")
    feature_stats = feature_distribution_statistics(train_features, y_train)
    bernoulli = compute_bernoulli_likelihood(
        X_train, y_train, threshold=PIXEL_THRESHOLD, alpha=BERNOULLI_ALPHA
    )

    result_rows = _load_csv(runs_path / "results.csv")
    predictions, saved_truth, final_results = _load_and_verify_final_artifacts(
        runs_path, config, result_rows
    )
    test_data = data_pipeline.load_official_test(data_dir)
    if test_data.metadata.get("verified_file_sha256") != config.get("stages", {}).get(
        "final-test", {}
    ).get("verified_test_file_sha256"):
        raise VisualizationInputError("current official test files differ from T5 run")
    if not np.array_equal(test_data.y_test, saved_truth):
        raise VisualizationInputError(
            "saved final-test labels do not match the official test loader"
        )
    if test_data.X_test.shape != (10000, 784) or test_data.X_test.dtype != np.uint8:
        raise VisualizationInputError("official test images have an unexpected shape/dtype")
    bn_truth = np.asarray(test_data.y_test, dtype=np.int64)
    candidates, selected_cases = select_error_cases(
        bn_truth, predictions["BN-STSk"], n_cases=ERROR_CASE_COUNT
    )
    error_evidence = _error_case_visual_data(
        test_data.X_test, bn_truth, predictions, selected_cases
    )

    output_path.mkdir(parents=True, exist_ok=True)
    cm_by_id: dict[str, np.ndarray] = {}
    metric_by_id: dict[str, dict[str, float]] = {}
    for experiment_id in EXPERIMENT_IDS:
        metrics = compute_classification_metrics(
            saved_truth, predictions[experiment_id]
        )
        cm_by_id[experiment_id] = metrics["confusion_matrix"]
        metric_by_id[experiment_id] = {
            key: float(metrics[key])
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
        }

    plot_final_confusion_matrices(
        cm_by_id, metric_by_id, output_path / FIGURE_FILENAMES["confusion_matrices"]
    )
    plot_frozen_dag(output_path / FIGURE_FILENAMES["dag"])
    plot_training_feature_distributions(
        feature_stats, output_path / FIGURE_FILENAMES["feature_distribution"]
    )
    plot_bernoulli_likelihood(
        bernoulli, output_path / FIGURE_FILENAMES["bernoulli_likelihood"]
    )
    plot_error_cases(
        test_data.X_test,
        selected_cases,
        error_evidence,
        output_path / FIGURE_FILENAMES["errors"],
    )

    figure_records = {
        name: {
            "file": filename,
            "sha256": sha256_file(output_path / filename),
            "bytes": int((output_path / filename).stat().st_size),
        }
        for name, filename in FIGURE_FILENAMES.items()
    }
    foreground_hash = hashlib.sha256(
        np.asarray(bernoulli["foreground_counts"], dtype="<i8").tobytes(order="C")
    ).hexdigest()
    evidence = {
        "schema_version": 1,
        "run_identity_sha256": _canonical_json_sha256(config["run_identity"]),
        "visualizations_source_sha256": sha256_file(Path(__file__).resolve()),
        "source_sha256_verified_against_configs": source_hashes,
        "data_provenance": {
            "dataset": "MNIST",
            "training_split": "official_train",
            "training_samples": int(X_train.shape[0]),
            "training_labels_used": True,
            "training_manifest_sha256": train_metadata["manifest_sha256"],
            "training_file_sha256": train_metadata["verified_file_sha256"],
            "feature_statistics_source": "all 60,000 official training images and labels only",
            "official_test_split": "official_test",
            "test_samples": int(test_data.X_test.shape[0]),
            "test_file_sha256": test_data.metadata["verified_file_sha256"],
            "test_usage": (
                "align saved final predictions, validate labels, and display deterministic "
                "error examples only; never used for feature statistics or fitting"
            ),
        },
        "figures": figure_records,
        "confusion_matrices": {
            "source": "T5 final-test predictions_final-test.npz, verified against T5 CSVs",
            "labels": list(range(10)),
            "rows": "true labels",
            "columns": "predicted labels",
            "metrics": [
                {"experiment": experiment_id, **metric_by_id[experiment_id]}
                for experiment_id in EXPERIMENT_IDS
            ],
        },
        "dag": dag_record,
        "training_feature_distributions": {
            "source_split": "official_train",
            "sample_count": int(X_train.shape[0]),
            "feature_names": list(FEATURE_NAMES),
            "cardinalities": [int(value) for value in FEATURE_CARDINALITIES],
            "class_counts": feature_stats["class_counts"],
            "state_counts_by_feature_class_state": feature_stats["state_counts"],
            "conditional_probabilities_by_feature_class_state": feature_stats[
                "conditional_probabilities"
            ],
        },
        "bernoulli_likelihood": {
            "source_split": "official_train",
            "sample_count": int(X_train.shape[0]),
            "threshold": PIXEL_THRESHOLD,
            "foreground_rule": f"pixel > {PIXEL_THRESHOLD}",
            "alpha": BERNOULLI_ALPHA,
            "formula": "(foreground_count + alpha) / (class_count + 2 * alpha)",
            "class_counts": [int(value) for value in bernoulli["class_counts"]],
            "foreground_counts_sha256_little_endian_int64": foreground_hash,
        },
        "error_cases": {
            "source_split": "official_test",
            "prediction_source": "saved predictions_final-test.npz; no models refit",
            "selection_rule": (
                "count BN-STSk error pairs; order by descending pair count, then true label "
                "ascending, then predicted label ascending; choose at most one pair per true "
                "label; use the smallest official test index within each selected pair"
            ),
            "bn_error_pair_counts_ranked": candidates,
            "selected_cases": error_evidence,
            "mask_definition": (
                "pixel > 64, 8-connected foreground, remove components with area below 3"
            ),
            "skeleton_definition": (
                "scikit-image skeletonize(method='zhang') on the clean foreground bbox crop, "
                "embedded back into the 28x28 canvas for display"
            ),
            "feature_names": list(FEATURE_NAMES),
        },
    }
    evidence_path = output_path / "evidence.json"
    _write_json(evidence_path, evidence)
    return {
        "figures_dir": str(output_path),
        "evidence_path": str(evidence_path),
        "figures": figure_records,
        "selected_error_cases": error_evidence,
        "training_feature_extraction_samples": int(train_features.shape[0]),
        "official_test_loaded_for_error_analysis": int(test_data.X_test.shape[0]),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create T6 figures from frozen Assignment 2 results. Training-statistic "
            "figures use the official training split only."
        )
    )
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    result = generate_figures(
        runs_dir=arguments.runs_dir,
        data_dir=arguments.data_dir,
        output_dir=arguments.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
