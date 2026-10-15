"""Frozen six-configuration MNIST experiments for Assignment 2.

Importing this module does not load data, train models, or write files. The
default stage is validation; the official test set is loaded only when the
explicit final-test stage is requested.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy
import skimage

if __package__:
    from . import data_pipeline
    from .bayes_net import (
        BN_DAG_EDGES,
        BN_NODE_NAMES,
        FEATURE_CARDINALITIES,
        FEATURE_NAMES,
        FEATURE_PARENT_MAP,
        LegacyBayesNetClassifier,
        _DiscreteCPTModel,
        extract_legacy_features as extract_features,
    )
    from .evaluation import compute_classification_metrics
    from .naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier
else:
    import data_pipeline
    from bayes_net import (
        BN_DAG_EDGES,
        BN_NODE_NAMES,
        FEATURE_CARDINALITIES,
        FEATURE_NAMES,
        FEATURE_PARENT_MAP,
        LegacyBayesNetClassifier,
        _DiscreteCPTModel,
        extract_legacy_features as extract_features,
    )
    from evaluation import compute_classification_metrics
    from naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier


SEED = 2026
ALPHA = 1.0
EXPERIMENT_IDS = ("P-B", "P-C", "F-S", "F-ST", "F-STSk", "BN-STSk")
CSV_RESULT_FIELDS = (
    "stage",
    "experiment",
    "n_train",
    "n_eval",
    "alpha",
    "seed",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "train_seconds",
    "inference_seconds",
    "feature_extraction_train_seconds",
    "feature_extraction_eval_seconds",
    "feature_extraction_seconds",
    "train_includes_feature_extraction",
    "inference_includes_feature_extraction",
    "feature_timing_scope",
    "end_to_end_seconds",
    "replay_seconds",
    "exact_prediction_match",
    "stage_wall_clock_seconds",
    "manifest_sha256",
    "train_data_sha256",
    "fit_indices_sha256",
    "validation_indices_sha256",
    "feature_source_sha256",
    "confusion_matrix_path",
    "predictions_path",
)
PER_CLASS_FIELDS = (
    "stage",
    "experiment",
    "label",
    "precision",
    "recall",
    "f1",
    "support",
    "predicted_support",
)
_SCHEMA_VERSION = 1
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ASSIGNMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = _ASSIGNMENT_DIR / "runs"
_SOURCE_PATHS = {
    "data_pipeline.py": _ASSIGNMENT_DIR / "data_pipeline.py",
    "naive_bayes.py": _ASSIGNMENT_DIR / "naive_bayes.py",
    "bayes_net.py": _ASSIGNMENT_DIR / "bayes_net.py",
    "evaluation.py": _ASSIGNMENT_DIR / "evaluation.py",
    "experiments.py": _ASSIGNMENT_DIR / "experiments.py",
    "main.py": _ASSIGNMENT_DIR / "main.py",
    "assignment2_plan.md": _PROJECT_ROOT / "assignment2_plan.md",
    "assignment_2.md": _PROJECT_ROOT / "assignment_2.md",
}


class RunArtifactCompatibilityError(ValueError):
    """Raised when existing run files belong to another frozen run identity."""


def _feature_config(feature_count: int) -> dict[str, Any]:
    names = list(FEATURE_NAMES[:feature_count])
    cards = [int(value) for value in FEATURE_CARDINALITIES[:feature_count]]
    return {
        "feature_count": feature_count,
        "feature_names": names,
        "feature_cardinalities": cards,
        "feature_parent_map": [None] * feature_count,
    }


def frozen_experiment_configurations() -> list[dict[str, Any]]:
    """Return the immutable six-model configuration as JSON-ready records."""
    configs: list[dict[str, Any]] = [
        {
            "id": "P-B",
            "model_class": "NaiveBayesClassifier",
            "model_kind": "bernoulli_pixel_nb",
            "input": "raw uint8 pixels (n, 784)",
            "pixel_encoding": "binary, foreground iff pixel > 128",
            "alpha": ALPHA,
        },
        {
            "id": "P-C",
            "model_class": "CategoricalNaiveBayesClassifier",
            "model_kind": "categorical_pixel_nb",
            "input": "raw uint8 pixels (n, 784)",
            "pixel_encoding": "4 states: 0, 1..63, 64..159, 160..255",
            "pixel_bin_boundaries": [0, 64, 160],
            "alpha": ALPHA,
        },
    ]
    for experiment_id, feature_count, purpose in (
        ("F-S", 6, "space-layout summary NB"),
        ("F-ST", 8, "space-layout plus topology summary NB"),
        ("F-STSk", 10, "all ten feature summary NB"),
    ):
        config = {
            "id": experiment_id,
            "model_class": "_DiscreteCPTModel",
            "model_kind": "summary_naive_bayes",
            "input": "fixed extract_features(X) columns, then log joint score",
            "purpose": purpose,
            "alpha": ALPHA,
        }
        config.update(_feature_config(feature_count))
        configs.append(config)
    bn_config = {
        "id": "BN-STSk",
        "model_class": "LegacyBayesNetClassifier",
        "model_kind": "public_bayesian_network",
        "input": "raw uint8 pixels (n, 784), public fit/predict API",
        "purpose": "same ten features with the frozen two feature-to-feature edges",
        "alpha": ALPHA,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "feature_cardinalities": [int(value) for value in FEATURE_CARDINALITIES],
        "feature_parent_map": [
            None if parent is None else int(parent) for parent in FEATURE_PARENT_MAP
        ],
    }
    configs.append(bn_config)
    return configs


def _canonical_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name, path in _SOURCE_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required source for run identity is missing: {path}")
        hashes[name] = data_pipeline.sha256_file(path)
    return hashes


def _train_data_digest(metadata: dict[str, Any]) -> str:
    values = {
        "manifest_sha256": str(metadata["manifest_sha256"]),
        "verified_train_file_sha256": dict(metadata["verified_file_sha256"]),
    }
    return _canonical_json_hash(values)


def _run_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    configs = frozen_experiment_configurations()
    sources = _source_hashes()
    return {
        "schema_version": _SCHEMA_VERSION,
        "seed": SEED,
        "alpha": ALPHA,
        "experiment_configurations_sha256": _canonical_json_hash(configs),
        "source_sha256": sources,
        "manifest_sha256": str(metadata["manifest_sha256"]),
        "verified_train_file_sha256": dict(metadata["verified_file_sha256"]),
        "train_data_sha256": _train_data_digest(metadata),
        "fit_indices_sha256": str(metadata["fit_indices_sha256"]),
        "validation_indices_sha256": str(metadata["validation_indices_sha256"]),
        "train_samples": int(metadata["train_samples"]),
        "feature_source_sha256": sources["bayes_net.py"],
    }


def _runtime_record() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_image": skimage.__version__,
    }


def _new_config_document(
    identity: dict[str, Any], validation_metadata: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "seed": SEED,
        "alpha": ALPHA,
        "experiment_configurations": frozen_experiment_configurations(),
        "feature_specification": {
            "feature_names": list(FEATURE_NAMES),
            "feature_cardinalities": [
                int(value) for value in FEATURE_CARDINALITIES
            ],
            "feature_threshold": "pixel > 64 for structural mask; separate from P-B > 128",
        },
        "bayesian_network": {
            "node_names": list(BN_NODE_NAMES),
            "dag_edges": [list(edge) for edge in BN_DAG_EDGES],
            "feature_parent_map": [
                None if parent is None else int(parent)
                for parent in FEATURE_PARENT_MAP
            ],
        },
        "selection_policy": {
            "configuration_count": 6,
            "alpha_search": False,
            "feature_search": False,
            "threshold_search": False,
            "structure_search": False,
            "test_set_used_for_selection": False,
            "workflow": (
                "validation uses only the seeded 50,000/10,000 stratified "
                "training split; final-test refits all six fixed configurations "
                "on all 60,000 official training examples"
            ),
        },
        "cache_policy": {
            "feature_cache_enabled": False,
            "feature_cache_read": False,
            "feature_cache_write": False,
            "reason": "the fixed extractor is computed in memory for each stage; no stale feature cache can be reused",
            "split_indices_artifact": (
                "mnist_split_seed-2026.npz stores only the deterministic fit/validation indices"
            ),
        },
        "timing_definitions": {
            "clock": "time.perf_counter",
            "train_seconds": (
                "duration of model.fit; pixel encoding is inside pixel model fit; "
                "summary CPT fit excludes shared feature extraction; public BN fit "
                "includes its own feature extraction"
            ),
            "inference_seconds": (
                "duration of prediction; pixel predict includes pixel encoding; "
                "summary score plus argmax excludes shared feature extraction; "
                "public BN predict includes its own feature extraction"
            ),
            "replay_seconds": (
                "time for a second prediction/score on the same fitted model and "
                "evaluation input; recorded separately and excluded from inference_seconds "
                "and end_to_end_seconds; exact_prediction_match must be true"
            ),
            "feature_extraction_seconds": (
                "standalone fixed extract_features duration, split into train and eval; "
                "shared by summary NB runs. For public BN it is an independent benchmark "
                "and must not be added to train_seconds or inference_seconds. Pixel "
                "encoding is internal to the pixel model and this standalone field is zero."
            ),
            "end_to_end_seconds": (
                "per configuration: train plus inference; adds standalone feature "
                "extraction for summary NB only. Public BN timing already includes "
                "its internal feature extraction."
            ),
            "stage_wall_clock_seconds": (
                "from stage entry through data loading, model work, confusion-matrix and "
                "prediction artifact writing; excludes final results/per-class CSV and "
                "configs.json serialization"
            ),
            "shared_feature_extraction": (
                "the full ten-column fixed extractor runs once on train and once on eval "
                "for the three summary NB configurations; each records the same shared "
                "durations without charging them to model fit or inference"
            ),
        },
        "data_identity": {
            "dataset": "MNIST",
            "data_dir": str(validation_metadata["data_dir"]),
            "manifest_sha256": str(validation_metadata["manifest_sha256"]),
            "verified_train_file_sha256": dict(
                validation_metadata["verified_file_sha256"]
            ),
            "train_data_sha256": identity["train_data_sha256"],
            "split": {
                "rule": validation_metadata["split_rule"],
                "seed": SEED,
                "fit_samples": int(validation_metadata["fit_samples"]),
                "validation_samples": int(validation_metadata["validation_samples"]),
                "fit_class_counts": dict(validation_metadata["fit_class_counts"]),
                "validation_class_counts": dict(
                    validation_metadata["validation_class_counts"]
                ),
                "validation_quotas": dict(validation_metadata["validation_quotas"]),
                "fit_indices_sha256": identity["fit_indices_sha256"],
                "validation_indices_sha256": identity[
                    "validation_indices_sha256"
                ],
            },
        },
        "source_sha256": identity["source_sha256"],
        "run_identity": identity,
        "runtime": _runtime_record(),
        "stages": {},
        "deterministic_checks": {},
    }


def _load_or_create_config(
    output_dir: Path,
    identity: dict[str, Any],
    validation_metadata: dict[str, Any],
) -> dict[str, Any]:
    config_path = output_dir / "configs.json"
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as stream:
                document = json.load(stream)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RunArtifactCompatibilityError(
                f"Cannot safely reuse existing configuration file: {config_path}"
            ) from exc
        if document.get("run_identity") != identity:
            raise RunArtifactCompatibilityError(
                "Existing configs.json belongs to a different data, split, "
                "feature, model, or source-code version; choose a clean output_dir."
            )
        return document

    for name in ("results.csv", "per_class_metrics.csv"):
        if (output_dir / name).exists():
            raise RunArtifactCompatibilityError(
                f"{name} exists without configs.json; refusing to mix run artifacts."
            )
    return _new_config_document(identity, validation_metadata)


def _resolve_output_dir(output_dir: str | Path | None) -> Path:
    if output_dir is None:
        return DEFAULT_RUNS_DIR.resolve()
    path = Path(output_dir).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path.resolve()


def _validate_labels(y: object, name: str, n_samples: int) -> np.ndarray:
    values = np.asarray(y)
    if values.ndim != 1 or values.shape[0] != n_samples:
        raise ValueError(f"{name} must have shape ({n_samples},)")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise ValueError(f"{name} must have an integer dtype")
    if values.size and (int(values.min()) < 0 or int(values.max()) > 9):
        raise ValueError(f"{name} labels must be in the range 0..9")
    return values.astype(np.int64, copy=False)


def _validate_raw_matrix(X: object, name: str) -> np.ndarray:
    values = np.asarray(X)
    if values.ndim != 2 or values.shape[1] != 784:
        raise ValueError(f"{name} must have shape (n_samples, 784)")
    if values.dtype != np.uint8:
        raise ValueError(f"{name} must preserve raw uint8 pixel values")
    if values.size and (int(values.min()) < 0 or int(values.max()) > 255):
        raise ValueError(f"{name} pixels must be in the range 0..255")
    return values


def reconstruct_full_training_arrays(
    validation_data: data_pipeline.ValidationData,
) -> tuple[np.ndarray, np.ndarray]:
    """Restore canonical 60,000-row training order from the two split arrays."""
    metadata = validation_data.metadata
    n_samples = int(metadata["train_samples"])
    fit_indices = np.asarray(validation_data.fit_indices)
    validation_indices = np.asarray(validation_data.validation_indices)
    if fit_indices.ndim != 1 or validation_indices.ndim != 1:
        raise ValueError("fit and validation indices must be one-dimensional")
    if fit_indices.dtype.kind not in "iu" or validation_indices.dtype.kind not in "iu":
        raise ValueError("split indices must have integer dtype")
    if fit_indices.size != validation_data.X_fit.shape[0]:
        raise ValueError("fit indices do not match the fit array")
    if validation_indices.size != validation_data.X_validation.shape[0]:
        raise ValueError("validation indices do not match the validation array")
    combined = np.concatenate(
        (fit_indices.astype(np.int64, copy=False), validation_indices.astype(np.int64, copy=False))
    )
    if combined.size != n_samples or np.any(combined < 0) or np.any(combined >= n_samples):
        raise ValueError("fit/validation indices do not cover the training index range")
    if np.unique(combined).size != n_samples:
        raise ValueError("fit/validation indices overlap or omit training examples")

    X_fit = _validate_raw_matrix(validation_data.X_fit, "X_fit")
    X_validation = _validate_raw_matrix(
        validation_data.X_validation, "X_validation"
    )
    y_fit = _validate_labels(validation_data.y_fit, "y_fit", X_fit.shape[0])
    y_validation = _validate_labels(
        validation_data.y_validation, "y_validation", X_validation.shape[0]
    )
    if X_fit.shape[0] + X_validation.shape[0] != n_samples:
        raise ValueError("split arrays do not cover the declared training count")

    X_train = np.empty((n_samples, 784), dtype=np.uint8)
    y_train = np.empty((n_samples,), dtype=np.int64)
    X_train[fit_indices] = X_fit
    X_train[validation_indices] = X_validation
    y_train[fit_indices] = y_fit
    y_train[validation_indices] = y_validation
    return X_train, y_train


def _load_stage_inputs(
    stage: str, data_dir: str | Path | None = None
) -> dict[str, Any]:
    """Load only the arrays required for a stage; validation never loads test."""
    if stage == "validation":
        return {"validation_data": data_pipeline.load_validation_data(data_dir)}
    if stage == "final-test":
        validation_data = data_pipeline.load_validation_data(data_dir)
        X_train, y_train = reconstruct_full_training_arrays(validation_data)
        official_test = data_pipeline.load_official_test(data_dir)
        return {
            "validation_data": validation_data,
            "X_train": X_train,
            "y_train": y_train,
            "official_test": official_test,
        }
    raise ValueError("stage must be 'validation' or 'final-test'")


def _validate_production_stage_data(
    stage: str, inputs: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    validation_data = inputs["validation_data"]
    if stage == "validation":
        if validation_data.X_fit.shape != (data_pipeline.FIT_SAMPLES, 784):
            raise ValueError("validation stage must fit exactly 50,000 examples")
        if validation_data.X_validation.shape != (
            data_pipeline.VALIDATION_SAMPLES,
            784,
        ):
            raise ValueError("validation stage must evaluate exactly 10,000 examples")
        if validation_data.metadata.get("seed") != SEED:
            raise ValueError("validation split must use frozen seed 2026")
        X_train = _validate_raw_matrix(validation_data.X_fit, "X_fit")
        y_train = _validate_labels(
            validation_data.y_fit, "y_fit", data_pipeline.FIT_SAMPLES
        )
        X_eval = _validate_raw_matrix(
            validation_data.X_validation, "X_validation"
        )
        y_eval = _validate_labels(
            validation_data.y_validation,
            "y_validation",
            data_pipeline.VALIDATION_SAMPLES,
        )
        return X_train, y_train, X_eval, y_eval

    if (
        validation_data.X_fit.shape != (data_pipeline.FIT_SAMPLES, 784)
        or validation_data.X_validation.shape
        != (data_pipeline.VALIDATION_SAMPLES, 784)
        or validation_data.metadata.get("seed") != SEED
    ):
        raise ValueError(
            "final-test stage must use the frozen 50,000/10,000 split with seed 2026"
        )
    X_train = _validate_raw_matrix(inputs["X_train"], "X_train")
    y_train = _validate_labels(inputs["y_train"], "y_train", X_train.shape[0])
    official_test = inputs["official_test"]
    X_eval = _validate_raw_matrix(official_test.X_test, "X_test")
    y_eval = _validate_labels(official_test.y_test, "y_test", X_eval.shape[0])
    if X_train.shape != (data_pipeline.FIT_SAMPLES + data_pipeline.VALIDATION_SAMPLES, 784):
        raise ValueError("final-test stage must fit all 60,000 training examples")
    if X_eval.shape != (data_pipeline.OFFICIAL_TEST_SAMPLES, 784):
        raise ValueError("final-test stage must evaluate all 10,000 official test examples")
    return X_train, y_train, X_eval, y_eval


def _save_confusion_matrix(
    output_dir: Path, stage: str, experiment_id: str, matrix: np.ndarray
) -> str:
    filename = f"confusion_matrix_{stage}_{experiment_id}.csv"
    matrix_dir = output_dir / "confusion_matrix"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    path = matrix_dir / filename
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["true_label"] + [f"predicted_{label}" for label in range(10)])
        for label in range(10):
            writer.writerow([label] + [int(value) for value in matrix[label]])
    return f"confusion_matrix/{filename}"


def _metric_signature(metrics: dict[str, Any]) -> dict[str, Any]:
    matrix = np.asarray(metrics["confusion_matrix"])
    if matrix.shape != (10, 10) or matrix.dtype != np.int64:
        raise ValueError("evaluation API must return an int64 confusion matrix of shape (10, 10)")
    per_class = metrics["per_class"]
    expected_shapes = {
        "precision": np.float64,
        "recall": np.float64,
        "f1": np.float64,
        "support": np.int64,
        "predicted_support": np.int64,
    }
    for key, dtype in expected_shapes.items():
        values = np.asarray(per_class[key])
        if values.shape != (10,) or values.dtype != dtype:
            raise ValueError(
                f"evaluation API per_class[{key!r}] must have shape (10,) and dtype {dtype}"
            )
    cm_hash = _sha256_bytes(np.asarray(matrix, dtype="<i8").tobytes(order="C"))
    return {
        "confusion_matrix_sha256": cm_hash,
        "confusion_matrix_count": int(matrix.sum()),
        "correct_count": int(np.trace(matrix)),
        "metrics": {
            key: float(metrics[key])
            for key in (
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            )
        },
    }


def _run_six_models(
    stage: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    output_dir: Path,
    *,
    manifest_sha256: str,
    train_data_sha256: str,
    fit_indices_sha256: str,
    validation_indices_sha256: str,
    feature_source_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fit/evaluate all six frozen configurations and save their matrices."""
    X_train = _validate_raw_matrix(X_train, "X_train")
    X_eval = _validate_raw_matrix(X_eval, "X_eval")
    y_train = _validate_labels(y_train, "y_train", X_train.shape[0])
    y_eval = _validate_labels(y_eval, "y_eval", X_eval.shape[0])
    if not X_train.shape[0] or not X_eval.shape[0]:
        raise ValueError("training and evaluation arrays must be non-empty")

    feature_train_seconds = 0.0
    feature_eval_seconds = 0.0
    feature_train: np.ndarray | None = None
    feature_eval: np.ndarray | None = None
    feature_start = perf_counter()
    feature_train = extract_features(X_train)
    feature_train_seconds = perf_counter() - feature_start
    feature_start = perf_counter()
    feature_eval = extract_features(X_eval)
    feature_eval_seconds = perf_counter() - feature_start
    if feature_train.shape != (X_train.shape[0], len(FEATURE_NAMES)):
        raise ValueError("extract_features returned an unexpected training shape")
    if feature_eval.shape != (X_eval.shape[0], len(FEATURE_NAMES)):
        raise ValueError("extract_features returned an unexpected evaluation shape")
    if feature_train.dtype != np.uint8 or feature_eval.dtype != np.uint8:
        raise ValueError("extract_features must return uint8 states")

    result_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    signatures: dict[str, Any] = {}
    predictions_by_id: dict[str, np.ndarray] = {}
    configuration_by_id = {
        item["id"]: item for item in frozen_experiment_configurations()
    }
    for experiment_id in EXPERIMENT_IDS:
        config = configuration_by_id[experiment_id]
        kind = config["model_kind"]
        train_start = perf_counter()
        model: Any
        if kind == "bernoulli_pixel_nb":
            model = NaiveBayesClassifier(alpha=ALPHA).fit(X_train, y_train)
        elif kind == "categorical_pixel_nb":
            model = CategoricalNaiveBayesClassifier(alpha=ALPHA).fit(
                X_train, y_train
            )
        elif kind == "summary_naive_bayes":
            feature_count = int(config["feature_count"])
            cardinalities = tuple(
                int(value) for value in FEATURE_CARDINALITIES[:feature_count]
            )
            parents = (None,) * feature_count
            model = _DiscreteCPTModel(
                cardinalities=cardinalities,
                parent_map=parents,
                alpha=ALPHA,
            ).fit(feature_train[:, :feature_count], y_train)
        elif kind == "public_bayesian_network":
            # Preserve the public protocol: fit on raw pixels and use its own
            # internal fixed feature extraction for both fit and prediction.
            classifier = LegacyBayesNetClassifier(alpha=ALPHA)
            if tuple(classifier.feature_parent_map_) != tuple(FEATURE_PARENT_MAP):
                raise ValueError("LegacyBayesNetClassifier does not expose the frozen parent map")
            model = classifier.fit(X_train, y_train)
        else:
            raise RuntimeError(f"Unrecognized frozen model kind: {kind}")
        train_seconds = perf_counter() - train_start

        inference_start = perf_counter()
        if kind == "summary_naive_bayes":
            feature_count = int(config["feature_count"])
            scores = model.score(feature_eval[:, :feature_count])
            prediction = model.classes_[np.argmax(scores, axis=1)]
        else:
            prediction = model.predict(X_eval)
        inference_seconds = perf_counter() - inference_start
        prediction = np.asarray(prediction, dtype=np.int64)
        if prediction.shape != (X_eval.shape[0],):
            raise ValueError(f"{experiment_id} returned an invalid prediction shape")

        replay_start = perf_counter()
        if kind == "summary_naive_bayes":
            feature_count = int(config["feature_count"])
            replay_scores = model.score(feature_eval[:, :feature_count])
            replay_prediction = model.classes_[np.argmax(replay_scores, axis=1)]
        else:
            replay_prediction = model.predict(X_eval)
        replay_seconds = perf_counter() - replay_start
        replay_prediction = np.asarray(replay_prediction, dtype=np.int64)
        if replay_prediction.shape != prediction.shape:
            raise ValueError(f"{experiment_id} returned an invalid replay prediction shape")
        exact_prediction_match = bool(
            np.array_equal(prediction, replay_prediction)
        )
        if not exact_prediction_match:
            raise RuntimeError(
                f"{experiment_id} predictions changed on an identical replay"
            )
        predictions_by_id[experiment_id] = prediction.copy()
        metrics = compute_classification_metrics(y_eval, prediction)
        matrix = np.asarray(metrics["confusion_matrix"])
        signature = _metric_signature(metrics)
        signature["replay_seconds"] = replay_seconds
        signature["exact_prediction_match"] = exact_prediction_match
        signatures[experiment_id] = signature
        matrix_path = _save_confusion_matrix(
            output_dir, stage, experiment_id, matrix
        )

        is_summary = kind == "summary_naive_bayes"
        is_bn = kind == "public_bayesian_network"
        if is_summary or is_bn:
            feature_train_time = feature_train_seconds
            feature_eval_time = feature_eval_seconds
            feature_scope = (
                "shared standalone extraction; excluded from model fit/score"
                if is_summary
                else "independent standalone benchmark; public BN fit/predict already include internal extraction"
            )
            feature_sum = feature_train_time + feature_eval_time
        else:
            feature_train_time = 0.0
            feature_eval_time = 0.0
            feature_sum = 0.0
            feature_scope = "not applicable; pixel encoding is inside the pixel model"
        train_includes_features = bool(
            is_bn
            or kind in ("bernoulli_pixel_nb", "categorical_pixel_nb")
        )
        inference_includes_features = train_includes_features
        end_to_end = train_seconds + inference_seconds
        if is_summary:
            end_to_end += feature_sum
        result_rows.append(
            {
                "stage": stage,
                "experiment": experiment_id,
                "n_train": int(X_train.shape[0]),
                "n_eval": int(X_eval.shape[0]),
                "alpha": ALPHA,
                "seed": SEED,
                "accuracy": float(metrics["accuracy"]),
                "macro_precision": float(metrics["macro_precision"]),
                "macro_recall": float(metrics["macro_recall"]),
                "macro_f1": float(metrics["macro_f1"]),
                "train_seconds": train_seconds,
                "inference_seconds": inference_seconds,
                "feature_extraction_train_seconds": feature_train_time,
                "feature_extraction_eval_seconds": feature_eval_time,
                "feature_extraction_seconds": feature_sum,
                "train_includes_feature_extraction": train_includes_features,
                "inference_includes_feature_extraction": inference_includes_features,
                "feature_timing_scope": feature_scope,
                "end_to_end_seconds": end_to_end,
                "replay_seconds": replay_seconds,
                "exact_prediction_match": exact_prediction_match,
                "stage_wall_clock_seconds": 0.0,
                "manifest_sha256": manifest_sha256,
                "train_data_sha256": train_data_sha256,
                "fit_indices_sha256": fit_indices_sha256,
                "validation_indices_sha256": validation_indices_sha256,
                "feature_source_sha256": feature_source_sha256,
                "confusion_matrix_path": matrix_path,
                "predictions_path": f"predictions_{stage}.npz",
            }
        )
        per_class = metrics["per_class"]
        for label in range(10):
            per_class_rows.append(
                {
                    "stage": stage,
                    "experiment": experiment_id,
                    "label": label,
                    "precision": float(per_class["precision"][label]),
                    "recall": float(per_class["recall"][label]),
                    "f1": float(per_class["f1"][label]),
                    "support": int(per_class["support"][label]),
                    "predicted_support": int(
                        per_class["predicted_support"][label]
                    ),
                }
            )

    prediction_artifact = f"predictions_{stage}.npz"
    np.savez_compressed(
        output_dir / prediction_artifact,
        experiment_ids=np.asarray(EXPERIMENT_IDS, dtype=np.str_),
        predictions=np.stack(
            [predictions_by_id[experiment_id] for experiment_id in EXPERIMENT_IDS],
            axis=0,
        ),
        y_true=y_eval.astype(np.int64, copy=False),
    )

    timing_summary = {
        "shared_standalone_feature_extraction_train_seconds": feature_train_seconds,
        "shared_standalone_feature_extraction_eval_seconds": feature_eval_seconds,
        "summary_feature_count": len(FEATURE_NAMES),
        "summary_feature_dtype": str(feature_train.dtype),
        "summary_feature_train_shape": list(feature_train.shape),
        "summary_feature_eval_shape": list(feature_eval.shape),
    }
    return result_rows, per_class_rows, {
        "deterministic_checks": signatures,
        "timing": timing_summary,
        "prediction_artifact": prediction_artifact,
        "predictions": predictions_by_id,
    }


def _csv_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".17g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    return str(value)


def _stage_order(stage: str) -> int:
    return {"validation": 0, "final-test": 1}.get(stage, 99)


def _experiment_order(experiment: str) -> int:
    try:
        return EXPERIMENT_IDS.index(experiment)
    except ValueError:
        return len(EXPERIMENT_IDS)


def _upsert_csv(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
) -> None:
    existing_rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != fieldnames:
                raise RunArtifactCompatibilityError(
                    f"Existing CSV has an unexpected schema: {path}"
                )
            existing_rows = list(reader)
    replacement_keys = {
        tuple(str(row[key]) for key in key_fields) for row in rows
    }
    kept_rows = [
        row
        for row in existing_rows
        if tuple(str(row[key]) for key in key_fields) not in replacement_keys
    ]
    combined = kept_rows + [
        {key: _csv_value(value) for key, value in row.items()}
        for row in rows
    ]
    combined.sort(
        key=lambda row: (
            _stage_order(row["stage"]),
            _experiment_order(row["experiment"]),
            int(row.get("label", "0")),
        )
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(combined)


def _ensure_split_artifacts(
    validation_data: data_pipeline.ValidationData, output_dir: Path
) -> tuple[Path, Path]:
    seed = int(validation_data.metadata["seed"])
    stem = f"mnist_split_seed-{seed}"
    indices_path = output_dir / f"{stem}.npz"
    metadata_path = output_dir / f"{stem}.json"
    if indices_path.exists() or metadata_path.exists():
        if not indices_path.is_file() or not metadata_path.is_file():
            raise RunArtifactCompatibilityError(
                "Only one split artifact exists; refusing to replace it."
            )
        with np.load(indices_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["fit_indices"], validation_data.fit_indices):
                raise RunArtifactCompatibilityError("Saved fit indices do not match this run.")
            if not np.array_equal(
                saved["validation_indices"], validation_data.validation_indices
            ):
                raise RunArtifactCompatibilityError(
                    "Saved validation indices do not match this run."
                )
        with metadata_path.open("r", encoding="utf-8") as stream:
            saved_metadata = json.load(stream)
        if saved_metadata != validation_data.metadata:
            raise RunArtifactCompatibilityError(
                "Saved split metadata does not match this run."
            )
        return indices_path, metadata_path
    return data_pipeline.save_split_artifacts(validation_data, output_dir)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def run_stage(
    stage: str = "validation",
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the frozen six configurations for validation or explicit final-test."""
    if stage not in ("validation", "final-test"):
        raise ValueError("stage must be 'validation' or 'final-test'")
    stage_started = perf_counter()
    inputs = _load_stage_inputs(stage, data_dir)
    validation_data = inputs["validation_data"]
    metadata = validation_data.metadata
    identity = _run_identity(metadata)
    destination = _resolve_output_dir(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    document = _load_or_create_config(destination, identity, metadata)
    split_indices_path, split_metadata_path = _ensure_split_artifacts(
        validation_data, destination
    )
    X_train, y_train, X_eval, y_eval = _validate_production_stage_data(
        stage, inputs
    )

    result_rows, per_class_rows, details = _run_six_models(
        stage,
        X_train,
        y_train,
        X_eval,
        y_eval,
        destination,
        manifest_sha256=str(metadata["manifest_sha256"]),
        train_data_sha256=_train_data_digest(metadata),
        fit_indices_sha256=str(metadata["fit_indices_sha256"]),
        validation_indices_sha256=str(metadata["validation_indices_sha256"]),
        feature_source_sha256=identity["feature_source_sha256"],
    )
    stage_wall_seconds = perf_counter() - stage_started
    for row in result_rows:
        row["stage_wall_clock_seconds"] = stage_wall_seconds
    _upsert_csv(
        destination / "results.csv",
        CSV_RESULT_FIELDS,
        result_rows,
        ("stage", "experiment"),
    )
    _upsert_csv(
        destination / "per_class_metrics.csv",
        PER_CLASS_FIELDS,
        per_class_rows,
        ("stage", "experiment", "label"),
    )

    stage_record: dict[str, Any] = {
        "stage": stage,
        "evaluation_split": (
            "stratified_validation" if stage == "validation" else "official_test"
        ),
        "n_train": int(X_train.shape[0]),
        "n_eval": int(X_eval.shape[0]),
        "alpha": ALPHA,
        "seed": SEED,
        "fit_indices_sha256": identity["fit_indices_sha256"],
        "validation_indices_sha256": identity["validation_indices_sha256"],
        "manifest_sha256": identity["manifest_sha256"],
        "train_data_sha256": identity["train_data_sha256"],
        "test_loaded": stage == "final-test",
        "test_labels_used_only_for_metrics": stage == "final-test",
        "wall_clock_seconds": stage_wall_seconds,
        "timing": details["timing"],
        "prediction_artifact": details["prediction_artifact"],
        "split_indices_artifacts": {
            "indices": split_indices_path.name,
            "metadata": split_metadata_path.name,
        },
        "confusion_matrices": {
            row["experiment"]: row["confusion_matrix_path"] for row in result_rows
        },
    }
    if stage == "final-test":
        official_test = inputs["official_test"]
        stage_record["official_test_data"] = official_test.metadata
        stage_record["verified_test_file_sha256"] = dict(
            official_test.metadata["verified_file_sha256"]
        )
    document["stages"][stage] = stage_record
    document["deterministic_checks"][stage] = details["deterministic_checks"]
    _write_json(destination / "configs.json", document)
    return {
        "stage": stage,
        "n_train": int(X_train.shape[0]),
        "n_eval": int(X_eval.shape[0]),
        "wall_clock_seconds": stage_wall_seconds,
        "results": result_rows,
        "per_class_metrics_path": "per_class_metrics.csv",
        "confusion_matrices": stage_record["confusion_matrices"],
        "predictions_path": details["prediction_artifact"],
        "configs_path": "configs.json",
        "results_path": "results.csv",
    }


def run_all_stages(
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Explicitly run validation first, then the frozen final-test stage."""
    return [
        run_stage("validation", data_dir=data_dir, output_dir=output_dir),
        run_stage("final-test", data_dir=data_dir, output_dir=output_dir),
    ]
