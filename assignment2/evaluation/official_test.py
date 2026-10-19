"""Explicit final evaluation on full-training-fit BN and official MNIST test.

Nothing reads the official test split at import time. Call
``run_final_evaluation`` or use ``python -m assignment2.main --stage final-test``
to execute this path deliberately.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

from assignment2.data import mnist as data_pipeline
from assignment2.bayes_net import BayesNetClassifier
from assignment2.evaluation.metrics import compute_classification_metrics
from assignment2.models.fixed12_bn import (
    ALPHA, FEATURE_CARDINALITIES, FEATURE_EDGES, FEATURE_NAMES,
)
from assignment2.naive_bayes import NaiveBayesClassifier


SOURCE_FILES = (
    "assignment2/main.py",
    "assignment2/evaluation/official_test.py",
    "assignment2/bayes_net.py",
    "assignment2/models/fixed12_bn.py",
    "assignment2/naive_bayes.py",
    "assignment2/evaluation/metrics.py",
    "assignment2/data/mnist.py",
    "assignment2/research_v3/model.py",
    "assignment2/research_v3/explore.py",
    "assignment2/research_v2/features.py",
    "assignment2/research_v2/preprocessing.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _load_full_training_data(data_dir: str | Path | None):
    resolved = data_pipeline.resolve_data_dir(data_dir)
    images, labels, verified = data_pipeline._load_arrays(resolved, "train")
    X, y, pixel_range = data_pipeline._prepare_model_arrays(images, labels, "train")
    metadata = {
        "dataset": "MNIST",
        "split": "official_train_full",
        "data_dir": str(resolved),
        "samples": int(len(y)),
        "manifest_sha256": data_pipeline.sha256_file(resolved / "manifest.json"),
        "verified_file_sha256": verified,
        "pixel_min": int(pixel_range["pixel_min"]),
        "pixel_max": int(pixel_range["pixel_max"]),
    }
    return X, y, metadata, resolved


def _serialized_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    measured = compute_classification_metrics(y_true, y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(measured["accuracy"]),
        "macro_precision": float(measured["macro_precision"]),
        "macro_recall": float(measured["macro_recall"]),
        "macro_f1": float(measured["macro_f1"]),
        "confusion_matrix": measured["confusion_matrix"].astype(int).tolist(),
        "per_class": [
            {
                "class": int(class_id),
                "precision": float(measured["per_class"]["precision"][class_id]),
                "recall": float(measured["per_class"]["recall"][class_id]),
                "f1": float(measured["per_class"]["f1"][class_id]),
                "support": int(measured["per_class"]["support"][class_id]),
                "predicted_support": int(measured["per_class"]["predicted_support"][class_id]),
            }
            for class_id in range(10)
        ],
    }


def _save_prediction(path: Path, truth: np.ndarray, pred: np.ndarray) -> str:
    np.savez_compressed(
        path,
        indices=np.arange(len(truth), dtype=np.int64),
        y_true=np.asarray(truth, dtype=np.int64),
        y_pred=np.asarray(pred, dtype=np.int64),
    )
    return _sha256(path)


def _source_hashes(project_root: Path) -> dict[str, str]:
    hashes = {}
    for name in SOURCE_FILES:
        source = (project_root / name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(source).hexdigest()
    return hashes


def run_final_evaluation(
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit on all 60,000 training rows and evaluate the official 10,000 test rows."""
    project_root = Path(__file__).resolve().parents[2]
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = project_root / "assignment2" / "runs" / f"final-test-{stamp}"
    else:
        destination = Path(output_dir).expanduser()
        if not destination.is_absolute():
            destination = project_root / destination
    destination = destination.resolve()
    runs_root = (project_root / "assignment2" / "runs").resolve()
    destination.relative_to(runs_root)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing evaluation output: {destination}")

    train_X, train_y, train_metadata, resolved_data_dir = _load_full_training_data(data_dir)
    if len(train_y) != 60_000:
        raise ValueError(f"final evaluation requires 60,000 training rows, got {len(train_y)}")
    source_hash_snapshot = _source_hashes(project_root)

    sys.stderr.write("[final-test] fitting pixel Bernoulli NB on 60,000 training rows\n")
    nb = NaiveBayesClassifier(alpha=1.0)
    start = perf_counter()
    nb.fit(train_X, train_y)
    nb_fit_seconds = perf_counter() - start

    sys.stderr.write("[final-test] extracting fixed 12 states and fitting BN\n")
    bn = BayesNetClassifier(alpha=1.0)
    start = perf_counter()
    bn.fit(train_X, train_y)
    bn_fit_seconds = perf_counter() - start
    if _source_hashes(project_root) != source_hash_snapshot:
        raise RuntimeError("a source file changed during model fitting")

    destination.mkdir(parents=True, exist_ok=False)
    train_features_path = destination / "BN_train_features.npz"
    np.savez_compressed(train_features_path, features=bn.training_features_)
    train_features_sha = _sha256(train_features_path)

    loader_path = resolved_data_dir / "mnist_loader.py"
    if not loader_path.is_file():
        loader_path = data_pipeline.DEFAULT_DATA_DIR / "mnist_loader.py"
    teacher_hashes = {
        "manifest.json": train_metadata["manifest_sha256"],
        **train_metadata["verified_file_sha256"],
        "mnist_loader.py": _sha256(loader_path),
    }
    configuration = {
        "schema_version": 1,
        "stage": "final-test",
        "dataset": "MNIST",
        "training_split": "official_train_full",
        "training_samples": 60_000,
        "official_test_split": "official_test",
        "features": list(FEATURE_NAMES),
        "feature_cardinalities": list(FEATURE_CARDINALITIES),
        "feature_edges": [list(edge) for edge in FEATURE_EDGES],
        "gates": [],
        "alpha": ALPHA,
        "models": {"NB": "NaiveBayesClassifier(alpha=1.0, pixel threshold >128)",
                   "BN": "BayesNetClassifier(fixed 12-feature CPT model)"},
        "source_sha256": source_hash_snapshot,
        "teacher_source_sha256": teacher_hashes,
        "train_feature_matrix_sha256": bn.training_feature_sha256_,
        "training_feature_archive_sha256": train_features_sha,
        "training_data": train_metadata,
    }
    config_path = destination / "configuration.json"
    config_path.write_text(json.dumps(configuration, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    configuration_sha = _sha256(config_path)

    # The configuration is persisted before this explicit official-test read.
    sys.stderr.write("[final-test] loading official 10,000-row test split\n")
    test_data = data_pipeline.load_official_test(resolved_data_dir)
    y_true = np.asarray(test_data.y_test, dtype=np.int64)
    if len(y_true) != 10_000:
        raise ValueError(f"final evaluation requires 10,000 test rows, got {len(y_true)}")

    results: dict[str, Any] = {}
    for name, fitted_model in (("NB", nb), ("BN", bn)):
        sys.stderr.write(f"[final-test] predicting {name}\n")
        start = perf_counter()
        y_pred = np.asarray(fitted_model.predict(test_data.X_test), dtype=np.int64)
        elapsed = perf_counter() - start
        archive_name = f"{name}.npz"
        archive_hash = _save_prediction(destination / archive_name, y_true, y_pred)
        results[name] = {
            "metrics": _serialized_metrics(y_true, y_pred),
            "predictions": archive_name,
            "predictions_sha256": archive_hash,
            "fit_seconds": float(nb_fit_seconds if name == "NB" else bn_fit_seconds),
            "predict_seconds": float(elapsed),
        }

    if _source_hashes(project_root) != source_hash_snapshot:
        raise RuntimeError("a source file changed during official-test evaluation; summary not written")

    summary = {
        "schema_version": 1,
        "stage": "final-test",
        "official_test_opened": True,
        "n": 10_000,
        "train_samples": 60_000,
        "features": list(FEATURE_NAMES),
        "feature_cardinalities": list(FEATURE_CARDINALITIES),
        "feature_edges": [list(edge) for edge in FEATURE_EDGES],
        "gates": [],
        "alpha": ALPHA,
        "train_feature_matrix_sha256": bn.training_feature_sha256_,
        "training_feature_archive": train_features_path.name,
        "training_feature_archive_sha256": train_features_sha,
        "configuration": config_path.name,
        "configuration_sha256": configuration_sha,
        "training_data": train_metadata,
        "official_test_data": test_data.metadata,
        "results": results,
    }
    summary_path = destination / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if _source_hashes(project_root) != source_hash_snapshot:
        summary_path.unlink(missing_ok=True)
        raise RuntimeError("a source file changed before final summary completion")
    sys.stderr.write(f"[final-test] wrote {destination}\n")
    return summary


__all__ = ("run_final_evaluation",)
