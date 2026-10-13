"""Read-only aggregate diagnostics for the frozen V2 and manual UI workflow.

This module never fits the locked model. Its only fits are timed UI training
bundles: teacher-only from official train IDX, and teacher+history through the
existing role-safe B0 loader. Manual labels, image hashes, and row-level
predictions remain in process and are never written to diagnostics artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError

from .. import analysis, dataset_roles, evaluation, experiments, features, preprocessing

ROWS = ("N0", "N1", "N1+G", "N1+Q", "N1+G+Q")
ARCHITECTURES = ("NB", "BN")
FOCUS_LABELS = (0, 1, 3, 5, 7)
DEV_RUN_ID = "teacher-dev-20261012T195738Z-f5e1a41b"
FINAL_RELATIVE = Path("official_test") / "results.json"
_SAMPLE_ID = re.compile(r"^[0-9a-f]{64}$")


class DiagnosticsError(ValueError):
    """Sanitized failure while preparing aggregate diagnostics."""


def metric_summary(y_true: object, y_pred: object) -> dict[str, Any]:
    """Return fixed-label aggregate metrics with no row-level values."""
    result = evaluation.metrics(y_true, y_pred)
    per_class = []
    for row in result["per_class"]:
        per_class.append({
            "label": int(row["label"]),
            "support": int(row["support"]),
            "predicted": int(row["predicted"]),
            "precision": None if row["precision"] is None else float(row["precision"]),
            "recall": None if row["recall"] is None else float(row["recall"]),
            "f1": None if row["f1"] is None else float(row["f1"]),
        })
    return {
        "n": int(result["n"]),
        "accuracy": float(result["accuracy"]),
        "macro_precision": result["macro_precision"],
        "macro_recall": result["macro_recall"],
        "macro_f1": result["macro_f1"],
        "observed_class_macro_precision": float(result["observed_class_macro_precision"]),
        "observed_class_macro_recall": float(result["observed_class_macro_recall"]),
        "observed_class_macro_f1": float(result["observed_class_macro_f1"]),
        "complete_class_support": bool(result["complete_class_support"]),
        "confusion_orientation": "true rows, predicted columns",
        "confusion_matrix": result["confusion_matrix"],
        "per_class": per_class,
        "focused_classes": [
            per_class[label] for label in FOCUS_LABELS
        ],
    }


def paired_correctness_transitions(
    y_true: object, baseline_pred: object, candidate_pred: object,
) -> dict[str, Any]:
    """Count paired error corrections/regressions without retaining cases."""
    y = np.asarray(y_true)
    base = np.asarray(baseline_pred)
    candidate = np.asarray(candidate_pred)
    if y.ndim != 1 or base.shape != y.shape or candidate.shape != y.shape or not len(y):
        raise ValueError("paired labels and predictions must be nonempty matching vectors")
    if any(a.dtype.kind not in "iu" or a.dtype.kind == "b" or np.any(a < 0) or np.any(a > 9)
           for a in (y, base, candidate)):
        raise ValueError("paired diagnostic labels must be integers 0..9")
    was_correct = base == y
    now_correct = candidate == y
    transitions = {
        "correct_to_correct": int(np.count_nonzero(was_correct & now_correct)),
        "error_to_correct": int(np.count_nonzero(~was_correct & now_correct)),
        "correct_to_error": int(np.count_nonzero(was_correct & ~now_correct)),
        "error_to_error": int(np.count_nonzero(~was_correct & ~now_correct)),
    }
    transitions["net_correct_change"] = transitions["error_to_correct"] - transitions["correct_to_error"]
    transitions["accuracy_change"] = float(np.mean(now_correct) - np.mean(was_correct))
    transitions["by_true_class"] = {}
    for label in range(10):
        mask = y == label
        transitions["by_true_class"][str(label)] = {
            "support": int(mask.sum()),
            "error_to_correct": int(np.count_nonzero(mask & ~was_correct & now_correct)),
            "correct_to_error": int(np.count_nonzero(mask & was_correct & ~now_correct)),
        }
    return transitions


def state_distribution(
    y_true: object, states: object, *, valid_states: tuple[int, ...],
    zero_is_unmeasurable: bool = True,
) -> dict[str, Any]:
    """Aggregate categorical-state availability overall and by true class."""
    y = np.asarray(y_true)
    values = np.asarray(states)
    if y.ndim != 1 or values.shape != y.shape or not len(y):
        raise ValueError("state labels and values must be nonempty matching vectors")
    if y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y > 9):
        raise ValueError("state diagnostic labels must be integers 0..9")
    if values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("feature states must be nonnegative integers")
    legal = (0, *valid_states)
    if np.any(~np.isin(values, legal)):
        raise ValueError("feature state is outside the registered card")

    def counts(part: np.ndarray) -> dict[str, Any]:
        bc = np.bincount(part.astype(np.int64), minlength=max(legal) + 1)
        return {str(state): int(bc[state]) for state in legal}

    by_class: dict[str, Any] = {}
    for label in range(10):
        mask = y == label
        by_class[str(label)] = {
            "support": int(mask.sum()),
            "state_counts": counts(values[mask]) if np.any(mask) else {str(s): 0 for s in legal},
        }
    summary = {
        "n": int(len(y)),
        "measurable_nonzero": int(np.count_nonzero(values != 0)),
        "state_counts": counts(values),
        "by_true_class": by_class,
    }
    if zero_is_unmeasurable:
        summary["unmeasurable_state_0"] = int(np.count_nonzero(values == 0))
    else:
        summary["valid_zero_state"] = int(np.count_nonzero(values == 0))
        summary["interpretation"] = "state 0 is a valid feature value, not missingness"
    return summary


def _pool_model(run: Mapping[str, Any], row: str, architecture: str) -> tuple[np.ndarray, np.ndarray]:
    records = [item for item in run["records"]
               if item["entry"]["row"] == row and item["entry"]["architecture"] == architecture]
    records.sort(key=lambda item: -1 if item["entry"].get("fold") is None else int(item["entry"]["fold"]))
    if not records:
        raise DiagnosticsError("saved run is missing a required registered model row")
    truth = np.concatenate([item["y_true"] for item in records]).astype(np.int64, copy=False)
    pred = np.concatenate([item["y_pred"] for item in records]).astype(np.int64, copy=False)
    return truth, pred


def _directional_counts(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    cm = np.asarray(evaluation.metrics(y, pred)["confusion_matrix"], dtype=np.int64)
    return {
        "true_1_pred_7": int(cm[1, 7]),
        "true_7_pred_1": int(cm[7, 1]),
        "true_3_pred_5": int(cm[3, 5]),
        "true_5_pred_3": int(cm[5, 3]),
        "predicted_3_total": int(cm[:, 3].sum()),
        "predicted_3_from_other_classes": int(cm[:, 3].sum() - cm[3, 3]),
    }


def summarize_saved_predictions(run: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize a pre-validated teacher or final run without refitting."""
    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    pooled: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for row in ROWS:
        predictions[row] = {}
        for architecture in ARCHITECTURES:
            y, pred = _pool_model(run, row, architecture)
            pooled[(row, architecture)] = (y, pred)
            predictions[row][architecture] = {
                "metrics": metric_summary(y, pred),
                "directional_errors": _directional_counts(y, pred),
            }
    paired_vs_n0: dict[str, Any] = {}
    paired_nb_bn: dict[str, Any] = {}
    for architecture in ARCHITECTURES:
        y0, p0 = pooled[("N0", architecture)]
        paired_vs_n0[architecture] = {
            row: paired_correctness_transitions(y0, p0, pooled[(row, architecture)][1])
            for row in ROWS[1:]
        }
    for row in ROWS:
        y_nb, p_nb = pooled[(row, "NB")]
        y_bn, p_bn = pooled[(row, "BN")]
        if not np.array_equal(y_nb, y_bn):
            raise DiagnosticsError("saved NB/BN predictions do not share truth ordering")
        paired_nb_bn[row] = paired_correctness_transitions(y_nb, p_nb, p_bn)
    return {
        "stage": run["stage"],
        "results_sha256": run["results_sha256"],
        "n_per_registered_row": int(len(pooled[(ROWS[0], ARCHITECTURES[0])][0])),
        "metrics": predictions,
        "paired_vs_N0_same_architecture": paired_vs_n0,
        "paired_NB_to_BN_same_feature_row": paired_nb_bn,
        "interpretation": (
            "Teacher development rows are pooled outer validation diagnostics; they are not an unbiased "
            "nested estimate because the inner-selected G cut participates in row evaluation. "
            "Official-final results, when supplied, are descriptive only and are never used for selection."
        ),
    }


def _outer_features(
    run: Mapping[str, Any], cache_path: Path, y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as archive:
        if set(archive.files) != {"N0", "0.2", "0.35"}:
            raise DiagnosticsError("saved feature cache schema is unexpected")
        n0_all = np.asarray(archive["N0"])
        cuts = {"0.2": np.asarray(archive["0.2"]), "0.35": np.asarray(archive["0.35"])}
    if n0_all.shape != (60_000, 10) or any(v.shape != (60_000, 12) for v in cuts.values()):
        raise DiagnosticsError("saved feature cache dimensions differ from the locked train split")
    rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    n0_rows: list[np.ndarray] = []
    for fold in range(6):
        ref = next(item for item in run["records"] if item["entry"].get("fold") == fold)
        indices = np.asarray(ref["indices"], dtype=np.int64)
        truth = np.asarray(ref["y_true"], dtype=np.int64)
        if not np.array_equal(y_train[indices], truth):
            raise DiagnosticsError("saved outer truth differs from official train-only labels")
        cut_key = str(float(ref["entry"]["cut"]))
        rows.append(cuts[cut_key][indices])
        labels.append(truth)
        n0_rows.append(n0_all[indices])
    return np.concatenate(labels), np.concatenate(rows), np.concatenate(n0_rows)


def summarize_feature_availability(
    y_true: np.ndarray, selected_features: np.ndarray, n0_features: np.ndarray,
) -> dict[str, Any]:
    if selected_features.shape != (len(y_true), 12) or n0_features.shape != (len(y_true), 10):
        raise ValueError("outer feature arrays do not match the registered schema")
    return {
        "N0_N1_same_sample": {
            "n": int(len(y_true)),
            "all_10_equal_samples": int(np.count_nonzero(np.all(n0_features == selected_features[:, :10], axis=1))),
            "samples_with_any_changed_column": int(np.count_nonzero(np.any(n0_features != selected_features[:, :10], axis=1))),
            "changed_samples_by_column": {
                name: int(np.count_nonzero(n0_features[:, i] != selected_features[:, i]))
                for i, name in enumerate(features.FROZEN_FEATURE_NAMES)
            },
        },
        "G": state_distribution(y_true, selected_features[:, 10], valid_states=(1, 2, 3, 4)),
        "Q": state_distribution(y_true, selected_features[:, 11], valid_states=(1, 2, 3, 4)),
        "H_zero_hole_proxy": state_distribution(
            y_true, n0_features[:, 6], valid_states=(1, 2, 3, 4),
            zero_is_unmeasurable=False,
        ),
        "interpretation": (
            "G/Q state 0 means the geometry was unmeasurable under the locked extractor. "
            "H=0 is only the registered hole-feature proxy; no human openness label was collected."
        ),
    }


def _b0_snapshot(manual_dir: Path) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...], dict[str, Any]]:
    manifest = manual_dir / "roles_v2.json"
    provenance_path = manual_dir / "v2_provenance.json"
    if not manifest.is_file() or not provenance_path.is_file():
        raise DiagnosticsError("fixed B0 manifest and its provenance sidecar are required")
    try:
        _image_root, all_records = dataset_roles.read_role_manifest(manifest)
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        hashes = tuple(sorted(record.sample_hash for record in all_records))
        digest = hashlib.sha256(("\n".join(hashes) + "\n").encode("ascii")).hexdigest()
        if (
            provenance.get("role") != "historical pool B0"
            or provenance.get("count") != len(all_records)
            or provenance.get("sample_hash_set_sha256") != digest
            or any(record.batch_id != "B0" or record.role != "train" for record in all_records)
            or any(record.label_source != "user" for record in all_records)
        ):
            raise DiagnosticsError("B0 provenance is not the fixed historical train snapshot")
        cutoff = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        X, y, selected = dataset_roles.load_training_data(
            manifest, cutoff=cutoff, current_batch="B1", allowed_batches={"B0"}
        )
    except DiagnosticsError:
        raise
    except Exception as exc:
        raise DiagnosticsError(f"safe B0 loader failed ({type(exc).__name__})") from None
    if len(X) != len(all_records) or len(selected) != len(all_records):
        raise DiagnosticsError("B0 safe loader did not return exactly the fixed snapshot")
    return X, y, selected, {
        "count": int(len(selected)),
        "sidecar_valid": True,
        "role": "fixed historical B0 train snapshot",
        "selected_by": "dataset_roles.load_training_data with current_batch=B1, allowed_batches={B0}",
    }


def _load_unassigned_diagnostic(manual_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode only metadata-identified unassigned rows; never use them for fit."""
    root = manual_dir.resolve(strict=True)
    csv_path = root / "labels.csv"
    if not csv_path.is_file():
        return np.empty((0, 784), dtype=np.uint8), np.empty((0,), dtype=np.int64), {
            "count": 0, "decoded": 0, "role": "unassigned exploratory only",
        }
    role_meta: dict[str, tuple[str, str, int | None]] = {}
    role_manifest = root / "roles_v2.json"
    if role_manifest.is_file():
        try:
            _image_root, records = dataset_roles.read_role_manifest(role_manifest)
            for record in records:
                role_meta[record.sample_hash] = (record.role, record.label_source, int(record.label))
        except Exception as exc:
            raise DiagnosticsError(f"role manifest metadata could not be validated ({type(exc).__name__})") from None
    ui_meta_dir = root / "ui_records"
    if ui_meta_dir.is_dir():
        try:
            for meta_path in ui_meta_dir.glob("*.json"):
                resolved_meta = meta_path.resolve(strict=True)
                if root not in resolved_meta.parents:
                    raise DiagnosticsError("UI record metadata path escaped manual directory")
                value = json.loads(resolved_meta.read_text(encoding="utf-8"))
                sample_hash = value.get("sample_hash")
                if isinstance(sample_hash, str):
                    role_meta[sample_hash] = (
                        str(value.get("role", "unknown")), str(value.get("label_source", "")),
                        int(value["true_label"]) if str(value.get("true_label", "")).isdigit() else None,
                    )
        except DiagnosticsError:
            raise
        except Exception as exc:
            raise DiagnosticsError(f"UI record metadata could not be validated ({type(exc).__name__})") from None

    queued_hashes: set[str] = set()
    pending_dir = root / "ui_pending"
    if pending_dir.is_dir():
        try:
            for pending_path in pending_dir.glob("*.queue.json"):
                resolved_pending = pending_path.resolve(strict=True)
                if root not in resolved_pending.parents:
                    raise DiagnosticsError("pending metadata path escaped manual directory")
                pending = json.loads(resolved_pending.read_text(encoding="utf-8"))
                for item in pending.get("samples", ()):
                    sample_hash = item.get("sample_hash") if isinstance(item, dict) else None
                    if isinstance(sample_hash, str):
                        queued_hashes.add(sample_hash)
        except DiagnosticsError:
            raise
        except Exception as exc:
            raise DiagnosticsError(f"pending batch metadata could not be validated ({type(exc).__name__})") from None

    selected: list[tuple[str, int]] = []
    seen: set[str] = set()
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != ("sample_id", "image_path", "label", "created_utc"):
                raise DiagnosticsError("manual CSV header differs from the registered schema")
            for row in reader:
                sample_id = row.get("sample_id", "")
                if sample_id in seen:
                    raise DiagnosticsError("manual CSV contains duplicate sample references")
                seen.add(sample_id)
                if sample_id in queued_hashes:
                    continue
                meta = role_meta.get(sample_id)
                # A CSV row has an explicit user-entered label. If it has no
                # role record anywhere, preserve it as unassigned for this
                # teacher-only exploratory path; never treat it as train.
                if meta is not None and (meta[0] != "unassigned" or meta[1] != "user"):
                    continue
                if not _SAMPLE_ID.fullmatch(sample_id) or row.get("image_path") != f"images/{sample_id}.png":
                    raise DiagnosticsError("selected unassigned row has an invalid local image reference")
                try:
                    label = int(row.get("label", ""))
                except (TypeError, ValueError):
                    raise DiagnosticsError("selected unassigned row has an invalid user label") from None
                if not 0 <= label <= 9 or (meta is not None and meta[2] is not None and meta[2] != label):
                    raise DiagnosticsError("selected unassigned row does not match its explicit user label")
                selected.append((sample_id, label))
    except DiagnosticsError:
        raise
    except Exception as exc:
        raise DiagnosticsError(f"manual CSV metadata could not be read ({type(exc).__name__})") from None

    images: list[np.ndarray] = []
    labels: list[int] = []
    for sample_id, label in selected:
        image_path = (root / "images" / f"{sample_id}.png").resolve(strict=True)
        if root not in image_path.parents or not image_path.is_file():
            raise DiagnosticsError("selected unassigned image escaped the manual directory")
        try:
            with Image.open(image_path) as image:
                if image.format != "PNG" or image.mode != "L" or image.size != (28, 28):
                    raise DiagnosticsError("selected unassigned image is not 28x28 grayscale PNG")
                image.load()
                pixels = np.asarray(image, dtype=np.uint8).copy(order="C")
        except DiagnosticsError:
            raise
        except (OSError, UnidentifiedImageError, ValueError):
            raise DiagnosticsError("selected unassigned image could not be decoded") from None
        if hashlib.sha256(pixels.tobytes(order="C")).hexdigest() != sample_id:
            raise DiagnosticsError("selected unassigned image did not match its local reference")
        images.append(pixels.reshape(784))
        labels.append(label)
    X = np.stack(images).astype(np.uint8, copy=False) if images else np.empty((0, 784), dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, {
        "count": int(len(y)),
        "decoded": int(len(y)),
        "role": "user-labelled unassigned; exploratory only; never fitted",
        "selection": "metadata-first role=unassigned and label_source=user before image decode",
    }


def summarize_feature_matrix(y: np.ndarray, values: np.ndarray, cut: float) -> dict[str, Any]:
    if values.shape != (len(y), 12):
        raise ValueError("V2 diagnostic features must have 12 columns")
    return {
        "cut": float(cut),
        "G": state_distribution(y, values[:, 10], valid_states=(1, 2, 3, 4)),
        "Q": state_distribution(y, values[:, 11], valid_states=(1, 2, 3, 4)),
    }


def _predict_manual(models: Mapping[str, Any], X: np.ndarray, y: np.ndarray, cut: float) -> dict[str, Any]:
    """Aggregate predictions for one protocol; inputs stay process-local."""
    from ... import ui as ui_module

    if not len(y):
        return {"n": 0, "metrics": {}, "feature_states": {}}
    raw = np.asarray(X, dtype=np.uint8)
    features_by_row = ui_module._feature_rows_from_raw(raw, cut)
    predictions: dict[str, np.ndarray] = {
        "P-B": np.asarray(models["legacy"]["P-B"].predict(raw), dtype=np.int64),
        "P-C": np.asarray(models["legacy"]["P-C"].predict(raw), dtype=np.int64),
        "legacy_BN": np.asarray(models["legacy"]["BN"].predict(raw), dtype=np.int64),
    }
    for row in ROWS:
        for architecture in ARCHITECTURES:
            key = f"{row}__{architecture}"
            predictions[key] = np.asarray(models["v2"][key].predict(features_by_row[row]), dtype=np.int64)
    return {
        "n": int(len(y)),
        "metrics": {key: metric_summary(y, pred) for key, pred in predictions.items()},
        "feature_states": summarize_feature_matrix(y, features_by_row["N1+G+Q"], cut),
    }


def _time_summary(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    values = np.asarray(samples, dtype=np.float64) * 1000.0
    return {
        "n": int(len(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(values.mean()),
    }


def _stratified_training_indices(y: np.ndarray, *, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for label in range(10):
        candidates = np.flatnonzero(y == label)
        if len(candidates) < per_class:
            raise DiagnosticsError("official train-only source lacks a class for benchmark sampling")
        selected.extend(rng.choice(candidates, size=per_class, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def benchmark_inference_stages(
    X: np.ndarray, models: Mapping[str, Any], *, cut: float, repeats: int = 3,
) -> dict[str, Any]:
    """Measure the real single-sample model stages on train-only raw 28x28 data."""
    from ... import bayes_net
    from ... import ui as ui_module

    if X.ndim != 2 or X.shape[1] != 784 or X.dtype != np.uint8 or not len(X):
        raise ValueError("benchmark input must be raw uint8 (n,784) train data")
    stages: dict[str, list[float]] = {
        "legacy_PB_score": [], "legacy_PC_score": [], "legacy_old10_extract": [],
        "legacy_BN_raw_predict_including_extract": [], "V2_N_transform": [],
        "V2_GQ_12state_extract": [], "V2_UI_feature_adapter": [],
        "V2_all10_model_scores": [], "all13_score_path": [],
    }
    for _ in range(repeats):
        for pixels in X:
            raw = pixels.reshape(1, 784)
            t0 = time.perf_counter(); old10 = bayes_net.extract_features(raw); stages["legacy_old10_extract"].append(time.perf_counter()-t0)
            t0 = time.perf_counter(); normalized, _diag = preprocessing.transform_images(raw); stages["V2_N_transform"].append(time.perf_counter()-t0)
            t0 = time.perf_counter(); new12 = features.extract_features(normalized, features.GeometryConfig(cap_ratio_cut=cut)); stages["V2_GQ_12state_extract"].append(time.perf_counter()-t0)

            # The full wall-clock path follows the same adapter as DigitDrawingApp.
            # Its internal normalization/extraction is intentionally not added
            # again to the separately timed decomposition stages above.
            total = time.perf_counter()
            t0 = time.perf_counter(); models["legacy"]["P-B"].predict(raw); stages["legacy_PB_score"].append(time.perf_counter()-t0)
            t0 = time.perf_counter(); models["legacy"]["P-C"].predict(raw); stages["legacy_PC_score"].append(time.perf_counter()-t0)
            t0 = time.perf_counter(); models["legacy"]["BN"].predict(raw); stages["legacy_BN_raw_predict_including_extract"].append(time.perf_counter()-t0)
            t0 = time.perf_counter(); ui_rows = ui_module._feature_rows_from_raw(raw, cut); stages["V2_UI_feature_adapter"].append(time.perf_counter()-t0)
            if not np.array_equal(ui_rows["N0"], old10) or any(
                not np.array_equal(ui_rows[row], new12[:, experiments.ROWS[row]])
                for row in ROWS if row != "N0"
            ):
                raise DiagnosticsError("V2 UI feature adapter differs from the registered feature pipeline")
            t0 = time.perf_counter()
            for row in ROWS:
                row_values = ui_rows[row]
                for architecture in ARCHITECTURES:
                    models["v2"][f"{row}__{architecture}"].predict(row_values)
            stages["V2_all10_model_scores"].append(time.perf_counter()-t0)
            stages["all13_score_path"].append(time.perf_counter()-total)
    return {
        "sample_count": int(len(X)),
        "repeats": int(repeats),
        "single_sample_stages": {name: _time_summary(values) for name, values in stages.items()},
        "includes": "model calls and transforms explicitly named by stage",
        "excludes": "canvas preparation, Tk rendering, file I/O, model load, and all fitting",
        "input_domain": "stratified official training IDX samples only; no official test or manual images",
    }


def benchmark_hidden_tk_path(
    X: np.ndarray, bundle: Any,
) -> dict[str, Any]:
    """Time the actual UI recognition/table-update path in a hidden new root."""
    import tkinter as tk
    from ... import ui as ui_module

    root = tk.Tk()
    root.withdraw()
    app = None
    durations: list[float] = []
    try:
        app = ui_module.DigitDrawingApp(root, models=bundle.legacy, v2_models=bundle.v2)
        for pixels in X:
            canvas = Image.fromarray(pixels.reshape(28, 28)).resize(
                (280, 280), Image.Resampling.NEAREST
            )
            app._drawing = canvas
            app._pillow_draw = __import__("PIL.ImageDraw", fromlist=["Draw"]).Draw(canvas)
            started = time.perf_counter()
            app.recognize()
            durations.append(time.perf_counter() - started)
        root.update_idletasks()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
    return {
        "sample_count": int(len(X)),
        "single_sample_total": _time_summary(durations),
        "includes": "280x280 canvas to shared 28x28 boundary, all 3 legacy + 10 V2 predictions, posterior/factor work, widget updates, hidden Tk idle update",
        "excludes": "window display/paint, model loading, model fitting, and real manual images",
        "root_visibility": "new root withdrawn before app creation; destroyed after timing",
    }


def _aggregate_manual_protocols(
    b0_X: np.ndarray,
    b0_y: np.ndarray,
    b0_provenance: Mapping[str, Any],
    unassigned_X: np.ndarray,
    unassigned_y: np.ndarray,
    unassigned_provenance: Mapping[str, Any],
    teacher_bundle: Any,
    history_bundle: Any,
) -> dict[str, Any]:
    cut = float(teacher_bundle.metadata["cut"])
    if float(history_bundle.metadata["cut"]) != cut:
        raise DiagnosticsError("teacher-only and history protocols do not share the locked cut")
    result: dict[str, Any] = {
        "b0": dict(b0_provenance),
        "unassigned": dict(unassigned_provenance),
        "protocols": {},
        "scope_warning": (
            "B0 is a fixed historical training pool, not a future-user validation set. "
            "Teacher+history B0 scores are resubstitution because B0 was fit. "
            "No B1-B4 samples are currently available."
        ),
    }
    for name, bundle in (("teacher-only", teacher_bundle), ("teacher+history", history_bundle)):
        protocol: dict[str, Any] = {
            "cut": cut,
            "config_sha256": bundle.metadata.get("config_sha256"),
            "source_sha256": bundle.metadata.get("source_sha256"),
            "B0_fit_count": int(bundle.manual_samples),
            "B0_fit_used": bool(name == "teacher+history"),
            "B0_score": _predict_manual({"legacy": bundle.legacy, "v2": bundle.v2}, b0_X, b0_y, cut),
            "B0_score_interpretation": (
                "training-set resubstitution; descriptive only"
                if name == "teacher+history"
                else "frozen teacher-only model; B0 was not fitted, but this historical pool is not a future holdout"
            ),
            "unassigned_exploratory": _predict_manual(
                {"legacy": bundle.legacy, "v2": bundle.v2}, unassigned_X, unassigned_y, cut
            ),
            "unassigned_fit_count": 0,
            "unassigned_interpretation": "exploratory only; never used for fitting or promotion",
        }
        result["protocols"][name] = protocol
    return result


def _timed(function: Callable[[], Any], rounds: int) -> tuple[list[float], Any]:
    values: list[float] = []
    last: Any = None
    for _ in range(rounds):
        started = time.perf_counter()
        last = function()
        values.append(time.perf_counter() - started)
    return values, last


def _format_metric(metrics: Mapping[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "NA" if value is None else f"{100*float(value):.2f}%"
    return f"{fmt(metrics.get('accuracy'))} / {fmt(metrics.get('macro_f1'))}"


def render_iteration_report(result: Mapping[str, Any]) -> str:
    """Render a privacy-preserving Chinese summary from aggregate JSON."""
    dev = result["teacher_development"]
    pred = dev["predictions"]
    lines = [
        "# V2 本机聚合诊断摘要",
        "",
        "本摘要只使用已经保存的外折预测、角色安全人工汇总和本机计时；不把诊断结果用于特征、阈值或模型选择。官方最终结果仅为已锁定的一次性记录。",
        "",
        f"教师开发 run：`{dev['artifact']['run_id']}`；六折非嵌套外折，共 {dev['artifact']['outer_validation_n']:,} 个预测；results SHA-256 `{dev['artifact']['results_sha256']}`。",
        "",
        "## 教师外折总体指标",
        "",
        "| 固定特征行 | NB 准确率 / 十类宏 F1 | BN 准确率 / 十类宏 F1 |",
        "|---|---:|---:|",
    ]
    for row in ROWS:
        nb = pred["metrics"][row]["NB"]["metrics"]
        bn = pred["metrics"][row]["BN"]["metrics"]
        lines.append(f"| {row} | {_format_metric(nb)} | {_format_metric(bn)} |")
    availability = dev["feature_availability"]
    n0n1 = availability["N0_N1_same_sample"]
    lines.extend([
        "",
        f"N0/N1 十维状态在 {n0n1['all_10_equal_samples']:,}/{n0n1['n']:,} 个同样本上完全一致。",
        f"G/Q 状态 0 分别为不可测；保存的外折汇总中 G 可测 {availability['G']['measurable_nonzero']:,}/{availability['G']['n']:,}，Q 可测 {availability['Q']['measurable_nonzero']:,}/{availability['Q']['n']:,}。H=0 是合法无孔代理状态，不是不可测码。",
        "",
        "## 人工池聚合（仅已保存快照）",
        "",
    ])
    manual = result["manual"]
    lines.append(
        f"B0 固定历史训练池包含 {manual['b0']['count']} 个已标注样本；本快照的 unassigned 行数为 {manual['unassigned'].get('count', 0)}。不输出逐行标签、图像、哈希或预测。"
    )
    lines.extend([
        "",
        "| 协议 | 模型 | 正确数 / n | Accuracy / 十类宏 F1 |",
        "|---|---|---:|---:|",
    ])
    for protocol in ("teacher-only", "teacher+history"):
        metrics = manual["protocols"][protocol]["B0_score"]["metrics"]
        for key in ("legacy_BN", "N1+G+Q__BN"):
            item = metrics[key]
            correct = sum(int(item["confusion_matrix"][i][i]) for i in range(10))
            lines.append(f"| {protocol} | {key} | {correct} / {item['n']} | {_format_metric(item)} |")
    lines.extend([
        "",
        "teacher-only 未用 B0 拟合；teacher+history 的 B0 分数是同一批 55 张图上的训练重代入结果。相同汇总不证明历史数据无效或未来泛化。B1–B4 的真实前向评分在此保存快照中尚无证据。",
        "",
        "## 本机计时",
        "",
        "| 阶段 | 样本量与轮数 | p50 / p95 |",
        "|---|---:|---:|",
    ])
    cold = result["runtime"]["cold_load_and_fit"]
    history = result["runtime"]["history_fit"]
    warm = result["runtime"]["warm_inference"]
    gui = result["runtime"]["hidden_tk_recognize"]
    lines.extend([
        f"| teacher-only 全 bundle 初始化 | 60,000；{cold['rounds']} 轮 | {cold['total']['p50_ms']/1000:.3f} / {cold['total']['p95_ms']/1000:.3f} s |",
        f"| teacher+history 初始化 | 60,000 + B0 {history['B0_fit_count']}；{history['rounds']} 轮 | {history['total']['p50_ms']/1000:.3f} / {history['total']['p95_ms']/1000:.3f} s |",
        f"| 13 模型直接 warm 评分 | {warm['sample_count']} 张教师训练图 × {warm['repeats']} 次 | {warm['single_sample_stages']['all13_score_path']['p50_ms']:.2f} / {warm['single_sample_stages']['all13_score_path']['p95_ms']:.2f} ms |",
        f"| 隐藏 Tk 完整识别/控件更新 | {gui['sample_count']} 张教师训练图 | {gui['single_sample_total']['p50_ms']:.2f} / {gui['single_sample_total']['p95_ms']:.2f} ms |",
        "",
        "计时只反映记录的本机代码快照；无课程延迟门槛，不据此删除模型。teacher+history 的单轮 p95 不解释为稳定分位数。",
        "",
        "诊断 JSON 位于 ignored 的 `assignment2/runs/v2/diagnostics-*`。重渲染本摘要时默认输出到标准输出；只有显式传入 --output 才写 Markdown 文件。",
    ])
    if result.get("official_final"):
        final = result["official_final"]
        lines.extend([
            "",
            "## 已锁定的一次性官方结果（描述性）",
            "",
            "| 特征行 | NB Accuracy / F1 | BN Accuracy / F1 |",
            "|---|---:|---:|",
        ])
        for row in ROWS:
            lines.append(
                f"| {row} | {_format_metric(final['metrics'][row]['NB']['metrics'])} "
                f"| {_format_metric(final['metrics'][row]['BN']['metrics'])} |"
            )
        lines.append("该测试集已有冻结 V1 历史使用，不用于重新选择或调整模型。")
    return "\n".join(lines)


def _render_legacy_iteration_report(result: Mapping[str, Any]) -> str:
    """Kept temporarily for source compatibility; not used by any CLI default."""
    dev = result["teacher_development"]
    lines = [
        "# Assignment 2 — V2 iteration diagnostics",
        "",
        "These diagnostics reuse saved teacher outer-fold predictions and the saved one-time final evaluation. No new teacher six-fold run, official-test inference, threshold search, or model tuning was performed. The final-test block is descriptive only.",
        "",
        f"Development artifact: `{dev['artifact']['run_id']}`; stage: six-fold non-nested outer validation; rows share the locked inner-selected cut within each fold.",
        f"Saved `results.json` SHA256: `{dev['artifact']['results_sha256']}`. Locked V2 source hashes and config SHA are recorded in `diagnostics.json`.",
        f"Aggregate generation source SHA256: `{result['diagnostics_source_sha256']}`; post-run report rendering source SHA256: `{result.get('report_render_source_sha256', 'to be recorded')}`. UI source SHA256: `{result.get('ui_source_sha256', 'not recorded')}`.",
        "",
        "## Saved outer-validation model aggregates",
        "",
        "Accuracy / 10-class macro-F1. Missing-class macro values are NA; observed-class macro is retained separately in the JSON.",
        "",
        "| Feature row | NB | BN | BN−NB paired net corrections (BN) |",
        "|---|---:|---:|---:|",
    ]
    pred = dev["predictions"]["metrics"]
    paired_nb_bn = dev["predictions"]["paired_NB_to_BN_same_feature_row"]
    for row in ROWS:
        nb = pred[row]["NB"]["metrics"]
        bn = pred[row]["BN"]["metrics"]
        lines.append(f"| {row} | {_format_metric(nb)} | {_format_metric(bn)} | {paired_nb_bn[row]['net_correct_change']:+d} |")
    lines.extend(["", "The paired count is a prediction transition summary on the same saved outer cases; it is not causal evidence. The full per-class support, precision, recall, F1, confusion matrices, directional 1↔7/3↔5 errors, and paired correction/regression counts are in the aggregate JSON."])
    q_bn = pred["N1+Q"]["BN"]["directional_errors"]
    gq_bn = pred["N1+G+Q"]["BN"]["directional_errors"]
    n0_bn = pred["N0"]["BN"]["directional_errors"]
    lines.extend([
        f"On these outer predictions, BN's 3→5 errors were {n0_bn['true_3_pred_5']} for N0, {q_bn['true_3_pred_5']} for N1+Q, and {gq_bn['true_3_pred_5']} for N1+G+Q; 5→3 errors were {n0_bn['true_5_pred_3']}, {q_bn['true_5_pred_3']}, and {gq_bn['true_5_pred_3']}, respectively. Q shifts the two directions differently; the aggregate gain is not uniform error reduction.",
        f"For the GQ row, the paired BN-vs-NB transition count is {paired_nb_bn['N1+G+Q']['error_to_correct']} corrected errors and {paired_nb_bn['N1+G+Q']['correct_to_error']} new errors on the same outer samples.",
        "",
    ])
    feature = dev["feature_availability"]
    equality = feature["N0_N1_same_sample"]
    lines.extend([
        f"N0 and N1 had identical ten-state vectors on {equality['all_10_equal_samples']}/{equality['n']} saved outer samples; changed-column counts are reported per feature. This does not establish a controlled benefit of N.",
        f"On the 60,000 saved outer samples, G was measurable for {feature['G']['measurable_nonzero']}/{feature['G']['n']} ({100*feature['G']['measurable_nonzero']/feature['G']['n']:.2f}%); Q was measurable for {feature['Q']['measurable_nonzero']}/{feature['Q']['n']} ({100*feature['Q']['measurable_nonzero']/feature['Q']['n']:.2f}%). G/Q state 0 means unmeasurable under the locked extractor. H=0 is a valid no-hole feature proxy value, not missingness and not a human-labeled openness target.",
        "",
        "## Manual aggregate diagnostics",
        "",
    ])
    manual = result["manual"]
    lines.append(f"The fixed B0 snapshot contains {manual['b0']['count']} user-labeled train-role samples; its provenance sidecar and safe role-filtered decode validated. Class support is aggregated only. No validation/current/future/locked-final/unknown roles were decoded for fitting.")
    support = manual["protocols"]["teacher-only"]["B0_score"]["metrics"].get("N1+G+Q__BN", {}).get("per_class", [])
    if support:
        fmt_support = ", ".join(f"{row['label']}:{row['support']}" for row in support)
        lines.append(f"B0 class support (aggregate): {fmt_support}.")
    lines.append("Teacher-only B0 metrics describe the frozen teacher on this historical pool, not a future-user holdout. Teacher+history B0 metrics are training resubstitution because those same B0 samples were fit. No B1–B4 rows exist; no generalization or user-accuracy claim is made.")
    unassigned_n = manual["unassigned"].get("count", 0)
    lines.append(f"Current user-labelled unassigned rows available for exploratory prediction: {unassigned_n}; these are never fitted or promoted by this diagnostic.")
    lines.extend([
        "B0 is the historical first-user pool already present during development, not an independent future-user validation set. Teacher-only did not fit those 55 labels; teacher+history fit exactly those 55 through the role-safe loader, so its B0 scores are resubstitution. The two protocols happened to return the same aggregate metrics here; that does not establish no effect or future benefit.",
        "The two denominators are different: saved teacher development below used 60,000 outer predictions, while each B0 row uses 55 historical user-labeled samples. Do not compare these as a generalization estimate. On B0, legacy BN scored 40/55 (72.73%) while N1+G+Q BN scored 35/55 (63.64%); this small seen-domain result does not support replacing the legacy BN or tuning weights on B0.",
        "",
        "| Protocol | Model row | Correct / n | B0 accuracy / macro-F1 |",
        "|---|---|---:|---:|",
    ])
    for protocol in ("teacher-only", "teacher+history"):
        metrics = manual["protocols"][protocol]["B0_score"]["metrics"]
        for key in ("P-B", "P-C", "legacy_BN", *(f"{row}__{arch}" for row in ROWS for arch in ARCHITECTURES)):
            metric = metrics[key]
            correct = sum(int(metric["confusion_matrix"][i][i]) for i in range(10))
            lines.append(f"| {protocol} | {key} | {correct} / {metric['n']} | {_format_metric(metric)} |")
    b0_score = manual["protocols"]["teacher-only"]["B0_score"]
    b0_states = b0_score["feature_states"]
    lines.append(
        f"For B0, G state 0 (unmeasurable) occurred in {b0_states['G']['unmeasurable_state_0']}/{b0_states['G']['n']} cases; "
        f"Q state 0 occurred in {b0_states['Q']['unmeasurable_state_0']}/{b0_states['Q']['n']}. H=0 is a valid no-hole proxy state, not missingness or a human opening annotation."
    )
    legacy_bn = b0_score["metrics"]["legacy_BN"]
    gq_bn = b0_score["metrics"]["N1+G+Q__BN"]
    focus_f1 = ", ".join(
        f"{label}: support {legacy_bn['per_class'][label]['support']}, legacy BN F1 {100*legacy_bn['per_class'][label]['f1']:.1f}%, GQ BN F1 {100*gq_bn['per_class'][label]['f1']:.1f}%"
        for label in FOCUS_LABELS
    )
    lines.append(f"Selected B0 class details (small supports, especially digit 3): {focus_f1}. For both legacy BN and GQ BN, the 1→7 and 7→1 counts were {legacy_bn['confusion_matrix'][1][7]}/{legacy_bn['confusion_matrix'][7][1]} and {gq_bn['confusion_matrix'][1][7]}/{gq_bn['confusion_matrix'][7][1]}; the 3→5/5→3 counts were {legacy_bn['confusion_matrix'][3][5]}/{legacy_bn['confusion_matrix'][5][3]} and {gq_bn['confusion_matrix'][3][5]}/{gq_bn['confusion_matrix'][5][3]}. Each predicted digit 3 eleven times, while only one B0 true label was 3 (F1=0); this pool does not reproduce a 1/7 swap pattern.")
    lines.append("The local aggregate JSON contains all fixed-label per-class metrics, G/Q state counts, and confusion matrices; no manual row, label, image, or hash is included.")
    lines.append("The UI bug was in load_and_fit_models: it pre-extracted ten features before calling BayesNetClassifier.fit, which itself extracts from raw 784-pixel inputs. The fix passes raw 784-pixel arrays through the safe role fitter into the course classifiers; BN prediction and posterior paths already used raw pixels. A real-class regression covers safe-history fit plus UI prediction/posterior shape; locked V2 algorithms and saved predictions were not changed.")
    lines.extend(["", "## Measured local runtime", ""])
    cold = result["runtime"]["cold_load_and_fit"]
    lines.append(f"Teacher-only UI bundle initialization over 60,000 official train samples measured {cold['rounds']} cold rounds: p50 {cold['total']['p50_ms']/1000:.3f}s, p95 {cold['total']['p95_ms']/1000:.3f}s (mean {cold['total']['mean_ms']/1000:.3f}s). This includes train IDX load, legacy model fits, locked V2 restore, and cache/lock checks, but no manual data. One teacher+history initialization took {result['runtime']['history_fit']['total']['p50_ms']/1000:.3f}s, with B0 selected only through the role-safe loader.")
    warm = result["runtime"]["warm_inference"]
    lines.append(f"Warm inference used {warm['sample_count']} stratified official train samples (8 per class; seed {warm['seed']}) × {warm['repeats']} repeats. This is latency sampling only; every model bundle was fitted on all 60,000 train samples. The direct all-13 path uses the same legacy predict and V2 feature adapter as the UI; the hidden Tk path additionally measures drawing preparation, posterior/factor work, and widget updates. BN predict includes its own ten-feature extraction, so the standalone extraction microbenchmark is not added a second time to the wall-clock total.")
    lines.append(f"Measured hidden Tk recognize/update p50/p95 was {result['runtime']['hidden_tk_recognize']['single_sample_total']['p50_ms']:.2f}/{result['runtime']['hidden_tk_recognize']['single_sample_total']['p95_ms']:.2f} ms over {result['runtime']['hidden_tk_recognize']['sample_count']} train-only inputs. The 80-input all-13 direct scoring path p50/p95 was {warm['single_sample_stages']['all13_score_path']['p50_ms']:.2f}/{warm['single_sample_stages']['all13_score_path']['p95_ms']:.2f} ms. No course latency threshold is specified; measured timings alone do not justify deleting a feature or model.")
    lines.append(f"Local aggregate artifact: `{Path(result['output_dir']).as_posix()}/diagnostics.json` (ignored local run output). The recorded command used `python -B -m assignment2.research_v2.reporting.diagnostics` with the development run, saved once-final results, manual directory, 8 samples/class, 3 repeats, and seed 2026.")
    invocation = result.get("invocation", {})
    if invocation:
        command = (
            "& 'C:\\Users\\21895\\miniconda3\\python.exe' -B -m assignment2.research_v2.reporting.diagnostics "
            f"--root '{invocation['root']}' --development-run '{invocation['development_results']}' "
            f"--final-run '{invocation['final_results']}' --manual-dir '{invocation['manual_dir']}' "
            f"--per-class-benchmark {invocation['per_class_benchmark']} --repeats {invocation['repeats']} --seed {invocation['seed']}"
        )
        lines.extend(["", "Recorded PowerShell invocation:", "", "```powershell", command, "```"])
    if result.get("report_generation_command"):
        lines.extend([
            "",
            "To regenerate only this Markdown report from the saved aggregate JSON (without fitting or predicting):",
            "",
            "```powershell",
            result["report_generation_command"],
            "```",
        ])
    if result.get("report_postprocessing_note"):
        lines.extend(["", result["report_postprocessing_note"]])
    if result.get("official_final"):
        final = result["official_final"]
        lines.extend(["", "## Previously locked once-only official-final results", "", "These saved results are disclosed descriptively after all choices were locked. They were not rerun, used to select models/features/cuts, or used for optimization.", "", "| Feature row | NB accuracy / macro-F1 | BN accuracy / macro-F1 |", "|---|---:|---:|"])
        for row in ROWS:
            lines.append(f"| {row} | {_format_metric(final['metrics'][row]['NB']['metrics'])} | {_format_metric(final['metrics'][row]['BN']['metrics'])} |")
    lines.extend([
        "",
        "## Data handling and limitations",
        "",
        "No per-sample manual label, image, image hash, or prediction is written to this report or the diagnostics JSON. Manual image bytes are decoded only inside this local process after role metadata filtering and hash/shape checks; the output contains aggregates only. Diagnostics are written to an ignored `runs/v2/diagnostics-*` directory and are not part of the published repository.",
        "",
        "The saved six-fold development analysis is non-nested; the outer winner is a model-selection summary, not an unbiased estimate. Q availability and class-conditioned state counts describe the extractor and do not show that it learned human notions such as curvedness. No new study/validation experiment, threshold search, or optimization was run. Transient fits were used only to measure the actual teacher-only/history UI initialization and B0 protocol behavior; the locked numeric archive and saved predictions were unchanged.",
        "",
    ])
    return "\n".join(lines)


def render_saved_report(
    diagnostics_json: str | Path,
    *,
    output_path: str | Path | None = None,
) -> str | Path:
    """Render a Chinese aggregate summary; default output is stdout text only."""
    json_path = Path(diagnostics_json).resolve(strict=True)
    output_dir = json_path.parent
    if (output_dir.name[:12] != "diagnostics-" or output_dir.parent.name != "v2"
            or output_dir.parent.parent.name != "runs" or output_dir.parent.parent.parent.name != "assignment2"):
        raise DiagnosticsError("saved diagnostics JSON must be inside assignment2/runs/v2/diagnostics-*")
    result = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise DiagnosticsError("saved diagnostics JSON has an unsupported schema")
    if Path(result.get("output_dir", "")).resolve() != output_dir:
        raise DiagnosticsError("saved diagnostics output path does not match the JSON location")
    current_sources = experiments.source_hashes()
    if result.get("frozen_v2_source_sha256") != current_sources:
        raise DiagnosticsError("frozen V2 source hashes differ from the saved diagnostics artifact")
    assignment = output_dir.parent.parent.parent
    root = assignment.parent
    text = render_iteration_report(result)
    if output_path is None:
        return text
    report_path = Path(output_path).resolve()
    try:
        report_path.relative_to(root)
    except ValueError as exc:
        raise DiagnosticsError("diagnostic Markdown output must stay inside the repository") from exc
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return report_path


def _new_output_dir(root: Path) -> Path:
    base = root / "runs" / "v2"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base / f"diagnostics-{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"diagnostics-{stamp}-{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def run_diagnostics(
    *,
    root: str | Path,
    development_run: str | Path,
    final_run: str | Path | None = None,
    manual_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    per_class_benchmark: int = 8,
    repeats: int = 3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run aggregate-only diagnostics and local, train-only speed benchmarks."""
    project = Path(root).resolve(strict=True)
    assignment = project / "assignment2"
    source_root = assignment / "research_v2"
    if not source_root.is_dir():
        raise DiagnosticsError("V2 source root is missing")
    output = Path(output_dir).resolve() if output_dir is not None else _new_output_dir(assignment)
    runs_root = (assignment / "runs" / "v2").resolve()
    if not output.is_relative_to(runs_root) or not output.name.startswith("diagnostics-"):
        raise DiagnosticsError("diagnostics output must be a unique runs/v2/diagnostics-* directory")
    if output.exists() and any(output.iterdir()):
        raise DiagnosticsError("diagnostics output directory must be new and empty")
    output.mkdir(parents=True, exist_ok=True)
    manual_root = Path(manual_dir).resolve(strict=True) if manual_dir is not None else assignment / "manual"
    dev_results = Path(development_run).resolve(strict=True)
    if dev_results.is_dir():
        dev_results = dev_results / "results.json"
    dev = analysis.load_run(dev_results, stage="teacher_development", source_root=source_root)
    final = None
    final_results_path: Path | None = None
    if final_run is not None:
        final_results_path = Path(final_run).resolve(strict=True)
        if final_results_path.is_dir():
            final_results_path = final_results_path / FINAL_RELATIVE
        final = analysis.load_run(final_results_path, stage="official_final", source_root=source_root)

    X_train, y_train, train_hashes = experiments.load_train()
    if X_train.shape != (60_000, 784) or y_train.shape != (60_000,):
        raise DiagnosticsError("train-only IDX loader did not return 60,000 aligned samples")
    run_dir = dev["run_dir"]
    feature_path = run_dir / "data" / "features.npz"
    if not feature_path.is_file():
        raise DiagnosticsError("saved development train feature cache is missing")
    labels_outer, selected_outer, n0_outer = _outer_features(dev, feature_path, y_train)
    dev_summary = summarize_saved_predictions(dev)
    dev_summary["feature_availability"] = summarize_feature_availability(
        labels_outer, selected_outer, n0_outer
    )
    dev_summary["artifact"] = {
        "run_id": run_dir.name,
        "results_sha256": dev["results_sha256"],
        "feature_cache_sha256": analysis.sha256_file(feature_path),
        "source_sha256": dev["config"].get("source_sha256"),
        "config_sha256": dev["config"].get("config_sha256"),
        "train_images_sha256": train_hashes.get("images_sha256"),
        "train_labels_sha256": train_hashes.get("labels_sha256"),
        "outer_validation_n": int(dev_summary["n_per_registered_row"]),
        "outer_fold_count": 6,
    }

    final_summary = summarize_saved_predictions(final) if final is not None else None
    if final_summary is not None:
        lock = json.loads((final["run_dir"] / "final_lock.json").read_text(encoding="utf-8"))
        final_summary["artifact"] = {
            "results_sha256": final["results_sha256"],
            "lock_sha256": analysis.sha256_file(final["run_dir"] / "final_lock.json"),
            "config_sha256": final["config"].get("config_sha256"),
            "source_sha256": final["config"].get("source_sha256"),
            "test_sample_count": int(final_summary["n_per_registered_row"]),
            "interpretation": "saved once-only result; descriptive only; no selection or tuning",
        }

    # One teacher-only loader cycle provides the exact frozen bundles for warm
    # public-train scoring. Separate loader/fit measurements below are cold.
    from ... import ui as ui_module
    cold_times, teacher_bundle = _timed(
        lambda: ui_module.load_ui_models(protocol="teacher-only", current_batch="B1"), rounds=3
    )
    if teacher_bundle.metadata.get("lock_sha256") != dev["payload"].get("lock_sha256", teacher_bundle.metadata.get("lock_sha256")):
        raise DiagnosticsError("loaded teacher UI bundle does not match the saved locked run")
    history_times, history_bundle = _timed(
        lambda: ui_module.load_ui_models(
            protocol="teacher+history", current_batch="B1", manual_dir=manual_root
        ),
        rounds=1,
    )
    b0_X, b0_y, _b0_records, b0_provenance = _b0_snapshot(manual_root)
    unassigned_X, unassigned_y, unassigned_provenance = _load_unassigned_diagnostic(manual_root)
    if teacher_bundle.manual_samples != 0 or history_bundle.manual_samples != len(b0_y):
        raise DiagnosticsError("protocol training counts do not match teacher-only/B0 role boundaries")
    manual_summary = _aggregate_manual_protocols(
        b0_X, b0_y, b0_provenance, unassigned_X, unassigned_y,
        unassigned_provenance, teacher_bundle, history_bundle,
    )
    manual_summary["b0"].update(b0_provenance)
    manual_summary["unassigned"].update(unassigned_provenance)

    # Cold components: numeric model restoration and legacy fit are measured
    # separately from complete bundle initialization.
    v2_restore_times, _ = _timed(
        lambda: experiments.load_locked_models(teacher_bundle.metadata["run_id"]), rounds=3
    )
    # Train arrays are already loaded; this times classifier fit only.
    legacy_fit_times, _ = _timed(
        lambda: ui_module.load_and_fit_models(
            data_protocol="teacher-only", current_batch="B1", train_data=(X_train, y_train)
        ), rounds=3
    )

    sample_indices = _stratified_training_indices(
        y_train, per_class=per_class_benchmark, seed=seed
    )
    sample_X = np.ascontiguousarray(X_train[sample_indices], dtype=np.uint8)
    warm = benchmark_inference_stages(
        sample_X, {"legacy": teacher_bundle.legacy, "v2": teacher_bundle.v2},
        cut=float(teacher_bundle.metadata["cut"]), repeats=repeats,
    )
    warm["seed"] = int(seed)
    warm["stratification"] = f"{per_class_benchmark} per true class, selected from official train IDX"
    try:
        gui_timing = benchmark_hidden_tk_path(sample_X, teacher_bundle)
    except Exception as exc:
        gui_timing = {
            "sample_count": 0,
            "available": False,
            "failure_type": type(exc).__name__,
            "failure_message": "hidden Tk benchmark unavailable in this desktop environment",
        }
    else:
        gui_timing["available"] = True

    # Manual times are descriptive local compute-only timings. No sample-level
    # output is retained; each protocol is predict-only for unassigned rows.
    def timed_manual(bundle: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        if not len(y):
            return {"n": 0, "total_ms": 0.0, "mean_ms_per_sample": None}
        raw = np.asarray(X, dtype=np.uint8)
        times: list[float] = []
        cut = float(bundle.metadata["cut"])
        for i in range(len(raw)):
            sample = raw[i:i+1]
            started = time.perf_counter()
            legacy = bundle.legacy
            legacy["P-B"].predict(sample); legacy["P-C"].predict(sample)
            legacy["BN"].predict(sample)
            rows = ui_module._feature_rows_from_raw(sample, cut)
            for row in ROWS:
                for arch in ARCHITECTURES:
                    bundle.v2[f"{row}__{arch}"].predict(rows[row])
            times.append(time.perf_counter()-started)
        return {"n": int(len(y)), "per_sample": _time_summary(times), "scope": "predict/feature extraction only; excludes fit and decode"}

    manual_speed: dict[str, Any] = {"teacher-only": {}, "teacher+history": {}}
    for protocol, bundle in (("teacher-only", teacher_bundle), ("teacher+history", history_bundle)):
        manual_speed[protocol]["B0_seen"] = timed_manual(bundle, b0_X, b0_y)
        manual_speed[protocol]["unassigned_exploratory"] = timed_manual(bundle, unassigned_X, unassigned_y)

    result: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "output_dir": str(output),
        "diagnostics_source_sha256": analysis.sha256_file(Path(__file__).resolve()),
        "ui_source_sha256": analysis.sha256_file(assignment / "ui.py"),
        "frozen_v2_source_sha256": experiments.source_hashes(),
        "invocation": {
            "root": str(project),
            "development_results": str(dev_results),
            "final_results": None if final_results_path is None else str(final_results_path),
            "manual_dir": str(manual_root),
            "per_class_benchmark": int(per_class_benchmark),
            "repeats": int(repeats),
            "seed": int(seed),
            "python": __import__("platform").python_version(),
        },
        "teacher_development": {"artifact": dev_summary["artifact"], "predictions": dev_summary,
                                "feature_availability": dev_summary["feature_availability"]},
        "manual": manual_summary,
        "official_final": final_summary,
        "runtime": {
            "cold_load_and_fit": {"rounds": len(cold_times), "total": _time_summary(cold_times),
                                  "includes": "60k train-only IDX load, source/lock/cache verification, three legacy fits, and numeric locked V2 model restore",
                                  "excludes": "Tk root/UI widget creation and manual history"},
            "locked_v2_restore_only": {"rounds": len(v2_restore_times), "total": _time_summary(v2_restore_times),
                                       "includes": "numeric final_models.npz restore and lock hash verification; no fit"},
            "legacy_train_fit_only": {"rounds": len(legacy_fit_times), "total": _time_summary(legacy_fit_times),
                                      "sample_count": int(len(y_train)), "includes": "three legacy classifier fits on official train arrays; train IDX load excluded"},
            "history_fit": {"rounds": len(history_times), "total": _time_summary(history_times),
                            "sample_count": int(len(y_train)), "B0_fit_count": int(history_bundle.manual_samples),
                            "includes": "train-only load, fixed B0 role-safe decode, legacy and all ten V2 history model fits; no B1-B4"},
            "warm_inference": warm,
            "hidden_tk_recognize": gui_timing,
            "manual_predict_only": manual_speed,
            "machine": {
                "platform": __import__("platform").platform(),
                "python": __import__("platform").python_version(),
                "numpy": np.__version__,
                "timer": "time.perf_counter; per-sample p50/p95 over sample×repeat calls",
                "threads_note": "BLAS/OpenMP thread environment not changed by diagnostics",
            },
        },
        "data_provenance": {
            "development": "verified saved 6-fold outer predictions and feature cache",
            "training_benchmark": "canonical official 60k train IDX only",
            "manual": "fixed B0 and metadata-filtered user-labelled unassigned rows only; local aggregate output",
            "official_test": "loaded only from saved once-final y_true/y_pred artifact when provided; no raw test loader called",
            "model_fit": "locked numeric archive unchanged; only transient diagnostic UI bundles fit",
        },
    }
    _write_json(output / "diagnostics.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-saved-json", type=Path,
                        help="render a Markdown summary from saved aggregate diagnostics JSON; stdout unless --output is supplied")
    parser.add_argument("--output", type=Path,
                        help="explicit destination for --render-saved-json; no report file is written by default")
    parser.add_argument("--root", type=Path, help="repository root")
    parser.add_argument("--development-run", type=Path,
                        help="saved teacher-development run directory or results.json")
    parser.add_argument("--final-run", type=Path,
                        help="optional saved once-final run directory or official_test/results.json")
    parser.add_argument("--manual-dir", type=Path, help="ignored local manual directory")
    parser.add_argument("--output-dir", type=Path, help="new ignored diagnostics-* output directory")
    parser.add_argument("--per-class-benchmark", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.render_saved_json is not None:
        rendered = render_saved_report(args.render_saved_json, output_path=args.output)
        if isinstance(rendered, Path):
            print(json.dumps({"report": str(rendered), "render_only": True}, ensure_ascii=False))
        else:
            print(rendered)
        return 0
    if args.output is not None:
        parser.error("--output is used only with --render-saved-json")
    if args.root is None or args.development_run is None:
        parser.error("--root and --development-run are required unless --render-saved-json is used")
    result = run_diagnostics(
        root=args.root,
        development_run=args.development_run,
        final_run=args.final_run,
        manual_dir=args.manual_dir,
        output_dir=args.output_dir,
        per_class_benchmark=args.per_class_benchmark,
        repeats=args.repeats,
        seed=args.seed,
    )
    print(json.dumps({
        "output_dir": result["output_dir"],
        "development": result["teacher_development"]["artifact"],
        "manual": {"b0_count": result["manual"]["b0"]["count"],
                   "unassigned_count": result["manual"]["unassigned"]["count"]},
        "runtime": {"cold": result["runtime"]["cold_load_and_fit"]["total"],
                    "history": result["runtime"]["history_fit"]["total"],
                    "warm": result["runtime"]["warm_inference"]["single_sample_stages"],
                    "gui": result["runtime"]["hidden_tk_recognize"]},
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
