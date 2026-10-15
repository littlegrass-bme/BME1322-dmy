"""One post-hoc train-only interaction check for the two best primary gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import dataset_roles
from assignment2.research_v2.evaluation import metrics
from assignment2.research_v3 import explore
from assignment2.research_v3.core_gating import CARDS, FEATURES, PRIMARY_EDGES, _load_matrix, apply_shared_contexts


RULES = {"Ru": [1], "BL": [3]}


def _paired(y, base, pred):
    corrected = int(np.sum((base != y) & (pred == y)))
    regressed = int(np.sum((base == y) & (pred != y)))
    return {"corrected": corrected, "regressed": regressed, "net_corrected": corrected - regressed}


def run(root, development, initial, refined, first_run, output):
    root, development, initial, refined, first_run, output = map(
        lambda p: Path(p).resolve(), (root, development, initial, refined, first_run, output))
    output.relative_to((root / "assignment2/runs").resolve())
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    _, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    matrix = _load_matrix(root, development, initial)
    feature_sha = hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
    with np.load(development / "split.npz", allow_pickle=False) as z:
        folds = tuple(z[str(i)].copy() for i in range(6))
    if not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y))) or len(y) != 60000:
        raise ValueError("folds must partition all 60000 training rows exactly once")
    source = json.loads((first_run / "summary.json").read_text(encoding="utf-8"))
    if source.get("feature_matrix_sha256") != feature_sha or source.get("official_test_opened") is not False:
        raise ValueError("combined gate must use the same train-only 12-feature matrix")
    records = {(r["group"], r["name"]): r for r in source["results"]}
    def load(name):
        record = records[("primary_original", name)]
        archive = first_run / record["predictions"]
        if hashlib.sha256(archive.read_bytes()).hexdigest() != record["predictions_sha256"]:
            raise ValueError(f"source prediction hash mismatch: {name}")
        with np.load(archive, allow_pickle=False) as z:
            truth, pred, proba, indices = (z[k].copy() for k in ("y_true", "y_pred", "probabilities", "indices"))
        if not np.array_equal(truth, y) or not np.array_equal(indices, np.arange(len(y))):
            raise ValueError(f"source labels/indices mismatch: {name}")
        if not np.array_equal(np.argmax(proba, axis=1), pred):
            raise ValueError(f"source probabilities do not reproduce predictions: {name}")
        return record, pred
    baseline_record, baseline = load("ungated")
    ru_record, ru = load("Ru_off_1")
    bl_record, bl = load("BL_off_3")
    parents = explore.parent_map(FEATURES, PRIMARY_EDGES)
    prediction = np.empty(len(y), dtype=np.uint8)
    probabilities = np.empty((len(y), 10), dtype=np.float64)
    fold_accuracy = []
    for valid in folds:
        train = np.setdiff1d(np.arange(len(y)), valid)
        fitted = _DiscreteCPTModel(CARDS, parents, alpha=1).fit(matrix[train], y[train])
        apply_shared_contexts(fitted, RULES)
        scores = fitted.score(matrix[valid]); scores -= scores.max(axis=1, keepdims=True)
        proba = np.exp(scores); proba /= proba.sum(axis=1, keepdims=True)
        probabilities[valid] = proba
        prediction[valid] = np.argmax(proba, axis=1)
        fold_accuracy.append(float(np.mean(prediction[valid] == y[valid])))
    summary = metrics(y, prediction)
    logloss = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1)).mean())
    brier = float(np.square(probabilities - np.eye(10)[y]).sum(axis=1).mean())
    if not np.isfinite(logloss) or not np.isfinite(brier):
        raise ValueError("nonfinite log loss")
    archive = output / "primary_original__Ru1_BL3_combined.npz"
    np.savez_compressed(archive, y_true=y, y_pred=prediction, probabilities=probabilities, indices=np.arange(len(y)))
    comparisons = {"ungated": _paired(y, baseline, prediction), "Ru_off_1": _paired(y, ru, prediction), "BL_off_3": _paired(y, bl, prediction)}
    interaction = {"accuracy_pp_vs_additive_single_effects": 100 * (summary["accuracy"] - ru_record["metrics"]["accuracy"] - bl_record["metrics"]["accuracy"] + baseline_record["metrics"]["accuracy"]),
                   "log_loss_vs_additive_single_effects": logloss - ru_record["log_loss"] - bl_record["log_loss"] + baseline_record["log_loss"],
                   "brier_vs_additive_single_effects": brier - ru_record["brier_score"] - bl_record["brier_score"] + baseline_record["brier_score"]}
    cm = np.asarray(summary["confusion_matrix"])
    payload = {"schema_version": 1, "n": len(y), "stage": "post-hoc exploratory train-only interaction check",
               "official_test_opened": False, "features": list(FEATURES), "edges": [list(x) for x in PRIMARY_EDGES],
               "rules": RULES, "feature_matrix_sha256": feature_sha, "metrics": summary,
               "log_loss": logloss, "brier_score": brier, "fold_accuracy": fold_accuracy,
               "delta_pp_vs_original_candidate": 100 * (summary["accuracy"] - source["baseline_original_accuracy"]),
               "comparisons": comparisons, "interaction": interaction,
               "per_class_delta_pp_vs_ungated": [{"label": c, **{k: 100 * (summary["per_class"][c][k] - baseline_record["metrics"]["per_class"][c][k]) for k in ("precision", "recall", "f1")}} for c in range(10)],
               "confusion_cells": {"7_to_9": {"ungated": int(np.asarray(baseline_record["metrics"]["confusion_matrix"])[7, 9]),
                                                 "ru_single": int(np.asarray(ru_record["metrics"]["confusion_matrix"])[7, 9]),
                                                 "bl_single": int(np.asarray(bl_record["metrics"]["confusion_matrix"])[7, 9]), "combined": int(cm[7, 9])},
                                   "9_to_7": {"ungated": int(np.asarray(baseline_record["metrics"]["confusion_matrix"])[9, 7]),
                                              "ru_single": int(np.asarray(ru_record["metrics"]["confusion_matrix"])[9, 7]),
                                              "bl_single": int(np.asarray(bl_record["metrics"]["confusion_matrix"])[9, 7]), "combined": int(cm[9, 7])}},
               "predictions": archive.name, "predictions_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "source_summary_sha256": hashlib.sha256((first_run / "summary.json").read_bytes()).hexdigest(),
               "source_single_records": {k: {"name": r["name"], "predictions_sha256": r["predictions_sha256"]} for k, r in (("ungated", baseline_record), ("Ru_off_1", ru_record), ("BL_off_3", bl_record))},
               "elapsed_seconds": time.perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("combined", summary["accuracy"], "delta_vs_original_pp", payload["delta_pp_vs_original_candidate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "development", "initial", "refined", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--first-run", type=Path, required=True)
    run(**vars(parser.parse_args()))
