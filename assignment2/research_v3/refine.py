"""Predeclared compact designs and observed-shape gates on train-only folds."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from assignment2.research_v3 import explore
from assignment2.research_v2 import analysis, dataset_roles
from assignment2.research_v2.evaluation import metrics
from assignment2.bayes_net import _DiscreteCPTModel


def hole_gates(matrix):
    """Observed H selects measured states, with 0 reserved for inactive.

GE: H=0 -> endpoint 0/1/2/3+ encoded as 1/2/3/4; otherwise 0.
GJ: H>0 -> branch 0/1/2/3+ encoded as 1/2/3/4; otherwise 0.
"""
    hole = matrix[:, 6]
    ge = np.where(hole == 0, np.minimum(matrix[:, 8], 3) + 1, 0)
    gj = np.where(hole > 0, matrix[:, 9] + 1, 0)
    return np.stack((ge, gj), axis=1).astype(np.uint8)


def run(root, development, initial, destination):
    root, development, initial, destination = map(lambda path: path.resolve(), (root, development, initial, destination))
    destination.relative_to(root / "assignment2/runs")
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    verified = analysis.load_run(development / "results.json", stage="teacher_development", source_root=root / "assignment2/research_v2")
    _, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    with np.load(development / "split.npz", allow_pickle=False) as data:
        folds = tuple(data[str(i)].copy() for i in range(6))
    with np.load(development / "data/features.npz", allow_pickle=False) as data:
        cache = {key: data[key].copy() for key in ("0.2", "0.35")}
    with np.load(initial / "new_features.npz", allow_pickle=False) as data:
        new = data["features"].copy()
    chosen = {int(item["fold"]): str(item["chosen"]) for item in verified["payload"]["selections"]}
    matrices = [np.concatenate((cache[chosen[i]], new, hole_gates(cache[chosen[i]])), axis=1) for i in range(6)]
    all_names = tuple(explore.FEATURE_NAMES) + explore.NEW_NAMES + ("GE", "GJ")
    cards = dict(zip(explore.FEATURE_NAMES, explore.FEATURE_CARDINALITIES)) | dict.fromkeys(explore.NEW_NAMES + ("GE", "GJ"), 5)
    baseline_prediction = np.empty(len(y), dtype=np.uint8)
    for i, validation in enumerate(folds):
        item = verified["by_key"][(i, "N1+G+Q", "BN")]
        if not np.array_equal(item["indices"], validation) or not np.array_equal(item["y_true"], y[validation]):
            raise ValueError("refinement folds and labels must match the verified baseline")
        baseline_prediction[validation] = item["y_pred"]
    baseline = metrics(y, baseline_prediction)
    records = []

    def score(tag, names, edges):
        if not 6 <= len(names) <= 12 or len(edges) < 2:
            raise ValueError("refinement candidates must meet course node and edge constraints")
        prediction = np.empty(len(y), dtype=np.uint8)
        fold_accuracy = []
        for i, validation in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), validation)
            values = matrices[i][:, [all_names.index(name) for name in names]]
            model = _DiscreteCPTModel(tuple(cards[name] for name in names), explore.parent_map(names, edges), alpha=1)
            model.fit(values[train], y[train])
            prediction[validation] = np.argmax(model.score(values[validation]), axis=1)
            fold_accuracy.append(float(np.mean(prediction[validation] == y[validation])))
        summary = metrics(y, prediction)
        archive = destination / (tag + ".npz")
        np.savez_compressed(archive, y_true=y, y_pred=prediction, indices=np.arange(len(y)))
        record = dict(name=tag, features=list(names), edges=[list(edge) for edge in edges], metrics=summary,
                      fold_accuracy=fold_accuracy, delta_pp=100 * (summary["accuracy"] - baseline["accuracy"]),
                      corrected=int(np.sum((baseline_prediction != y) & (prediction == y))),
                      regressed=int(np.sum((baseline_prediction == y) & (prediction != y))), predictions=archive.name,
                      predictions_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        records.append(record)
        print(tag, f"{100 * summary['accuracy']:.4f}%", f"{record['delta_pp']:+.4f}pp", flush=True)

    old = tuple(explore.FEATURE_NAMES)
    gated = tuple(name for name in old if name not in {"E", "J"}) + ("GE", "GJ")
    score("hole_gate_E_J", gated, (("H", "GE"), ("H", "GJ")))
    strong = ("V", "L", "K", "Ru", "H", "C", "E", "J", "BU", "BL", "DU", "DL")
    gated_strong = tuple(name for name in strong if name not in {"E", "J"}) + ("GE", "GJ")
    score("hole_gate_compact", gated_strong, (("H", "GE"), ("H", "GJ")))
    # Both edges are manually declared: upper/lower concavity and stroke axes
    # describe related parts of the same shape even within a digit class.
    core = ("V", "L", "K", "Ru", "Rl", "H", "BU", "BL", "DU", "DL")
    shape_edges = (("BU", "BL"), ("DU", "DL"))
    score("shape_core_10", core, shape_edges)
    for extras in (("A",), ("BX",), ("MX",), ("LR",), ("TB",), ("BX", "MX"), ("A", "BX"), ("A", "MX"), ("LR", "TB")):
        names = core + extras
        score("shape_core_" + "_".join(extras), names, shape_edges)
    # Test whether topology dependence retains more information than the
    # direction-pair edge; this is a declared alternative, not graph search.
    score("shape_core_H_Ru", core + ("A", "MX"), (("BU", "BL"), ("H", "Ru")))
    payload = dict(schema_version=1, n=len(y), seed=2026, baseline=baseline, results=records,
                   stage="exploratory train-only six-fold development", official_test_opened=False,
                   candidate_descriptions=explore.NEW_DESCRIPTIONS | {"GE": "H=0 时启用端点数，其他图像为关闭状态0", "GJ": "H>0 时启用分支数，其他图像为关闭状态0"},
                   elapsed_seconds=time.perf_counter() - started,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.development, args.initial, args.output)
