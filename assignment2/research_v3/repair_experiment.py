"""Matched endpoint-repair ablation, using only the 60,000 training images.

Four geometric settings and the adoption criteria are declared before scoring.
Compare the locked V2, geometry-only V2 repair, and the current twelve-feature
research candidate on the same saved folds. Official-test files are never read.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import analysis, dataset_roles, features
from assignment2.research_v2.evaluation import metrics
from assignment2.research_v2.preprocessing import transform_images
from assignment2.research_v3 import explore, model
from assignment2.research_v3.endpoint_repair import EXPERIMENT_CONFIGS, protected_topology, repair_variants


METRIC_KEYS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
ADOPTION_RULE = {
    "aggregate": "accuracy and all three macro metrics strictly improve",
    "per_class": "precision, recall and F1 of every digit do not decrease",
    "folds": "accuracy of every saved fold does not decrease",
    "focus": "errors in the preregistered high-error cells do not increase",
    "geometry": "neither G nor Q measurable coverage decreases",
    "topology": "all original foreground and all existing hole pixels preserved",
    "paired_uncertainty": "normal-approximation paired accuracy 95% interval is wholly positive",
    "target": "current twelve-feature shape-core BN; V2 results are diagnostic controls",
}


def evaluate(matrices, y, folds, names, cards, edges):
    predicted = np.empty(len(y), dtype=np.uint8)
    fold_accuracy = []
    loss = brier = 0.0
    for index, validation in enumerate(folds):
        training = np.setdiff1d(np.arange(len(y)), validation)
        values = matrices[index]
        classifier = _DiscreteCPTModel(cards, explore.parent_map(names, edges), alpha=1)
        classifier.fit(values[training], y[training])
        scores = classifier.score(values[validation])
        predicted[validation] = np.argmax(scores, axis=1)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        true_probabilities = probabilities[np.arange(len(validation)), y[validation]]
        loss -= float(np.log(true_probabilities).sum())
        brier += float((np.square(probabilities).sum(axis=1) - 2 * true_probabilities + 1).sum())
        fold_accuracy.append(float(np.mean(predicted[validation] == y[validation])))
    result = metrics(y, predicted)
    result.update(log_loss=loss / len(y), brier_score=brier / len(y))
    return predicted, result, fold_accuracy


def compare_result(y, prediction, baseline_prediction, summary, baseline, fold_scores, baseline_folds, focus, coverage):
    corrected = int(np.sum((baseline_prediction != y) & (prediction == y)))
    regressed = int(np.sum((baseline_prediction == y) & (prediction != y)))
    delta = (corrected - regressed) / len(y)
    standard_error = np.sqrt(max(0.0, (corrected + regressed) / len(y) - delta ** 2) / len(y))
    interval = [float(100 * (delta - 1.96 * standard_error)), float(100 * (delta + 1.96 * standard_error))]
    per_class = []
    for old, new in zip(baseline["per_class"], summary["per_class"]):
        per_class.append(dict(label=old["label"], **{key + "_delta_pp": 100 * (new[key] - old[key])
                                                  for key in ("precision", "recall", "f1")}))
    old_cm, new_cm = np.asarray(baseline["confusion_matrix"]), np.asarray(summary["confusion_matrix"])
    cells = [dict(true=int(a), prediction=int(b), before=int(old_cm[a, b]), after=int(new_cm[a, b]),
                  delta=int(new_cm[a, b] - old_cm[a, b])) for a, b in focus]
    checks = {
        "aggregate": all(summary[key] > baseline[key] + 1e-12 for key in METRIC_KEYS),
        "per_class": all(row[key + "_delta_pp"] >= -1e-10 for row in per_class for key in ("precision", "recall", "f1")),
        "folds": all(new >= old - 1e-12 for new, old in zip(fold_scores, baseline_folds)),
        "focus": all(cell["delta"] <= 0 for cell in cells),
        "geometry": all(coverage[key + "_measurable_after"] >= coverage[key + "_measurable_before"] for key in ("G", "Q")),
        "topology": coverage["topology_violations"] == 0,
        "paired_uncertainty": bool(interval[0] > 0),
    }
    return dict(corrected=corrected, regressed=regressed, net_corrected=corrected - regressed,
                metric_delta_pp={key: 100 * (summary[key] - baseline[key]) for key in METRIC_KEYS},
                log_loss_delta=summary["log_loss"] - baseline["log_loss"],
                brier_score_delta=summary["brier_score"] - baseline["brier_score"],
                per_class_delta=per_class, focus_cells=cells, paired_accuracy_95_interval_pp=interval,
                adoption_checks=checks, adoption_eligible=all(checks.values()))


def run(root, development, initial, refined, destination):
    root, development, initial, refined, destination = [path.resolve() for path in
                                                       (root, development, initial, refined, destination)]
    destination.relative_to(root / "assignment2/runs")
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    X, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    y = y.astype(np.int64)
    verified = analysis.load_run(development / "results.json", stage="teacher_development",
                                source_root=root / "assignment2/research_v2")
    with np.load(development / "split.npz", allow_pickle=False) as archive:
        folds = tuple(archive[str(index)].copy() for index in range(6))
    if not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y))):
        raise ValueError("saved folds must partition the training set exactly once")
    with np.load(development / "data/features.npz", allow_pickle=False) as archive:
        original = {key: archive[key].copy() for key in ("0.2", "0.35")}
    with np.load(initial / "new_features.npz", allow_pickle=False) as archive:
        original_new = archive["features"].copy()
    chosen = {int(row["fold"]): str(row["chosen"]) for row in verified["payload"]["selections"]}
    all_names = features.FEATURE_NAMES + explore.NEW_NAMES
    core_columns = [all_names.index(name) for name in model.FEATURE_NAMES]
    original_core = np.concatenate((original["0.2"], original_new), axis=1)[:, core_columns]
    baseline_v2_matrices = [original[chosen[index]] for index in range(6)]
    original_v2_prediction = np.empty(len(y), dtype=np.uint8)
    for index, validation in enumerate(folds):
        saved = verified["by_key"][(index, "N1+G+Q", "BN")]
        if not np.array_equal(saved["indices"], validation) or not np.array_equal(saved["y_true"], y[validation]):
            raise ValueError("saved V2 labels or indices differ from the experiment")
        original_v2_prediction[validation] = saved["y_pred"]
    with np.load(refined / "control_BN.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["y_true"], y) or not np.array_equal(archive["indices"], np.arange(len(y))):
            raise ValueError("current candidate labels or indices differ from the experiment")
        original_core_prediction = archive["y_pred"].copy()
    baselines = {}
    for tag, matrices, names, cards, edges, saved_prediction in (
        ("V2", baseline_v2_matrices, features.FEATURE_NAMES, features.FEATURE_CARDINALITIES,
         explore.EDGES, original_v2_prediction),
        ("shape_core", [original_core] * 6, model.FEATURE_NAMES, model.FEATURE_CARDINALITIES,
         model.FEATURE_EDGES, original_core_prediction),
    ):
        prediction, summary, fold_accuracy = evaluate(matrices, y, folds, names, cards, edges)
        if not np.array_equal(prediction, saved_prediction):
            raise ValueError(tag + " baseline must reproduce every saved prediction")
        baselines[tag] = dict(metrics=summary, fold_accuracy=fold_accuracy, exact_prediction_match=True)
        print("baseline", tag, f"accuracy={100 * summary['accuracy']:.4f}%", flush=True)

    v2_cm = np.asarray(baselines["V2"]["metrics"]["confusion_matrix"])
    focus = [(a, b) for a in range(10) for b in range(10) if a != b and v2_cm[a, b] * 10000 / len(y) > 80]
    baseline_geometry = {key + "_measurable_before": int(np.count_nonzero(original["0.2"][:, column]))
                         for key, column in (("G", 10), ("Q", 11))}
    prepared = {tag: dict(old={key: values.copy() for key, values in original.items()}, new=original_new.copy(),
                         coverage=dict(changed_images=0, bridges=0, added_pixels=0, holes_increased_images=0,
                                       components_reduced_images=0, topology_violations=0,
                                       rejected_protected_hole=0, rejected_hole_count=0,
                                       changed_by_digit=[0] * 10, **baseline_geometry),
                         examples=[]) for tag in EXPERIMENT_CONFIGS}
    for start in range(0, len(X), 512):
        normalized, _ = transform_images(X[start:start + 512])
        changed = {tag: [] for tag in EXPERIMENT_CONFIGS}
        for offset, flat in enumerate(normalized):
            image = flat.reshape(28, 28)
            for tag, (repaired, record) in repair_variants(image).items():
                state = prepared[tag]
                coverage = state["coverage"]
                for reason in ("protected_hole", "hole_count"):
                    coverage["rejected_" + reason] += record["rejected"][reason]
                if not record["bridges"]:
                    continue
                mask_before, mask_after = image > 64, repaired > 64
                if not protected_topology(mask_before, mask_after, EXPERIMENT_CONFIGS[tag].hole_policy):
                    coverage["topology_violations"] += 1
                    raise ValueError("endpoint bridge violated its topology policy")
                index = start + offset
                changed[tag].append((index, repaired))
                coverage["changed_images"] += 1
                coverage["changed_by_digit"][int(y[index])] += 1
                coverage["bridges"] += len(record["bridges"])
                coverage["added_pixels"] += sum(item["added_pixels"] for item in record["bridges"])
                coverage["holes_increased_images"] += int(record["holes_after"] > record["holes_before"])
                before = ndimage.label(mask_before, np.ones((3, 3), dtype=np.uint8))[1]
                after = ndimage.label(mask_after, np.ones((3, 3), dtype=np.uint8))[1]
                coverage["components_reduced_images"] += int(after < before)
                if len(state["examples"]) < 12:
                    state["examples"].append((index, image.copy(), repaired.copy()))
        for tag, changed_images in changed.items():
            if not changed_images:
                continue
            indices = np.asarray([row[0] for row in changed_images])
            repaired = np.stack([row[1] for row in changed_images]).reshape(-1, 784)
            measured, diagnostics = features.extract_features(repaired, return_diagnostics=True)
            prepared[tag]["old"]["0.2"][indices] = measured
            other_cut = measured.copy()
            other_cut[:, 10] = [features.encode_g_state(record["g_metrics"], features.GeometryConfig(0.35))
                                if record["g_metrics"] is not None else 0 for record in diagnostics]
            prepared[tag]["old"]["0.35"][indices] = other_cut
            prepared[tag]["new"][indices] = explore.candidate_features(repaired)
        if start % 5120 == 0:
            print("repair features", start, "/", len(X),
                  {tag: state["coverage"]["changed_images"] for tag, state in prepared.items()}, flush=True)

    payload = dict(schema_version=1, n=len(y), stage="train-only matched six-fold endpoint-repair development",
                   official_test_opened=False, adoption_rule=ADOPTION_RULE,
                   configs={tag: asdict(config) for tag, config in EXPERIMENT_CONFIGS.items()},
                   baselines=baselines, focus_cells=[list(cell) for cell in focus], results=[],
                   coverage={}, source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                              for path in (Path(__file__), Path(__file__).with_name("endpoint_repair.py"))})
    for tag, state in prepared.items():
        coverage = state["coverage"]
        for key, column in (("G", 10), ("Q", 11)):
            coverage[key + "_measurable_after"] = int(np.count_nonzero(state["old"]["0.2"][:, column]))
        payload["coverage"][tag] = coverage
        feature_file = destination / (tag + "_features.npz")
        np.savez_compressed(feature_file, cut_02=state["old"]["0.2"], cut_035=state["old"]["0.35"], new=state["new"])
        examples = state["examples"]
        np.savez_compressed(destination / (tag + "_examples.npz"), indices=np.asarray([row[0] for row in examples]),
                            before=np.asarray([row[1] for row in examples]), after=np.asarray([row[2] for row in examples]))
        v2_matrices = [state["old"][chosen[index]] for index in range(6)]
        geometry_only = []
        for index in range(6):
            values = original[chosen[index]].copy()
            values[:, 10:] = v2_matrices[index][:, 10:]
            geometry_only.append(values)
        repaired_core = np.concatenate((state["old"]["0.2"], state["new"]), axis=1)[:, core_columns]
        for variant, matrices, names, cards, edges, baseline_tag, baseline_prediction in (
            ("V2_full", v2_matrices, features.FEATURE_NAMES, features.FEATURE_CARDINALITIES,
             explore.EDGES, "V2", original_v2_prediction),
            ("V2_geometry_only", geometry_only, features.FEATURE_NAMES, features.FEATURE_CARDINALITIES,
             explore.EDGES, "V2", original_v2_prediction),
            ("shape_core_full", [repaired_core] * 6, model.FEATURE_NAMES, model.FEATURE_CARDINALITIES,
             model.FEATURE_EDGES, "shape_core", original_core_prediction),
        ):
            prediction, summary, fold_scores = evaluate(matrices, y, folds, names, cards, edges)
            baseline = baselines[baseline_tag]
            comparison = compare_result(y, prediction, baseline_prediction, summary, baseline["metrics"],
                                        fold_scores, baseline["fold_accuracy"], focus, coverage)
            name = tag + "__" + variant
            prediction_file = destination / (name + ".npz")
            np.savez_compressed(prediction_file, y_true=y, y_pred=prediction, indices=np.arange(len(y)))
            row = dict(name=name, config=tag, model=variant, baseline=baseline_tag,
                       features=list(names), edges=[list(edge) for edge in edges], metrics=summary,
                       fold_accuracy=fold_scores, comparison=comparison, predictions=prediction_file.name,
                       predictions_sha256=hashlib.sha256(prediction_file.read_bytes()).hexdigest())
            payload["results"].append(row)
            print(name, f"accuracy={100 * summary['accuracy']:.4f}%",
                  f"delta={comparison['metric_delta_pp']['accuracy']:+.4f}pp",
                  "eligible=" + str(comparison["adoption_eligible"]), flush=True)
        (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    eligible = [row for row in payload["results"] if row["model"] == "shape_core_full" and row["comparison"]["adoption_eligible"]]
    payload["adoption"] = dict(eligible=bool(eligible), selected=max(eligible, key=lambda row: row["metrics"]["accuracy"])["name"] if eligible else None,
                               status="eligible_for_integration" if eligible else "retain_as_additional_experiment")
    payload["elapsed_seconds"] = time.perf_counter() - started
    (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ADOPTION", payload["adoption"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "initial", "refined", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.development, args.initial, args.refined, args.output)
