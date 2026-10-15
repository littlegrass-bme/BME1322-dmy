"""Same-feature NB control and exact candidate reproduction, train data only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import dataset_roles
from assignment2.research_v2.evaluation import metrics
from assignment2.research_v3 import model, explore


def run(root, development, initial, refined):
    root, development, initial, refined = map(lambda path: path.resolve(), (root, development, initial, refined))
    _, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    with np.load(development / "split.npz", allow_pickle=False) as data:
        folds = tuple(data[str(i)].copy() for i in range(6))
    with np.load(development / "data/features.npz", allow_pickle=False) as data:
        old = data["0.2"].copy()
    with np.load(initial / "new_features.npz", allow_pickle=False) as data:
        new = data["features"].copy()
    names = explore.FEATURE_NAMES + explore.NEW_NAMES
    values = np.concatenate((old, new), axis=1)[:, [names.index(name) for name in model.FEATURE_NAMES]]
    refined_summary = json.loads((refined / "summary.json").read_text(encoding="utf-8"))
    best = next(item for item in refined_summary["results"] if item["name"] == "shape_core_H_Ru")
    with np.load(refined / best["predictions"], allow_pickle=False) as data:
        if not np.array_equal(data["y_true"], y):
            raise ValueError("saved labels do not align with training data")
        saved = data["y_pred"].copy()
    results = {}
    for architecture, parents in (("NB", (None,) * 12), ("BN", model.CandidateBayesNetClassifier().feature_parent_map_)):
        prediction = np.empty(len(y), dtype=np.uint8)
        per_fold = []
        for validation in folds:
            train = np.setdiff1d(np.arange(len(y)), validation)
            classifier = _DiscreteCPTModel(model.FEATURE_CARDINALITIES, parents, alpha=1).fit(values[train], y[train])
            prediction[validation] = np.argmax(classifier.score(values[validation]), axis=1)
            per_fold.append(float(np.mean(prediction[validation] == y[validation])))
        if architecture == "BN" and not np.array_equal(prediction, saved):
            raise ValueError("public candidate feature order must reproduce all saved predictions")
        archive = refined / ("control_" + architecture + ".npz")
        np.savez_compressed(archive, y_true=y, y_pred=prediction, indices=np.arange(len(y)))
        results[architecture] = dict(metrics=metrics(y, prediction), fold_accuracy=per_fold,
                                     predictions=archive.name, predictions_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        print(architecture, results[architecture]["metrics"]["accuracy"], flush=True)
    payload = dict(n=len(y), stage="train-only same-feature structure control", official_test_opened=False,
                   features=list(model.FEATURE_NAMES), exact_bn_prediction_match=True, results=results,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (refined / "controls.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.development, args.initial, args.refined)
