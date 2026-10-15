"""Matched train-only deletion and replacement experiments; never opens test IDX.

Every candidate uses the same six saved train folds, N1 preprocessing, alpha=1,
and one global model. The frozen V2 implementation and final lock are untouched.
The candidate definitions are fixed before scoring; selecting among their OOF
results is exploratory development, not an independent acceptance evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import analysis, dataset_roles
from assignment2.research_v2.preprocessing import transform_images
from assignment2.research_v2.features import FEATURE_NAMES, FEATURE_CARDINALITIES
from assignment2.research_v2.evaluation import metrics

NEW_NAMES = ("BU", "BL", "DU", "DL", "BX", "MX", "LR", "TB")
NEW_DESCRIPTIONS = {
    "BU": "上半区背景凹口的主开口方向；0 无明显凹口，1上/2右/3下/4左",
    "BL": "下半区背景凹口的主开口方向；0 无明显凹口，1上/2右/3下/4左",
    "DU": "上半区按边缘强度投票的笔画主轴方向；0不明确，1横/2右下斜/3竖/4右上斜",
    "DL": "下半区按边缘强度投票的笔画主轴方向；0不明确，1横/2右下斜/3竖/4右上斜",
    "BX": "上下半区灰度质心的横向差/外框宽度；切点 −0.20/−0.07/0.07/0.20",
    "MX": "灰度二阶矩的标准化横纵相关量；切点 −0.45/−0.15/0.15/0.45",
    "LR": "左开口与右开口凹区面积差/外框面积；切点 −0.06/−0.015/0.015/0.06",
    "TB": "上开口与下开口凹区面积差/外框面积；切点 −0.06/−0.015/0.015/0.06",
}
EDGES = (("C", "E"), ("H", "J"))


def candidate_features(images: np.ndarray) -> np.ndarray:
    """Eight label-free, five-state descriptors of normalized grayscale images.

Concavity is background with foreground in exactly three cardinal ray
directions. A closed hole has all four and therefore is not an open bay.
Masks only measure features; they never fill holes or alter model inputs.
"""
    values = np.asarray(images)
    if values.ndim == 2 and values.shape[1] == 784:
        values = values.reshape(-1, 28, 28)
    if values.ndim != 3 or values.shape[1:] != (28, 28):
        raise ValueError("normalized images must have shape (n,28,28) or (n,784)")
    result = np.zeros((len(values), len(NEW_NAMES)), dtype=np.uint8)
    for index, image in enumerate(values):
        mask = image > 64
        points = np.argwhere(mask)
        if len(points) == 0:
            continue
        y0, x0 = points.min(axis=0)
        y1, x1 = points.max(axis=0) + 1
        foreground = mask[y0:y1, x0:x1]
        gray = image[y0:y1, x0:x1].astype(np.float64) * foreground
        height, width = gray.shape
        north = np.maximum.accumulate(foreground, axis=0)
        south = np.maximum.accumulate(foreground[::-1], axis=0)[::-1]
        west = np.maximum.accumulate(foreground, axis=1)
        east = np.maximum.accumulate(foreground[:, ::-1], axis=1)[:, ::-1]
        rays = np.stack((north, east, south, west))
        bays = (~foreground)[None] & (rays.sum(axis=0) == 3)[None] & ~rays
        upper = np.arange(height) < height / 2
        lower = ~upper
        for column, region in enumerate((upper, lower)):
            counts = bays[:, region].sum(axis=(1, 2))
            if counts.max() >= max(2, 0.01 * int(region.sum()) * width):
                result[index, column] = int(np.argmax(counts)) + 1
        padded = np.pad(gray, 1)
        gx = padded[1:-1, 2:] - padded[1:-1, :-2]
        gy = padded[2:, 1:-1] - padded[:-2, 1:-1]
        magnitude = np.hypot(gx, gy)
        # Edge normal + 90 degrees gives an undirected stroke-axis estimate.
        angle = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
        orientation = ((angle + 22.5) // 45).astype(int) % 4
        for column, region in enumerate((upper, lower), start=2):
            votes = np.bincount(orientation[region].ravel(), weights=magnitude[region].ravel(), minlength=4)
            total = votes.sum()
            if total > 0 and votes.max() / total >= 0.35:
                result[index, column] = int(np.argmax(votes)) + 1
        yy, xx = np.indices(gray.shape, dtype=np.float64)
        total = gray.sum()
        cx, cy = (gray * xx).sum() / total, (gray * yy).sum() / total
        top_mass, bottom_mass = gray[upper].sum(), gray[lower].sum()
        if top_mass > 0 and bottom_mass > 0:
            dx = ((gray[upper] * xx[upper]).sum() / top_mass - (gray[lower] * xx[lower]).sum() / bottom_mass) / width
            result[index, 4] = np.searchsorted((-0.20, -0.07, 0.07, 0.20), dx, side="right")
        dx, dy = xx - cx, yy - cy
        denominator = np.sqrt((gray * dx * dx).sum() * (gray * dy * dy).sum())
        correlation = (gray * dx * dy).sum() / denominator if denominator > 0 else 0.0
        result[index, 5] = np.searchsorted((-0.45, -0.15, 0.15, 0.45), correlation, side="right")
        counts = bays.sum(axis=(1, 2)) / (height * width)
        for column, difference in ((6, counts[3] - counts[1]), (7, counts[0] - counts[2])):
            result[index, column] = np.searchsorted((-0.06, -0.015, 0.015, 0.06), difference, side="right")
    return result


def parent_map(names: tuple[str, ...], edges=EDGES) -> tuple[int | None, ...]:
    parents = {child: names.index(parent) for parent, child in edges if parent in names and child in names}
    return tuple(parents.get(name) for name in names)


def evaluate(names, fold_matrices, labels, folds, cards, *, edges=EDGES):
    prediction = np.empty(len(labels), dtype=np.uint8)
    fold_accuracy = []
    for fold, validation in enumerate(folds):
        training = np.setdiff1d(np.arange(len(labels)), validation)
        columns = [list(FEATURE_NAMES + NEW_NAMES).index(name) for name in names]
        matrix = fold_matrices[fold][:, columns]
        model = _DiscreteCPTModel(tuple(cards[name] for name in names), parent_map(tuple(names), edges), alpha=1.0)
        model.fit(matrix[training], labels[training])
        prediction[validation] = np.argmax(model.score(matrix[validation]), axis=1)
        fold_accuracy.append(float(np.mean(prediction[validation] == labels[validation])))
    return prediction, metrics(labels, prediction), fold_accuracy


def run(root: Path, development: Path, destination: Path):
    root, development, destination = root.resolve(), development.resolve(), destination.resolve()
    destination.relative_to(root / "assignment2/runs")
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    verified = analysis.load_run(development / "results.json", stage="teacher_development", source_root=root / "assignment2/research_v2")
    X, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    y = y.astype(np.int64)
    with np.load(development / "split.npz", allow_pickle=False) as data:
        folds = tuple(data[str(i)].copy() for i in range(6))
    if not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y))):
        raise ValueError("saved folds must partition every training sample once")
    with np.load(development / "data/features.npz", allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ("0.2", "0.35")}
    chosen = {int(item["fold"]): str(item["chosen"]) for item in verified["payload"]["selections"]}
    matrices = [arrays[chosen[i]] for i in range(6)]
    cards = dict(zip(FEATURE_NAMES, FEATURE_CARDINALITIES)) | dict.fromkeys(NEW_NAMES, 5)
    baseline_prediction = np.empty(len(y), dtype=np.uint8)
    for fold, validation in enumerate(folds):
        item = verified["by_key"][(fold, "N1+G+Q", "BN")]
        if not np.array_equal(validation, item["indices"]) or not np.array_equal(y[validation], item["y_true"]):
            raise ValueError("saved predictions, folds and train labels must align")
        baseline_prediction[validation] = item["y_pred"]
    baseline = metrics(y, baseline_prediction)
    reproduced, _, _ = evaluate(FEATURE_NAMES, matrices, y, folds, cards)
    if not np.array_equal(reproduced, baseline_prediction):
        raise ValueError("generic CPT engine must reproduce the frozen baseline predictions exactly")
    records = []

    def score(tag, names, candidate_matrices=matrices, edges=EDGES):
        pred, summary, per_fold = evaluate(tuple(names), candidate_matrices, y, folds, cards, edges=edges)
        archive = destination / (tag + ".npz")
        np.savez_compressed(archive, y_true=y, y_pred=pred, indices=np.arange(len(y)))
        corrected = int(np.sum((baseline_prediction != y) & (pred == y)))
        regressed = int(np.sum((baseline_prediction == y) & (pred != y)))
        record = dict(name=tag, features=list(names), edges=[list(edge) for edge in edges if set(edge).issubset(names)], metrics=summary,
                      fold_accuracy=per_fold, delta_pp=100 * (summary["accuracy"] - baseline["accuracy"]), corrected=corrected, regressed=regressed,
                      predictions=archive.name, predictions_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        records.append(record)
        print(tag, f"accuracy={100 * summary['accuracy']:.4f}%", f"delta={record['delta_pp']:+.4f}pp", flush=True)
        return record

    print("Baseline reproduced exactly", f"accuracy={100 * baseline['accuracy']:.4f}%", flush=True)
    for removed in FEATURE_NAMES:
        score("drop_" + removed, [name for name in FEATURE_NAMES if name != removed])
    deletion = sorted(records, key=lambda item: item["delta_pp"], reverse=True)
    # Replacement shortlist excludes nodes anchoring the two required old edges.
    replaceable = [item["name"][5:] for item in deletion if item["name"][5:] not in {"C", "E", "H", "J"}]
    weak = replaceable[:2]
    chunks = []
    for start in range(0, len(X), 512):
        normalized, _ = transform_images(X[start:start + 512])
        chunks.append(candidate_features(normalized))
        if start % 5120 == 0:
            print("new features", start, "/", len(X), flush=True)
    new = np.concatenate(chunks)
    np.savez_compressed(destination / "new_features.npz", features=new)
    augmented = [np.concatenate((matrix, new), axis=1) for matrix in matrices]
    # Fixed candidate modules, each with <=12 features and both required edges.
    for old in weak:
        for added in NEW_NAMES:
            names = [name for name in FEATURE_NAMES if name != old] + [added]
            score(f"replace_{old}_with_{added}", names, augmented)
    for added in (("BU", "BL"), ("DU", "DL"), ("BX", "MX"), ("LR", "TB")):
        names = [name for name in FEATURE_NAMES if name not in weak] + list(added)
        score("replace_" + "_".join(weak) + "_with_" + "_".join(added), names, augmented)
    # Four manually declared compact designs test larger, coherent replacements.
    for added in (("BU", "BL", "DU", "DL"), ("BU", "BL", "BX", "MX"), ("DU", "DL", "BX", "MX"), ("BU", "BL", "LR", "TB")):
        names = [name for name in FEATURE_NAMES if name not in replaceable[:4]] + list(added)
        score("compact_" + "_".join(added), names, augmented)

    current_cm = np.asarray(baseline["confusion_matrix"])
    attention = []
    variants = {}
    for row in ("N1", "N1+G", "N1+Q", "N1+G+Q"):
        for architecture in ("NB", "BN"):
            truths = np.concatenate([verified["by_key"][(i, row, architecture)]["y_true"] for i in range(6)])
            preds = np.concatenate([verified["by_key"][(i, row, architecture)]["y_pred"] for i in range(6)])
            variants[row + "/" + architecture] = metrics(truths, preds)["confusion_matrix"]
    for true in range(10):
        for pred in range(10):
            if true == pred or current_cm[true, pred] * 10000 / len(y) <= 80:
                continue
            counts = {name: int(matrix[true][pred]) for name, matrix in variants.items()}
            minimum = min(counts.values())
            attention.append(dict(true=true, prediction=pred, count=int(current_cm[true, pred]), per_10000=float(current_cm[true, pred] * 10000 / len(y)),
                                  class_error_rate=float(current_cm[true, pred] / current_cm[true].sum()), variant_counts=counts,
                                  best_variants=[name for name, count in counts.items() if count == minimum], minimum=minimum))
    attention.sort(key=lambda item: item["count"], reverse=True)
    payload = dict(schema_version=1, n=len(y), seed=2026, preprocessing="N1 for every candidate; extraction constants fixed before scoring",
                   stage="exploratory train-only six-fold development", official_test_opened=False,
                   baseline=baseline, baseline_reproduced_exactly=True, replacement_shortlist=weak,
                   candidate_descriptions=NEW_DESCRIPTIONS, attention_cells=attention, historical_variant_confusions=variants,
                   results=records, elapsed_seconds=time.perf_counter() - started,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   interpretation="Removal retrains CPTs; parent removal also changes a dependency. Candidates and winners selected using OOF are not independent acceptance scores.")
    (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    best = max(records, key=lambda item: item["metrics"]["accuracy"])
    print("BEST", best["name"], f"{100 * best['metrics']['accuracy']:.4f}%", "summary", destination / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.development, args.output)


if __name__ == "__main__":
    main()
