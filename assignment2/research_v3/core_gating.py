"""Predeclared train-only CPT-sharing gates for the fixed 12-feature candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import dataset_roles
from assignment2.research_v2.evaluation import metrics
from assignment2.research_v3 import explore, model as candidate


FEATURES = candidate.FEATURE_NAMES
CARDS = candidate.FEATURE_CARDINALITIES
PRIMARY_EDGES = (("BU", "BL"), ("H", "Ru"))
DESIGNS = (
    dict(name="primary_original", edges=PRIMARY_EDGES, children=("Ru", "BL"),
         interpretation="原始候选DAG；门控消融与同DAG对照配对"),
    dict(name="secondary_direction", edges=(("H", "DU"), ("H", "DL")), children=("DU", "DL"),
         interpretation="替代依赖边；门控效果相对本结构的ungated对照"),
    dict(name="secondary_concavity", edges=(("H", "BU"), ("H", "BL")), children=("BU", "BL"),
         interpretation="替代依赖边；门控效果相对本结构的ungated对照"),
)
PARENT_STATE_EXPLANATIONS = {
    "H": {0: "无孔", 1: "单孔偏上", 2: "单孔居中", 3: "单孔偏下", 4: "至少两孔"},
    "BU": {0: "上部无明显开口", 1: "上部开口", 2: "右侧开口", 3: "下部开口", 4: "左侧开口"},
}


def _parent_config(name, first, second, label):
    return {"name": name, "off_parent_states": {first: list(label[0]), second: list(label[1])},
            "description_zh": label[2]}


def predeclared_configs():
    """Return the fixed 38 DAG/gate configurations, independent of scores."""
    result = []
    for design in DESIGNS:
        dname = design["name"]
        c1, c2 = design["children"]
        child_parents = {child: parent for parent, child in design["edges"]}
        p1 = child_parents[c1]
        p2 = child_parents[c2]
        rows = [{"name": "ungated", "off_parent_states": {}, "description_zh": "同一DAG，不共享任何条件CPT"}]
        if dname == "primary_original":
            for child, parent in ((c1, p1), (c2, p2)):
                for state in range(5):
                    rows.append({"name": f"{child}_off_{state}", "off_parent_states": {child: [state]},
                                 "description_zh": f"仅在{parent}={state}时共享类别条件CPT"})
            rows.extend((
                {"name": f"{c1}_off_1_4", "off_parent_states": {c1: [1, 2, 3, 4]}, "description_zh": "仅在父状态1至4关闭"},
                {"name": f"{c2}_off_1_4", "off_parent_states": {c2: [1, 2, 3, 4]}, "description_zh": "仅在父状态1至4关闭"},
            ))
            for s1 in ((0,), (1, 2, 3, 4)):
                for s2 in ((0,), (1, 2, 3, 4)):
                    rows.append({"name": f"both_{c1}_{'_'.join(map(str,s1))}_{c2}_{'_'.join(map(str,s2))}",
                                 "off_parent_states": {c1: list(s1), c2: list(s2)},
                                 "description_zh": f"{c1}父状态{s1}及{c2}父状态{s2}关闭"})
            rows.append({"name": "both_all_parent_states_off", "off_parent_states": {c1: list(range(5)), c2: list(range(5))},
                         "description_zh": "两个额外父特征的全部状态均关闭类别区分力"})
            assert len(rows) == 18
        else:
            # Two single-child status families, their four paired combinations, and a complete removal control.
            for child in (c1, c2):
                for states, suffix in (((0,), "0"), ((1, 2, 3, 4), "1_4")):
                    rows.append({"name": f"{child}_off_{suffix}", "off_parent_states": {child: list(states)},
                                 "description_zh": f"仅在父状态{suffix}时共享类别条件CPT"})
            for s1, t1 in (((0,), "0"), ((1, 2, 3, 4), "1_4")):
                for s2, t2 in (((0,), "0"), ((1, 2, 3, 4), "1_4")):
                    rows.append({"name": f"both_{c1}_{t1}_{c2}_{t2}", "off_parent_states": {c1: list(s1), c2: list(s2)},
                                 "description_zh": f"{c1}父状态{t1}与{c2}父状态{t2}关闭"})
            rows.append({"name": "both_all_parent_states_off", "off_parent_states": {c1: list(range(5)), c2: list(range(5))},
                         "description_zh": "两个额外父特征的全部状态均关闭类别区分力"})
            assert len(rows) == 10
        for row in rows:
            parent_by_child = {child: parent for parent, child in design["edges"]}
            semantic = []
            for child_name, states in row["off_parent_states"].items():
                parent_name = parent_by_child[child_name]
                meanings = [PARENT_STATE_EXPLANATIONS.get(parent_name, {}).get(s, f"状态{s}") for s in states]
                semantic.append(f"{child_name}在{parent_name}=" + "、".join(f"{s}（{m}）" for s, m in zip(states, meanings)) + "时关闭")
            if semantic:
                row["description_zh"] += "；" + "；".join(semantic)
            result.append({**row, "group": dname, "edges": [list(edge) for edge in design["edges"]],
                           "features": list(FEATURES), "interpretation": design["interpretation"]})
    assert len(result) == 38
    return result


def apply_shared_contexts(fitted, off_parent_states):
    """Modify a fitted CPT model in place by pooled Laplace-1 row sharing."""
    if not getattr(fitted, "_is_fitted", False):
        raise ValueError("model must be fitted before applying gates")
    updated_prob = [a.copy() for a in fitted.cpt_probabilities_]
    updated_log = [a.copy() for a in fitted.cpt_log_probabilities_]
    contexts = []
    reduction = 0
    for child_name, states in off_parent_states.items():
        if child_name not in FEATURES:
            raise ValueError(f"unknown child feature: {child_name}")
        child = FEATURES.index(child_name)
        parent = fitted.parent_map[child]
        if parent is None:
            raise ValueError(f"{child_name} has no extra parent")
        normalized = sorted(set(int(s) for s in states))
        if not normalized or any(s < 0 or s >= fitted.cardinalities[parent] for s in normalized):
            raise ValueError(f"invalid parent states for {child_name}")
        card = fitted.cardinalities[child]
        for state in normalized:
            pooled = fitted.cpt_counts_[child][:, state, :].sum(axis=0).astype(float) + 1.0
            row = pooled / pooled.sum()
            updated_prob[child][:, state, :] = row[None, :]
            updated_log[child][:, state, :] = np.log(row)[None, :]
            contexts.append({"child": child_name, "parent": FEATURES[parent], "parent_state": state,
                             "probabilities": row.tolist(), "pooled_count": int(pooled.sum() - card),
                             "description_zh": PARENT_STATE_EXPLANATIONS.get(FEATURES[parent], {}).get(state, f"父状态{state}")})
            reduction += 9 * (card - 1)
    fitted.cpt_probabilities_ = tuple(updated_prob)
    fitted.cpt_log_probabilities_ = tuple(updated_log)
    fitted.shared_contexts_ = tuple(contexts)
    fitted.free_parameter_count_shared_ = fitted.cpt_free_parameter_count_ - reduction
    return fitted


def _load_matrix(root, development, initial):
    with np.load(development / "data/features.npz", allow_pickle=False) as z:
        old = z["0.2"].copy()
    with np.load(initial / "new_features.npz", allow_pickle=False) as z:
        new = z["features"].copy()
    names = explore.FEATURE_NAMES + explore.NEW_NAMES
    return np.concatenate((old, new), axis=1)[:, [names.index(name) for name in FEATURES]]


def _probability_metrics(y, probabilities):
    clipped = np.clip(probabilities, 1e-15, 1.0)
    onehot = np.eye(10)[y]
    return {"log_loss": float(-np.log(clipped[np.arange(len(y)), y]).mean()),
            "brier_score": float(np.square(probabilities - onehot).sum(axis=1).mean())}


def _paired(base, pred, y):
    corrected = int(np.sum((base != y) & (pred == y)))
    regressed = int(np.sum((base == y) & (pred != y)))
    return {"corrected": corrected, "regressed": regressed, "net_corrected": corrected - regressed,
            "mcnemar_exact_binomial_p": float(binomtest(min(corrected, regressed), corrected + regressed, .5).pvalue)
            if corrected + regressed else 1.0}


def run(root, development, initial, refined, output):
    root, development, initial, refined, output = map(lambda p: p.resolve(), (root, development, initial, refined, output))
    output.relative_to((root / "assignment2/runs").resolve())
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    _, y = dataset_roles.load_mnist_training_data(root / "assignment2-data/mnist")
    matrix = _load_matrix(root, development, initial)
    all_indices = np.arange(len(y))
    with np.load(development / "split.npz", allow_pickle=False) as z:
        folds = tuple(z[str(i)].copy() for i in range(6))
    joined = np.concatenate(folds)
    if len(y) != 60000 or not np.array_equal(np.sort(joined), np.arange(len(y))):
        raise ValueError("six folds must partition all 60000 training rows exactly once")
    if matrix.shape != (len(y), 12):
        raise ValueError("cached feature matrix must be aligned 60000x12")
    feature_sha = hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
    refined_summary = json.loads((refined / "summary.json").read_text(encoding="utf-8"))
    best = next(item for item in refined_summary["results"] if item["name"] == "shape_core_H_Ru")
    with np.load(refined / best["predictions"], allow_pickle=False) as z:
        if not np.array_equal(z["y_true"], y) or not np.array_equal(z["indices"], np.arange(len(y))):
            raise ValueError("refined candidate baseline label/index mismatch")
        original_baseline = z["y_pred"].copy()
    if hashlib.sha256((refined / best["predictions"]).read_bytes()).hexdigest() != best["predictions_sha256"]:
        raise ValueError("refined candidate prediction archive hash mismatch")
    reproduced = np.empty(len(y), dtype=np.uint8)
    original_parents = explore.parent_map(FEATURES, PRIMARY_EDGES)
    for valid in folds:
        train = np.setdiff1d(all_indices, valid, assume_unique=False)
        base = _DiscreteCPTModel(CARDS, original_parents, alpha=1).fit(matrix[train], y[train])
        reproduced[valid] = np.argmax(base.score(matrix[valid]), axis=1)
    if not np.array_equal(reproduced, original_baseline):
        raise ValueError("primary ungated six-fold prediction does not exactly reproduce saved candidate")
    records = []
    for cfg in predeclared_configs():
        edges = tuple(tuple(e) for e in cfg["edges"])
        parents = explore.parent_map(FEATURES, edges)
        pred = np.empty(len(y), dtype=np.uint8)
        proba = np.empty((len(y), 10), dtype=np.float64)
        fold_acc = []
        activation = {child: np.zeros(5, dtype=np.int64) for child in cfg["off_parent_states"]}
        for valid in folds:
            train = np.setdiff1d(all_indices, valid, assume_unique=False)
            fitted = _DiscreteCPTModel(CARDS, parents, alpha=1).fit(matrix[train], y[train])
            apply_shared_contexts(fitted, cfg["off_parent_states"])
            scores = fitted.score(matrix[valid])
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores); probs /= probs.sum(axis=1, keepdims=True)
            pred[valid] = np.argmax(probs, axis=1); proba[valid] = probs
            fold_acc.append(float(np.mean(pred[valid] == y[valid])))
            for child in activation:
                parent = parents[FEATURES.index(child)]
                activation[child] += np.bincount(matrix[valid, parent], minlength=5)
        summary = metrics(y, pred)
        archive = output / f"{cfg['group']}__{cfg['name']}.npz"
        np.savez_compressed(archive, y_true=y, y_pred=pred, indices=all_indices, probabilities=proba)
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        within = next((r for r in records if r["group"] == cfg["group"] and r["name"] == "ungated"), None)
        paired = _paired(within["_pred"], pred, y) if within else None
        offdiag = []
        if within:
            base_cm = np.asarray(within["metrics"]["confusion_matrix"])
            cm = np.asarray(summary["confusion_matrix"])
            changes = cm - base_cm
            cells = [(int(changes[i, j]), i, j) for i in range(10) for j in range(10) if i != j and changes[i, j] != 0]
            offdiag = {"reduced": [{"true": i, "predicted": j, "count": -v} for v, i, j in sorted((x for x in cells if x[0] < 0))[:6]],
                       "increased": [{"true": i, "predicted": j, "count": v} for v, i, j in sorted((x for x in cells if x[0] > 0), reverse=True)[:6]]}
        activation_rates = {}
        for child, counts in activation.items():
            off = set(cfg["off_parent_states"][child])
            total = int(counts.sum())
            activation_rates[child] = {"state_counts": counts.tolist(),
                                       "closed_samples": int(sum(counts[s] for s in off)),
                                       "closed_rate": float(sum(counts[s] for s in off) / total) if total else 0.0,
                                       "active_samples": int(total - sum(counts[s] for s in off)),
                                       "active_rate": float((total - sum(counts[s] for s in off)) / total) if total else 0.0}
        # Parameter count is exact from the graph formula and the declared sharing rules.
        base_free = 9 + sum(10 * (1 if p is None else CARDS[p]) * (card - 1)
                            for card, p in zip(CARDS, parents))
        shared_free = base_free - sum(9 * (CARDS[FEATURES.index(child)] - 1) * len(states)
                                      for child, states in cfg["off_parent_states"].items())
        record = {**cfg, "metrics": summary, **_probability_metrics(y, proba), "fold_accuracy": fold_acc,
                  "delta_pp_vs_group_ungated": 100 * (summary["accuracy"] - within["metrics"]["accuracy"]) if within else 0.0,
                  "paired_vs_group_ungated": paired, "delta_pp_vs_original_candidate": 100 * (summary["accuracy"] - float(np.mean(original_baseline == y))),
                  "activation_parent_state_counts": {k: v.tolist() for k, v in activation.items()},
                  "activation_closed_rates": activation_rates,
                  "offdiagonal_changes_vs_group_ungated": offdiag, "predictions": archive.name, "predictions_sha256": sha,
                  "free_parameter_count_ungated": base_free, "free_parameter_count_shared": shared_free}
        records.append({**record, "_pred": pred})
        print(cfg["group"], cfg["name"], f"{summary['accuracy']:.6f}", flush=True)
    for record in records:
        record.pop("_pred")
    payload = {"schema_version": 1, "n": len(y), "stage": "exploratory train-only six-fold development",
               "official_test_opened": False, "features": list(FEATURES), "feature_matrix_sha256": feature_sha,
               "baseline_original_accuracy": float(np.mean(original_baseline == y)), "configs_predeclared": predeclared_configs(),
               "results": records, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (development / "split.npz", development / "data/features.npz", initial / "new_features.npz", refined / "summary.json")},
               "elapsed_seconds": time.perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "development", "initial", "refined", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
