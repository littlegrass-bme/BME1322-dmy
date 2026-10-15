"""Factor-level explanations for the current joint-gated UI model."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import model as ui_model


FEATURE_LABELS = ui_model.FEATURE_LABELS


def _conditional_log_probability(
    fitted: Any, feature_index: int, class_id: int, states: np.ndarray
) -> float:
    parent = fitted.feature_parent_map_[feature_index]
    cpt = np.asarray(fitted.cpt_log_probabilities_[feature_index], dtype=np.float64)
    state = int(states[feature_index])
    if parent is None:
        if cpt.ndim != 2:
            raise ValueError("模型条件概率表结构无效")
        value = cpt[class_id, state]
    else:
        parent_index = int(parent)
        if not 0 <= parent_index < states.size or cpt.ndim != 3:
            raise ValueError("模型特征关系结构无效")
        value = cpt[class_id, int(states[parent_index]), state]
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("模型条件概率包含非有限值")
    return result


def explain_prediction(model: Any, feature_states: object) -> dict[str, Any]:
    """Explain the current model's top-two score difference by CPT factor."""

    names = tuple(getattr(model, "feature_names_", ()))
    cards = tuple(
        getattr(model, "feature_cardinalities_", getattr(model, "feature_cards_", ()))
    )
    if names != tuple(ui_model.FEATURE_NAMES) or cards != tuple(ui_model.FEATURE_CARDS):
        raise ValueError("模型特征定义与当前界面版本不一致")
    parents = tuple(getattr(model, "feature_parent_map_", ()))
    if len(parents) != len(names):
        raise ValueError("模型特征关系结构无效")

    values = np.asarray(feature_states)
    if values.shape != (len(names),) or values.dtype.kind not in "iu":
        raise ValueError("识别特征必须是 12 项整数状态")
    values = values.astype(np.int64, copy=False)
    if any(int(value) < 0 or int(value) >= cards[i] for i, value in enumerate(values)):
        raise ValueError("识别特征状态超出范围")

    row = values.reshape(1, -1)
    scores = np.asarray(model.joint_log_likelihood(row), dtype=np.float64)
    probabilities = np.asarray(model.predict_proba(row), dtype=np.float64)
    priors = np.asarray(model.class_log_prior_, dtype=np.float64)
    if scores.shape != (1, 10) or not np.all(np.isfinite(scores)):
        raise ValueError("模型联合分数无效")
    if probabilities.shape != (1, 10) or not np.all(np.isfinite(probabilities)):
        raise ValueError("模型概率无效")
    if (
        np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
        or not np.isclose(float(probabilities[0].sum()), 1.0, rtol=0.0, atol=1e-10)
    ):
        raise ValueError("模型概率未归一化")
    if priors.shape != (10,) or not np.all(np.isfinite(priors)):
        raise ValueError("模型类别先验无效")

    order = np.argsort(-scores[0], kind="stable")
    preferred, runner_up = int(order[0]), int(order[1])
    if int(np.argmax(probabilities[0])) != preferred:
        raise ValueError("模型概率与联合分数排序不一致")

    enabled = np.asarray(ui_model.gate_enabled(values), dtype=bool)
    if enabled.shape != (len(names),):
        raise ValueError("模型门控状态结构无效")
    prior_difference = float(priors[preferred] - priors[runner_up])
    if not np.isfinite(prior_difference):
        raise ValueError("模型类别先验差无效")

    rows = []
    feature_sum = 0.0
    for index, state_value in enumerate(values):
        state = int(state_value)
        labels = ui_model.FEATURE_STATES[index]
        if not 0 <= state < len(labels):
            raise ValueError("特征状态缺少对应的中文说明")
        delta = _conditional_log_probability(model, index, preferred, values)
        delta -= _conditional_log_probability(model, index, runner_up, values)
        if not np.isfinite(delta):
            raise ValueError("特征贡献包含非有限值")
        if not enabled[index] and not np.isclose(delta, 0.0, rtol=0.0, atol=1e-12):
            raise ValueError("停用特征仍有类别分差，模型门控无效")
        feature_sum += delta
        rows.append(
            {
                "code": names[index],
                "name": ui_model.FEATURE_LABELS[index],
                "state": state,
                "state_label": str(labels[state]),
                "enabled": bool(enabled[index]),
                "log_difference": float(delta),
                "direction": (
                    "disabled" if not enabled[index]
                    else "preferred" if delta > 1e-12
                    else "runner_up" if delta < -1e-12
                    else "neutral"
                ),
            }
        )

    margin = float(scores[0, preferred] - scores[0, runner_up])
    if not np.isfinite(margin) or not np.isclose(
        prior_difference + feature_sum, margin, rtol=1e-10, atol=1e-10
    ):
        raise ValueError("特征与先验分差未能复原模型联合分差")

    posterior = probabilities[0].copy()
    return {
        "top1": preferred,
        "top2": runner_up,
        "probabilities": posterior,
        "top1_probability": float(posterior[preferred]),
        "top2_probability": float(posterior[runner_up]),
        "margin": margin,
        "prior_difference": prior_difference,
        "feature_difference_sum": float(feature_sum),
        "features": tuple(rows),
    }


__all__ = ("FEATURE_LABELS", "explain_prediction")
