"""Exact top-two log-odds decomposition for the frozen ten-feature BN.

Each returned factor is the feature's conditional log-probability difference
between the predicted class and its runner-up. These are local support values
for this observation, not causal effects or global feature importances. The C
and H parent states also affect the E and J conditional factors, respectively.
"""

from __future__ import annotations

import numpy as np

if not __package__:
    from pathlib import Path
    import sys

    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from assignment2.bayes_net import FEATURE_CARDINALITIES, FEATURE_NAMES, FEATURE_PARENT_MAP


_N_CLASSES = 10
_N_FEATURES = 10
_DECOMPOSITION_ATOL = 1e-12


def _as_feature_vector(features: object) -> np.ndarray:
    """Validate one frozen BN feature vector and return an owned uint8 copy."""
    try:
        values = np.asarray(features)
    except (TypeError, ValueError) as exc:
        raise ValueError("features must be a length-10 integer vector") from exc

    if values.shape != (_N_FEATURES,):
        raise ValueError("features must have shape (10,)")
    if values.dtype.kind not in "iu":
        raise ValueError("features must contain integer states")
    for index, cardinality in enumerate(FEATURE_CARDINALITIES):
        if values[index] < 0 or values[index] >= cardinality:
            raise ValueError(
                f"feature {FEATURE_NAMES[index]} must be in the range "
                f"0..{cardinality - 1}"
            )

    return values.astype(np.uint8, copy=True)


def _metadata_tuple(model: object, name: str) -> tuple[object, ...]:
    value = getattr(model, name, None)
    if value is None:
        raise ValueError(f"model is missing required fitted metadata {name}")
    try:
        return tuple(value)
    except TypeError as exc:
        raise ValueError(f"model metadata {name} must be a sequence") from exc


def _validated_cpt_model(model: object) -> tuple[object, np.ndarray, tuple[np.ndarray, ...]]:
    """Check that model exposes the exact fitted public BN/CPT structure."""
    if getattr(model, "_is_fitted", False) is not True:
        raise RuntimeError("model must be a fitted BayesNetClassifier")

    expected_metadata = (
        ("feature_names_", FEATURE_NAMES),
        ("feature_cardinalities_", FEATURE_CARDINALITIES),
        ("feature_parent_map_", FEATURE_PARENT_MAP),
    )
    for name, expected in expected_metadata:
        if _metadata_tuple(model, name) != expected:
            raise ValueError(f"model metadata {name} does not match the frozen BN")

    classes = np.asarray(getattr(model, "classes_", None))
    expected_classes = np.arange(_N_CLASSES, dtype=np.int64)
    if classes.shape != (_N_CLASSES,) or not np.array_equal(classes, expected_classes):
        raise ValueError("model must expose the ten classes in order 0 through 9")

    cpt_model = getattr(model, "cpt_model_", None)
    if cpt_model is None or getattr(cpt_model, "_is_fitted", False) is not True:
        raise RuntimeError("model must contain a fitted CPT engine")
    if tuple(getattr(cpt_model, "cardinalities", ())) != FEATURE_CARDINALITIES:
        raise ValueError("CPT cardinalities do not match the frozen BN")
    if tuple(getattr(cpt_model, "parent_map", ())) != FEATURE_PARENT_MAP:
        raise ValueError("CPT parents do not match the frozen BN")

    cpt_classes = np.asarray(getattr(cpt_model, "classes_", None))
    if cpt_classes.shape != (_N_CLASSES,) or not np.array_equal(
        cpt_classes, expected_classes
    ):
        raise ValueError("CPT engine must expose the ten classes in order 0 through 9")

    try:
        engine_prior = np.asarray(cpt_model.class_log_prior_, dtype=np.float64)
        public_prior = np.asarray(model.class_log_prior_, dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("model must expose fitted class log-prior values") from exc
    if (
        engine_prior.shape != (_N_CLASSES,)
        or public_prior.shape != (_N_CLASSES,)
        or not np.all(np.isfinite(engine_prior))
        or not np.all(np.isfinite(public_prior))
        or not np.array_equal(engine_prior, public_prior)
    ):
        raise ValueError("public and CPT class log-priors must be equal finite vectors")

    raw_tables = getattr(cpt_model, "cpt_log_probabilities_", None)
    if not isinstance(raw_tables, (tuple, list)) or len(raw_tables) != _N_FEATURES:
        raise ValueError("CPT engine must expose ten feature log-probability tables")

    tables: list[np.ndarray] = []
    for index, cardinality in enumerate(FEATURE_CARDINALITIES):
        parent = FEATURE_PARENT_MAP[index]
        expected_shape = (
            (_N_CLASSES, cardinality)
            if parent is None
            else (_N_CLASSES, FEATURE_CARDINALITIES[parent], cardinality)
        )
        try:
            table = np.asarray(raw_tables[index], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"CPT table for {FEATURE_NAMES[index]} is not numeric") from exc
        if table.shape != expected_shape or not np.all(np.isfinite(table)):
            raise ValueError(
                f"CPT table for {FEATURE_NAMES[index]} must have finite shape "
                f"{expected_shape}"
            )
        tables.append(table)

    score = getattr(cpt_model, "score", None)
    if not callable(score):
        raise ValueError("CPT engine must expose score(features)")
    return cpt_model, engine_prior, tuple(tables)


def explain_bn_features(model: object, features: object) -> dict[str, object]:
    """Explain one observation as exact top-class versus runner-up log odds.

    ``factor_contributions[j]`` is
    ``log P(F_j | top1, parents) - log P(F_j | top2, parents)`` for the
    feature state and parent context in ``features``. The prior contribution
    plus all ten factors equals the top1-minus-top2 joint log-score margin.
    This is an observation-specific factorization, not a causal explanation or
    a global feature-importance measure.

    Args:
        model: A fitted :class:`BayesNetClassifier` with the frozen CPT graph.
        features: One integer-valued vector in the fixed A,V,L,K,Ru,Rl,H,C,E,J
            order, with each state below its frozen cardinality.

    Returns:
        A dictionary containing the top two classes, prior and per-feature
        log-odds contributions, score/decomposition totals, parent states, an
        owned uint8 feature copy, and the feature-name tuple.
    """
    feature_states = _as_feature_vector(features)
    cpt_model, class_log_prior, cpt_log_probabilities = _validated_cpt_model(model)

    scores = np.asarray(cpt_model.score(feature_states[None, :]), dtype=np.float64)
    if scores.shape != (1, _N_CLASSES) or not np.all(np.isfinite(scores)):
        raise ValueError("CPT score must return one finite score for each of ten classes")

    # Stable sorting preserves ascending class order for exact score ties.
    class_order = np.argsort(-scores[0], kind="stable")
    top1 = int(class_order[0])
    top2 = int(class_order[1])
    prior_contribution = float(class_log_prior[top1] - class_log_prior[top2])

    factors = np.empty((_N_FEATURES,), dtype=np.float64)
    for index, parent in enumerate(FEATURE_PARENT_MAP):
        state = int(feature_states[index])
        table = cpt_log_probabilities[index]
        if parent is None:
            top1_log_probability = table[top1, state]
            top2_log_probability = table[top2, state]
        else:
            parent_state = int(feature_states[parent])
            top1_log_probability = table[top1, parent_state, state]
            top2_log_probability = table[top2, parent_state, state]
        factors[index] = top1_log_probability - top2_log_probability

    score_margin = float(scores[0, top1] - scores[0, top2])
    decomposition_sum = float(prior_contribution + np.sum(factors, dtype=np.float64))
    if not np.isclose(
        decomposition_sum, score_margin, rtol=0.0, atol=_DECOMPOSITION_ATOL
    ):
        raise ValueError("CPT factor decomposition does not match the joint score margin")

    parent_states = tuple(
        None if parent is None else int(feature_states[parent])
        for parent in FEATURE_PARENT_MAP
    )
    return {
        "top1": top1,
        "top2": top2,
        "prior_contribution": prior_contribution,
        "factor_contributions": factors,
        "score_margin": score_margin,
        "decomposition_sum": decomposition_sum,
        "parent_states": parent_states,
        "features": feature_states.copy(),
        "names": FEATURE_NAMES,
    }
