"""Final course BN adapter using the frozen N1 + G + Q feature pipeline.

The public input remains raw, flattened 28x28 grayscale pixels. This module
loads the isolated V2 preprocessing, feature, and categorical-model sources by
absolute path so it also works when ``bayes_net.py`` is loaded directly from a
different working directory.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


MODEL_VERSION = "assignment2-integrated-n1-gq-ce-hj-v1"
FEATURE_NAMES = ("A", "V", "L", "K", "Ru", "Rl", "H", "C", "E", "J", "G", "Q")
FEATURE_CARDINALITIES = (4, 4, 4, 4, 4, 4, 5, 4, 5, 4, 5, 5)
CAP_RATIO_CUT = 0.20
ALPHA = 1.0
EXPECTED_FEATURE_EDGES = (("C", "E"), ("H", "J"))
FEATURE_BATCH_SIZE = 256


def _load_module(module_name: str, path: Path):
    resolved = path.resolve()
    cached = sys.modules.get(module_name)
    if cached is not None and Path(getattr(cached, "__file__", "")).resolve() == resolved:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load final-model dependency at {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_components():
    research_dir = Path(__file__).resolve().parent / "research_v2"
    preprocessing = _load_module(
        "_assignment2_final_preprocessing", research_dir / "preprocessing.py"
    )
    features = _load_module("_assignment2_final_features", research_dir / "features.py")
    models = _load_module("_assignment2_final_models", research_dir / "models.py")
    if tuple(features.FEATURE_NAMES) != FEATURE_NAMES:
        raise RuntimeError("final feature names differ from the locked twelve-feature schema")
    if tuple(features.FEATURE_CARDINALITIES) != FEATURE_CARDINALITIES:
        raise RuntimeError("final feature cardinalities differ from the locked schema")
    if tuple(models.BASE_FEATURE_EDGES) != EXPECTED_FEATURE_EDGES:
        raise RuntimeError("final BN feature edges differ from C→E and H→J")
    if tuple(models.OPTIONAL_FEATURE_EDGES) != (("G", "Q"),):
        raise RuntimeError("the optional G→Q ablation edge differs from the locked schema")
    return preprocessing, features, models


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)) or not np.isscalar(alpha):
        raise ValueError("the integrated final model fixes alpha at 1.0")
    try:
        value = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("the integrated final model fixes alpha at 1.0") from exc
    if not math.isfinite(value) or value != ALPHA:
        raise ValueError("the integrated final model fixes alpha at 1.0")
    return ALPHA


class IntegratedBayesNetClassifier:
    """Course-facing raw-pixel BN for the fixed N1+G+Q, C→E/H→J model."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = _validate_alpha(alpha)
        self._preprocessing, self._features, self._models = _load_components()
        self.transform_config_ = self._preprocessing.TransformConfig(
            polarity="white_ink"
        )
        self.geometry_config_ = self._features.GeometryConfig(
            cap_ratio_cut=CAP_RATIO_CUT
        )
        self._categorical_model = self._models.SmallBN(
            feature_names=FEATURE_NAMES,
            cardinalities=FEATURE_CARDINALITIES,
            alpha=self.alpha,
            include_gq_edge=False,
        )
        self.model_version_ = MODEL_VERSION

    def __getattr__(self, name: str):
        core = self.__dict__.get("_categorical_model")
        if core is not None and hasattr(core, name):
            return getattr(core, name)
        raise AttributeError(name)

    def transform_features(self, X: object, *, return_diagnostics: bool = False):
        """Return the fixed 12 states for raw ``(n, 784)`` white-ink pixels.

        With diagnostics enabled, returns ``(states, details)`` where details
        separates normalization from G/Q geometry measurements.
        """

        try:
            values = np.asarray(X)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a numeric matrix with shape (n, 784)") from exc
        if values.ndim != 2 or values.shape[1] != 784:
            raise ValueError(f"X must have shape (n, 784), got {values.shape}")
        if values.shape[0] == 0:
            normalized, normalization_diagnostics = self._preprocessing.transform_images(
                values, config=self.transform_config_
            )
            extracted = self._features.extract_features(
                normalized,
                config=self.geometry_config_,
                return_diagnostics=return_diagnostics,
            )
            if return_diagnostics:
                states, geometry_diagnostics = extracted
                return states, {
                    "normalization": tuple(normalization_diagnostics),
                    "geometry": tuple(geometry_diagnostics),
                }
            return extracted

        state_batches: list[np.ndarray] = []
        normalization_records: list[dict[str, Any]] = []
        geometry_records: list[dict[str, Any]] = []
        for start in range(0, values.shape[0], FEATURE_BATCH_SIZE):
            normalized, normalization_diagnostics = self._preprocessing.transform_images(
                values[start : start + FEATURE_BATCH_SIZE],
                config=self.transform_config_,
            )
            extracted = self._features.extract_features(
                normalized,
                config=self.geometry_config_,
                return_diagnostics=return_diagnostics,
            )
            if return_diagnostics:
                states, geometry_diagnostics = extracted
                normalization_records.extend(normalization_diagnostics)
                geometry_records.extend(geometry_diagnostics)
            else:
                states = extracted
            state_batches.append(states)
        states = np.concatenate(state_batches, axis=0)
        if return_diagnostics:
            return states, {
                "normalization": tuple(normalization_records),
                "geometry": tuple(geometry_records),
            }
        return states

    def fit(self, X: object, y: object) -> "IntegratedBayesNetClassifier":
        states = self.transform_features(X)
        if states.shape[0] == 0:
            raise ValueError("fit requires at least one training sample")
        self._categorical_model.fit(states, y)
        self.n_features_in_ = 784
        self.n_features_out_ = len(FEATURE_NAMES)
        self.n_samples_fit_ = int(states.shape[0])
        return self

    def predict(self, X: object) -> np.ndarray:
        return self._categorical_model.predict(self.transform_features(X))

    def predict_proba(self, X: object) -> np.ndarray:
        return self._categorical_model.predict_proba(self.transform_features(X))

    def predict_log_proba(self, X: object) -> np.ndarray:
        return self._categorical_model.predict_log_proba(self.transform_features(X))

    def joint_log_likelihood(self, X: object) -> np.ndarray:
        return self._categorical_model.joint_log_likelihood(
            self.transform_features(X)
        )

    def score(self, X: object, y: object) -> float:
        return self._categorical_model.score(self.transform_features(X), y)

    @property
    def metadata(self) -> dict[str, Any]:
        core = self._categorical_model.metadata
        core["implementation_model"] = core["model"]
        core["model"] = "BayesNetClassifier"
        core.update(
            {
                "model_version": MODEL_VERSION,
                "input": "raw uint8 grayscale pixels shaped (n_samples, 784)",
                "normalization": self.transform_config_.to_dict(),
                "geometry": {"cap_ratio_cut": CAP_RATIO_CUT},
                "feature_pipeline": "raw pixels -> N1 -> A,V,L,K,Ru,Rl,H,C,E,J,G,Q",
                "feature_edges": [list(edge) for edge in EXPECTED_FEATURE_EDGES],
                "g_to_q_edge_enabled": False,
                "optional_edge_search": False,
            }
        )
        return core


__all__ = (
    "ALPHA",
    "CAP_RATIO_CUT",
    "FEATURE_CARDINALITIES",
    "FEATURE_NAMES",
    "IntegratedBayesNetClassifier",
    "MODEL_VERSION",
)
