"""Load and build the fixed latest 12-feature CPT model used by the UI.

The UI loader reads only the archived model. ``build_latest_model`` is an
explicit train-only command and never reads manual labels or test IDX files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

# Add the repository root so bundled execution works from any working
# directory and direct ``main.py`` invocation can import shared modules.
_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(_ROOT_FOR_IMPORTS))

from assignment2.bayes_net import _DiscreteCPTModel
from assignment2.research_v2 import dataset_roles
from assignment2.research_v3 import explore, model as candidate
from assignment2.research_v3.core_gating import _load_matrix, apply_shared_contexts


FEATURE_NAMES = candidate.FEATURE_NAMES
FEATURE_CARDS = candidate.FEATURE_CARDINALITIES
FEATURE_LABELS = (
    "宽高比", "上下墨量差", "左右墨量差", "中部墨量占比", "上部截面段数", "下部截面段数", "孔洞数量与位置",
    "上部凹口方向", "下部凹口方向", "上部笔画方向", "下部笔画方向", "横纵墨量相关",
)
FEATURE_STATES = (
    ("< 0.45", "[0.45, 0.65)", "[0.65, 0.85)", "≥ 0.85"),
    ("< −0.15", "[−0.15, 0)", "[0, 0.15)", "≥ 0.15"),
    ("< −0.15", "[−0.15, 0)", "[0, 0.15)", "≥ 0.15"),
    ("< 0.25", "[0.25, 0.40)", "[0.40, 0.55)", "≥ 0.55"),
    ("0 段", "1 段", "2 段", "3 段及以上"),
    ("0 段", "1 段", "2 段", "3 段及以上"),
    ("无孔", "单孔偏上", "单孔居中", "单孔偏下", "至少两孔"),
    ("无明显凹口", "向上开口", "向右开口", "向下开口", "向左开口"),
    ("无明显凹口", "向上开口", "向右开口", "向下开口", "向左开口"),
    ("方向不明确", "横向", "右下斜向", "竖向", "右上斜向"),
    ("方向不明确", "横向", "右下斜向", "竖向", "右上斜向"),
    ("< −0.45", "[−0.45, −0.15)", "[−0.15, 0.15)", "[0.15, 0.45)", "≥ 0.45"),
)
PRIMARY_EDGES = (("BU", "BL"), ("H", "Ru"))
GATE_RULES = {"Ru": [1], "BL": [3]}
MODEL_VERSION = "latest12-gated-v1"
MODEL_KEY = "fixed12_primary_Ru1_BL3"
MODEL_METADATA = {
    "model_version": MODEL_VERSION,
    "model_key": MODEL_KEY,
    "features": list(FEATURE_NAMES),
    "feature_cardinalities": list(FEATURE_CARDS),
    "edges": [list(edge) for edge in PRIMARY_EDGES],
    "gates": {"Ru": {"parent": "H", "off_states": [1], "description_zh": "上部单孔时停用"},
              "BL": {"parent": "BU", "off_states": [3], "description_zh": "上部凹口向下时停用"}},
    "alpha": 1.0,
    "training_data": "MNIST 60000-row training split only; no manual labels or test IDX",
    "development_cv_accuracy": 0.9118333333333333,
    "development_scope": "train-only six-fold exploratory selection; not an independent test result",
}
MODEL_METADATA = json.loads(json.dumps(MODEL_METADATA, ensure_ascii=False))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_archive() -> Path:
    return _repo_root() / "assignment2" / "models" / MODEL_VERSION


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _feature_sha(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()


def get_model_metadata() -> dict:
    return json.loads(json.dumps(MODEL_METADATA, ensure_ascii=False))


def gate_enabled(states) -> np.ndarray:
    values = np.asarray(states)
    if values.ndim == 2:
        if values.shape != (1, len(FEATURE_NAMES)):
            raise ValueError("gate_enabled accepts one 12-state feature row")
        values = values[0]
    if values.shape != (len(FEATURE_NAMES),) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("states must be one integer row with 12 feature states")
    if any(int(value) < 0 or int(value) >= card for value, card in zip(values, FEATURE_CARDS)):
        raise ValueError("feature state is outside its declared cardinality")
    enabled = np.ones(len(FEATURE_NAMES), dtype=bool)
    enabled[FEATURE_NAMES.index("Ru")] = int(values[FEATURE_NAMES.index("H")]) != 1
    enabled[FEATURE_NAMES.index("BL")] = int(values[FEATURE_NAMES.index("BU")]) != 3
    return enabled


def extract_feature_states(raw28) -> np.ndarray:
    """Return candidate feature states for one raw 28x28 grayscale image."""
    image = np.asarray(raw28)
    if image.shape == (784,):
        image = image.reshape(28, 28)
    elif image.shape == (1, 784):
        image = image.reshape(28, 28)
    elif image.shape == (1, 28, 28):
        image = image[0]
    if image.shape != (28, 28):
        raise ValueError("raw image must have shape (28,28), (784,), or a single-image batch")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("raw image must contain finite numeric grayscale values")
    states = candidate.transform_features(image.reshape(1, 784))
    return np.asarray(states, dtype=np.uint8)


class Latest12Model:
    """Small prediction wrapper over a validated, archived fixed CPT model."""

    def __init__(self, class_log_prior, cpt_log_probabilities, cpt_probabilities):
        self.classes_ = np.arange(10, dtype=np.int64)
        self.feature_names_ = FEATURE_NAMES
        self.feature_cardinalities_ = FEATURE_CARDS
        self.feature_cards_ = FEATURE_CARDS
        self.feature_parent_map_ = explore.parent_map(FEATURE_NAMES, PRIMARY_EDGES)
        self.class_log_prior_ = np.asarray(class_log_prior, dtype=np.float64)
        self.cpt_log_probabilities_ = tuple(np.asarray(a, dtype=np.float64) for a in cpt_log_probabilities)
        self.cpt_probabilities_ = tuple(np.asarray(a, dtype=np.float64) for a in cpt_probabilities)
        self.model_version_ = MODEL_VERSION
        self.metadata = get_model_metadata()

    def _validate(self, X):
        values = np.asarray(X)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("feature matrix must have shape (n,12)")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("feature states must be integers")
        values = values.astype(np.int64, copy=False)
        for col, card in enumerate(FEATURE_CARDS):
            if np.any((values[:, col] < 0) | (values[:, col] >= card)):
                raise ValueError(f"{FEATURE_NAMES[col]} state outside [0,{card})")
        return values

    def joint_log_likelihood(self, X):
        values = self._validate(X)
        n = len(values)
        scores = np.broadcast_to(self.class_log_prior_, (n, 10)).copy()
        class_ix = np.arange(10)[None, :]
        for child, parent in enumerate(self.feature_parent_map_):
            if parent is None:
                scores += self.cpt_log_probabilities_[child][:, values[:, child]].T
            else:
                scores += self.cpt_log_probabilities_[child][
                    class_ix, values[:, parent, None], values[:, child, None]
                ]
        return scores

    def score(self, X):
        return self.joint_log_likelihood(X)

    def predict_log_proba(self, X):
        scores = self.joint_log_likelihood(X)
        maximum = scores.max(axis=1, keepdims=True)
        return scores - maximum - np.log(np.exp(scores - maximum).sum(axis=1, keepdims=True))

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return np.argmax(self.joint_log_likelihood(X), axis=1)


def load_latest_model(archive_dir: str | Path | None = None) -> Latest12Model:
    directory = Path(archive_dir) if archive_dir is not None else _default_archive()
    model_path = directory / "model.npz"
    manifest_path = directory / "manifest.json"
    if not model_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Latest UI model archive is missing at {directory}; run "
            "python -m assignment2.ui.model --build --root <repo>"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("model_version") != MODEL_VERSION
            or manifest.get("features") != list(FEATURE_NAMES)
            or manifest.get("feature_cardinalities") != list(FEATURE_CARDS)
            or manifest.get("edges") != [list(edge) for edge in PRIMARY_EDGES]
            or manifest.get("gates") != MODEL_METADATA["gates"]):
        raise ValueError("archived UI model version or feature schema does not match this loader")
    source_paths = {
        "candidate_model_source": _ROOT_FOR_IMPORTS / "assignment2" / "research_v3" / "model.py",
        "candidate_feature_source": _ROOT_FOR_IMPORTS / "assignment2" / "research_v3" / "explore.py",
        "preprocessing_source": _ROOT_FOR_IMPORTS / "assignment2" / "research_v2" / "preprocessing.py",
        "legacy_feature_source": _ROOT_FOR_IMPORTS / "assignment2" / "bayes_net.py",
        "gating_source": _ROOT_FOR_IMPORTS / "assignment2" / "research_v3" / "core_gating.py",
    }
    for name, path in source_paths.items():
        if manifest.get("source_sha256", {}).get(name) != _sha256(path):
            raise ValueError(f"UI model source has changed since archive build: {name}")
    if _sha256(model_path) != manifest.get("model_sha256"):
        raise ValueError("archived UI model checksum mismatch")
    with np.load(model_path, allow_pickle=False) as data:
        if set(data.files) != {"class_log_prior", *(f"cpt_log_{i}" for i in range(12)), *(f"cpt_prob_{i}" for i in range(12))}:
            raise ValueError("archived UI model has an unexpected array schema")
        prior = data["class_log_prior"].copy()
        logs = tuple(data[f"cpt_log_{i}"].copy() for i in range(12))
        probs = tuple(data[f"cpt_prob_{i}"].copy() for i in range(12))
    if prior.shape != (10,) or not np.isfinite(prior).all():
        raise ValueError("archived class prior is malformed")
    if not np.allclose(np.exp(prior).sum(), 1.0, atol=1e-12, rtol=0):
        raise ValueError("archived class prior is not normalized")
    for i, (log_row, prob_row) in enumerate(zip(logs, probs)):
        parent = explore.parent_map(FEATURE_NAMES, PRIMARY_EDGES)[i]
        shape = (10, FEATURE_CARDS[i]) if parent is None else (10, FEATURE_CARDS[parent], FEATURE_CARDS[i])
        if log_row.shape != shape or prob_row.shape != shape or not np.isfinite(log_row).all():
            raise ValueError(f"archived CPT {FEATURE_NAMES[i]} has invalid shape or values")
        if not np.isfinite(prob_row).all() or np.any(prob_row < 0) or np.any(prob_row > 1):
            raise ValueError(f"archived CPT {FEATURE_NAMES[i]} has invalid probabilities")
        if not np.allclose(prob_row.sum(axis=-1), 1.0, atol=1e-12, rtol=0):
            raise ValueError(f"archived CPT {FEATURE_NAMES[i]} rows are not normalized")
        if not np.allclose(np.log(prob_row), log_row, atol=1e-12, rtol=0):
            raise ValueError(f"archived CPT {FEATURE_NAMES[i]} log/probability arrays disagree")
    for child, state in (("Ru", 1), ("BL", 3)):
        index = FEATURE_NAMES.index(child)
        if not np.allclose(probs[index][:, state, :], probs[index][0, state, :][None, :], atol=0, rtol=0):
            raise ValueError(f"archived shared gate row for {child} is not identical across classes")
    return Latest12Model(prior, logs, probs)


def _training_data_directory(data_dir: str | Path | None = None) -> Path:
    candidate = data_dir if data_dir is not None else os.environ.get("MNIST_DATA_DIR")
    if candidate is None or not str(candidate).strip():
        raise ValueError("重建模型需要 --data-dir 指定外部 MNIST 目录，或设置 MNIST_DATA_DIR。")
    return Path(candidate).expanduser().resolve()


def build_latest_model(root: str | Path, development: str | Path, initial: str | Path,
                       output: str | Path | None = None, *,
                       data_dir: str | Path | None = None) -> Path:
    training_dir = _training_data_directory(data_dir)
    root = Path(root).resolve()
    development = Path(development).resolve()
    initial = Path(initial).resolve()
    output_dir = Path(output).resolve() if output else root / "assignment2" / "models" / MODEL_VERSION
    allowed_roots = ((root / "assignment2" / "runs").resolve(),
                     (root / "assignment2" / "models").resolve())
    if not any(output_dir == allowed or allowed in output_dir.parents for allowed in allowed_roots):
        raise ValueError("model archive output must be inside assignment2/runs or assignment2/models")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing model archive: {output_dir}")
    images, labels = dataset_roles.load_mnist_training_data(training_dir)
    matrix = _load_matrix(root, development, initial)
    if len(labels) != 60000 or matrix.shape != (60000, len(FEATURE_NAMES)):
        raise ValueError("expected aligned 60000-row training labels and 12-feature cache")
    fitted = _DiscreteCPTModel(FEATURE_CARDS, explore.parent_map(FEATURE_NAMES, PRIMARY_EDGES), alpha=1.0)
    fitted.fit(matrix, labels)
    apply_shared_contexts(fitted, GATE_RULES)
    output_dir.mkdir(parents=True, exist_ok=False)
    model_path = output_dir / "model.npz"
    arrays = {"class_log_prior": fitted.class_log_prior_}
    arrays.update({f"cpt_log_{i}": value for i, value in enumerate(fitted.cpt_log_probabilities_)})
    arrays.update({f"cpt_prob_{i}": value for i, value in enumerate(fitted.cpt_probabilities_)})
    np.savez_compressed(model_path, **arrays)
    source_paths = {
        "candidate_model_source": root / "assignment2" / "research_v3" / "model.py",
        "candidate_feature_source": root / "assignment2" / "research_v3" / "explore.py",
        "preprocessing_source": root / "assignment2" / "research_v2" / "preprocessing.py",
        "legacy_feature_source": root / "assignment2" / "bayes_net.py",
        "gating_source": root / "assignment2" / "research_v3" / "core_gating.py",
    }
    manifest = {**get_model_metadata(), "official_test_opened": False,
                "training_rows": 60000, "feature_matrix_sha256": _feature_sha(matrix),
                "source_sha256": {key: _sha256(path) for key, path in source_paths.items()},
                "cache_sha256": {"development_feature_cache": _sha256(development / "data" / "features.npz"),
                                 "initial_feature_cache": _sha256(initial / "new_features.npz")},
                "model_sha256": _sha256(model_path),
                "shared_contexts": list(fitted.shared_contexts_),
                "free_parameter_count_before": fitted.cpt_free_parameter_count_,
                "free_parameter_count_after": fitted.free_parameter_count_shared_}
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Verify the exact written artifact before reporting it ready to the UI.
    loaded = load_latest_model(output_dir)
    probe = matrix[:16]
    reference = fitted.score(probe)
    if not np.allclose(loaded.score(probe), reference, atol=0, rtol=0):
        raise RuntimeError("serialized model does not reproduce fitted scores")
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="fit and archive from the training-only caches")
    parser.add_argument("--root", type=Path, default=_repo_root())
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="外部 MNIST 目录；未指定时使用 MNIST_DATA_DIR")
    parser.add_argument("--development", type=Path, default=Path("assignment2/runs/v2/teacher-dev-20261012T195738Z-f5e1a41b"))
    parser.add_argument("--initial", type=Path, default=Path("assignment2/runs/v3/feature-study-20261013"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.build:
        parser.error("pass --build to create the fixed model archive")
    root = args.root.resolve()
    development = args.development if args.development.is_absolute() else root / args.development
    initial = args.initial if args.initial.is_absolute() else root / args.initial
    output = args.output if args.output is None or args.output.is_absolute() else root / args.output
    try:
        training_dir = _training_data_directory(args.data_dir)
    except ValueError as exc:
        parser.error(str(exc))
    destination = build_latest_model(root, development, initial, output, data_dir=training_dir)
    print(destination)


if __name__ == "__main__":
    main()
