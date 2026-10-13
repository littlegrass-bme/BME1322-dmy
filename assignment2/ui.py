"""Optional Tkinter drawing UI for the frozen Assignment 2 classifiers.

Importing this module does not create a window, load data, train models, or
write files. Launch it explicitly with ``python ui.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import tkinter as tk
from tkinter import ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

if __package__:
    from . import bayes_net
    from . import experiments as legacy_experiments
    from .research_v2 import experiments as v2_experiments
    from .bayes_net import LegacyBayesNetClassifier, FEATURE_NAMES, extract_features
    from .naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier
else:
    import bayes_net
    import experiments as legacy_experiments
    from research_v2 import experiments as v2_experiments
    from bayes_net import LegacyBayesNetClassifier, FEATURE_NAMES, extract_features
    from naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier


CANVAS_SIZE = 280
MODEL_SIZE = 28
MODEL_MAX_STROKE = 20
WINDOW_WIDTH = 1040
WINDOW_HEIGHT = 700
MODEL_NAMES = ("P-B", "P-C", "BN")
V2_ROW_NAMES = ("N0", "N1", "N1+G", "N1+Q", "N1+G+Q")
PROTOCOLS = ("teacher-only", "teacher+history")
V2_RUN_ID = "teacher-dev-20261012T195738Z-f5e1a41b"
LOCK_SHA256 = "ab2e1ebcf03be8683e0ea85f59a2269f331eff6aba95fc7a800c21d4a5fa9ac5"
MODEL_ARCHIVE_SHA256 = "3825d9c7d01a4f83d9af041e79862a9dc4a6ef6ebfc8b48f47a25946d26e92dc"
FEATURE_CACHE_SHA256 = "81b1517061aaf9489379a8ead8bdba64fde0764e9191e2f08b52f4172a8c698c"
CONFIG_SHA256 = "8f23be5c95d45808e98a0322763e4d4bd719b312ec1d6738374e4edcb0790639"
LOCKED_CUT = 0.20
TRANSFORM_VERSION = "ui-shared-prepared28-v1"
_MODEL_LABELS = {
    "P-B": "P-B — Bernoulli pixel NB",
    "P-C": "P-C — Categorical pixel NB",
    "BN": "BN — fixed-feature Bayesian network",
}
_POSTERIOR_WARNING = "Normalized model posteriors; not calibrated confidence."
_FACTOR_NOTE = (
    "Positive favors BN top-1; negative favors runner-up. CPT factor contribution, "
    "not causal attribution."
)

_FEATURE_STATES: tuple[tuple[str, ...], ...] = (
    ("< 0.45", "0.45–<0.65", "0.65–<0.85", "≥ 0.85"),
    ("< −0.15", "−0.15–<0", "0–<0.15", "≥ 0.15"),
    ("< −0.15", "−0.15–<0", "0–<0.15", "≥ 0.15"),
    ("< 0.25", "0.25–<0.40", "0.40–<0.55", "≥ 0.55"),
    ("0 crossings", "1 crossing", "2 crossings", "≥3 crossings"),
    ("0 crossings", "1 crossing", "2 crossings", "≥3 crossings"),
    ("no hole", "one upper hole", "one middle hole", "one lower hole", "≥2 holes"),
    ("0 components", "1 component", "2 components", "≥3 components"),
    ("0 endpoints", "1 endpoint", "2 endpoints", "3 endpoints", "≥4 endpoints"),
    ("0 branches", "1 branch", "2 branches", "≥3 branches"),
)
_FEATURE_MEANINGS = (
    "bbox width / height",
    "upper − lower ink mass",
    "left − right ink mass",
    "middle-band ink-mass ratio",
    "upper scan-line crossings",
    "lower scan-line crossings",
    "hole count / position",
    "8-connected components",
    "skeleton endpoints",
    "merged skeleton branches",
)


class FittedModelSet(dict[str, Any]):
    """Three fitted classifiers plus train-only sample counts for display."""

    def __init__(
        self,
        models: Mapping[str, Any],
        *,
        official_samples: int,
        manual_samples: int,
    ) -> None:
        super().__init__(models)
        self.official_samples = int(official_samples)
        self.manual_samples = int(manual_samples)
        self.train_cutoff = ""
        self.manual_hashes: tuple[str, ...] = ()


@dataclass
class UiModelBundle:
    """One safe data protocol's legacy and V2 classifiers plus provenance."""

    legacy: dict[str, Any]
    v2: dict[str, Any]
    protocol: str
    current_batch: str
    metadata: dict[str, Any]
    official_samples: int
    manual_samples: int


def _manual_module():
    if __package__:
        from . import manual_data
    else:
        import manual_data
    return manual_data


def _explanation_function():
    if __package__:
        from .explanation import explain_bn_features
    else:
        from explanation import explain_bn_features
    return explain_bn_features


def prepare_model_input(drawing: Image.Image | np.ndarray) -> np.ndarray | None:
    """Fit a grayscale drawing into the frozen 28×28 MNIST model boundary.

    The nonzero bounding box is resized with preserved aspect ratio so its
    longest side is at most 20 pixels, then centered on a black 28×28 canvas.
    The return value is raw uint8 in ``(1, 784)`` order. A blank image returns
    ``None`` so the caller can ask for a drawing instead of predicting it.
    """

    if isinstance(drawing, Image.Image):
        grayscale = drawing.convert("L")
    else:
        values = np.asarray(drawing)
        if values.ndim != 2:
            raise ValueError("drawing must be a two-dimensional grayscale image")
        if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
            raise ValueError("drawing must contain finite numeric grayscale values")
        if values.size and (np.any(values < 0) or np.any(values > 255)):
            raise ValueError("drawing values must be in the range 0..255")
        grayscale = Image.fromarray(values.astype(np.uint8, copy=False))

    bounds = grayscale.getbbox()
    if bounds is None:
        return None
    crop = grayscale.crop(bounds)
    width, height = crop.size
    if width <= 0 or height <= 0:
        return None

    scale = MODEL_MAX_STROKE / max(width, height)
    resized_width = max(1, min(MODEL_MAX_STROKE, int(round(width * scale))))
    resized_height = max(1, min(MODEL_MAX_STROKE, int(round(height * scale))))
    resized = crop.resize(
        (resized_width, resized_height), resample=Image.Resampling.LANCZOS
    )
    fitted = Image.new("L", (MODEL_SIZE, MODEL_SIZE), color=0)
    left = (MODEL_SIZE - resized_width) // 2
    top = (MODEL_SIZE - resized_height) // 2
    fitted.paste(resized, (left, top))
    return np.asarray(fitted, dtype=np.uint8).reshape(1, MODEL_SIZE * MODEL_SIZE)


def decode_feature_states(feature_values: object) -> tuple[tuple[str, int, str], ...]:
    """Return ``(name, state, meaning)`` for the ten frozen BN features."""

    values = np.asarray(feature_values)
    if values.shape != (len(FEATURE_NAMES),):
        raise ValueError("feature_values must have shape (10,)")
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise ValueError("feature states must be integers")
    decoded: list[tuple[str, int, str]] = []
    for index, (name, raw_state) in enumerate(zip(FEATURE_NAMES, values)):
        state = int(raw_state)
        if state < 0 or state >= len(_FEATURE_STATES[index]):
            raise ValueError(f"feature {name} state is out of range")
        decoded.append((name, state, _FEATURE_STATES[index][state]))
    return tuple(decoded)


def predict_one(model: Any, X: np.ndarray) -> tuple[int, np.ndarray]:
    """Predict one image and validate the classifier's 0–9 posterior row."""

    image = np.asarray(X)
    if image.shape != (1, MODEL_SIZE * MODEL_SIZE):
        raise ValueError("X must have shape (1, 784)")
    prediction = np.asarray(model.predict(image))
    probabilities = np.asarray(model.predict_proba(image), dtype=np.float64)
    if prediction.shape != (1,) or prediction.dtype.kind not in "iu":
        raise ValueError("model predict must return one integer label")
    label = int(prediction[0])
    if not 0 <= label <= 9:
        raise ValueError("model prediction must be in the range 0..9")
    if probabilities.shape != (1, 10) or not np.all(np.isfinite(probabilities)):
        raise ValueError("model predict_proba must return a finite (1, 10) array")
    row = probabilities[0]
    if np.any(row < 0) or np.any(row > 1) or not np.isclose(row.sum(), 1.0, atol=1e-10):
        raise ValueError("model predict_proba must return normalized probabilities")
    if label != int(np.argmax(row)):
        raise ValueError("predict and predict_proba disagree on the predicted class")
    return label, row.copy()


def _load_official_train(data_dir: str | Path | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Read canonical official train IDX files only, never the test file names."""

    if data_dir is None:
        return v2_experiments.load_train()
    if __package__:
        from .research_v2 import dataset_roles
    else:
        from research_v2 import dataset_roles
    images, labels = dataset_roles.load_mnist_training_data(data_dir)
    hashes = {
        "images_sha256": hashlib.sha256(np.ascontiguousarray(images, dtype=np.uint8).tobytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(np.ascontiguousarray(labels, dtype="<i8").tobytes()).hexdigest(),
    }
    return images, labels, hashes


def load_and_fit_models(
    data_dir: str | Path | None = None,
    *,
    manual_dir: str | Path | None = None,
    model_factories: Mapping[str, Callable[[], Any]] | None = None,
    data_protocol: str = "teacher-only",
    current_batch: str = "B1",
    train_data: tuple[np.ndarray, np.ndarray] | None = None,
    train_cutoff: str | None = None,
    role_manifests: tuple[Path, ...] | None = None,
) -> FittedModelSet:
    """Fit legacy models from official train IDX through the role-safe gate.

    Saved manual CSV rows are never concatenated into fitting. History fitting
    must be explicitly selected and goes through the shared manifest filter.
    """

    if data_protocol not in PROTOCOLS:
        raise ValueError("data_protocol must explicitly be teacher-only or teacher+history")
    if current_batch not in ("B1", "B2", "B3", "B4"):
        raise ValueError("current_batch must be a real B1–B4 batch")
    if train_data is None:
        X_train, y_train, _data_hashes = _load_official_train(data_dir)
    else:
        X_train, y_train = train_data
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or X_train.shape[1] != 784 or X_train.dtype != np.uint8:
        raise ValueError("official training images must be raw uint8 (n, 784)")
    if y_train.shape != (X_train.shape[0],) or y_train.dtype.kind not in "iu":
        raise ValueError("official training labels must be an integer (n,) array")
    if X_train.shape[0] == 0 or np.any(y_train < 0) or np.any(y_train > 9):
        raise ValueError("official training data must contain labels 0..9")
    official_sample_count = int(X_train.shape[0])
    factories = model_factories or {
        "P-B": lambda: NaiveBayesClassifier(alpha=1.0),
        "P-C": lambda: CategoricalNaiveBayesClassifier(alpha=1.0),
        "BN": lambda: LegacyBayesNetClassifier(alpha=1.0),
    }
    if set(factories) != set(MODEL_NAMES):
        raise ValueError(f"model_factories must define exactly {MODEL_NAMES}")

    manifests: tuple[Path, ...] = ()
    if data_protocol == "teacher+history":
        manifests = role_manifests or _history_manifest_paths(manual_dir, current_batch)
    cutoff = train_cutoff or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    fitted: dict[str, Any] = {}
    selected_hashes: tuple[str, ...] | None = None
    for name in MODEL_NAMES:
        model = factories[name]()
        # All frozen legacy classifiers accept raw uint8 (n, 784) pixels.
        # The BN class applies its own frozen ten-feature extractor in fit and
        # prediction; pre-extracting here would feed it ten columns and make it
        # attempt to extract them a second time. Keep feature states for the
        # separate explanation display only.
        teacher_X = X_train
        returned, records = v2_experiments.fit_with_role_filter(
            model,
            teacher_X,
            y_train,
            manifests,
            cutoff,
            data_protocol=data_protocol,
            current_batch=current_batch,
            feature_fn=np.asarray,
        )
        fitted[name] = model if returned is None else returned
        hashes = tuple(record.sample_hash for record in records)
        if selected_hashes is None:
            selected_hashes = hashes
        elif hashes != selected_hashes:
            raise RuntimeError("legacy classifiers received different role-filtered samples")
    result = FittedModelSet(fitted, official_samples=official_sample_count,
                            manual_samples=len(selected_hashes or ()))
    result.train_cutoff = cutoff
    result.manual_hashes = selected_hashes or ()
    return result


def _manual_root(manual_dir: str | Path | None) -> Path:
    if manual_dir is not None:
        return Path(manual_dir).expanduser().resolve(strict=False)
    return Path(__file__).resolve().parent / "manual"


def _history_manifest_paths(manual_dir: str | Path | None, current_batch: str) -> tuple[Path, ...]:
    """Return B0 and one validated promoted carrier for each earlier batch."""

    order = ("B1", "B2", "B3", "B4")
    if current_batch not in order:
        raise ValueError("history fitting requires a real current batch B1–B4")
    manual_root = _manual_root(manual_dir)
    b0 = manual_root / "roles_v2.json"
    if not b0.is_file():
        raise FileNotFoundError("one-time B0 snapshot roles_v2.json is required for history fitting")
    _load_validated_b0_hashes(manual_root)
    paths: list[Path] = [b0]
    rolling_dir = manual_root / "rolling"
    if rolling_dir.is_dir():
        roller = v2_experiments.ManualRolling(rolling_dir)
        roller._prior_states()
        for batch in order[:order.index(current_batch)]:
            status_path = rolling_dir / f"{batch}.promoted.json"
            if not status_path.is_file():
                continue
            status = json.loads(status_path.read_text(encoding="utf-8"))
            name = status.get("promoted_manifests", {}).get("teacher+history")
            carrier = rolling_dir / str(name)
            if not carrier.is_file():
                raise ValueError(f"{batch} teacher+history carrier is missing")
            paths.append(carrier)
    return tuple(paths)


def _load_validated_b0_hashes(manual_root: Path) -> tuple[str, ...]:
    """Check the one-time B0 manifest against its aggregate provenance sidecar."""

    if __package__:
        from .research_v2 import dataset_roles
    else:
        from research_v2 import dataset_roles
    manifest = manual_root / "roles_v2.json"
    provenance_path = manual_root / "v2_provenance.json"
    if not manifest.is_file() or not provenance_path.is_file():
        raise FileNotFoundError("B0 roles and its one-time provenance sidecar are both required")
    _image_root, records = dataset_roles.read_role_manifest(manifest)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    hashes = tuple(sorted(record.sample_hash for record in records))
    hash_digest = hashlib.sha256(("\n".join(hashes) + "\n").encode("ascii")).hexdigest()
    if (
        provenance.get("role") != "historical pool B0"
        or provenance.get("count") != len(records)
        or provenance.get("sample_hash_set_sha256") != hash_digest
        or any(record.batch_id != "B0" or record.role != "train" for record in records)
    ):
        raise ValueError("B0 manifest does not match its fixed one-time provenance snapshot")
    return hashes


def _atomic_local_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".ui-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def prepare_v2_input(drawing: Image.Image | np.ndarray) -> np.ndarray | None:
    """Use the same stored 28×28 canvas for display and the V2 N transform.

    The existing legacy adapter owns the canvas-to-28 conversion.  V2's N
    transform is applied exactly once after this boundary during prediction,
    safe-history fitting, and rolling evaluation.
    """

    return prepare_model_input(drawing)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_locked_run(run_dir: str | Path | None = None) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
    """Validate lock, source map, config, numeric model file, and train cache."""

    run = Path(run_dir).resolve(strict=True) if run_dir is not None else v2_experiments.resolve_run_directory(V2_RUN_ID)
    lock_path = run / "final_lock.json"
    models_path = run / "final_models.npz"
    cache_path = run / "data" / "features.npz"
    results_path = run / "results.json"
    if any(not path.is_file() for path in (lock_path, models_path, cache_path, results_path)):
        raise FileNotFoundError("reviewed V2 lock, models, train cache, and config are all required")
    if _sha256_file(lock_path) != LOCK_SHA256:
        raise ValueError("final V2 lock hash does not match the reviewed lock")
    if _sha256_file(models_path) != MODEL_ARCHIVE_SHA256:
        raise ValueError("final V2 numeric model archive hash does not match the reviewed lock")
    if _sha256_file(cache_path) != FEATURE_CACHE_SHA256:
        raise ValueError("teacher train feature cache hash does not match the reviewed run")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (
        lock.get("run_id") != V2_RUN_ID
        or lock.get("config_sha256") != CONFIG_SHA256
        or lock.get("final_models_sha256") != MODEL_ARCHIVE_SHA256
        or lock.get("cut") != LOCKED_CUT
        or lock.get("alpha") != 1
    ):
        raise ValueError("final V2 lock metadata differs from the reviewed configuration")
    if lock.get("source_sha256") != v2_experiments.source_hashes():
        raise RuntimeError("V2 source modules changed since the final lock was reviewed")
    if lock.get("transform_config_sha256") != v2_experiments.transform_config_hash():
        raise RuntimeError("V2 transform config differs from the final lock")
    if lock.get("geometry_config_sha256") != v2_experiments.geometry_config_hash():
        raise RuntimeError("V2 geometry config differs from the final lock")
    result = json.loads(results_path.read_text(encoding="utf-8"))
    config = result.get("config")
    if (
        not isinstance(config, dict)
        or config.get("run_id") != V2_RUN_ID
        or config.get("source_sha256") != lock.get("source_sha256")
        or config.get("config_sha256") != lock.get("development_config_sha256")
        or result.get("source_sha256") != lock.get("source_sha256")
    ):
        raise RuntimeError("teacher development config does not match the final lock")
    if set(lock.get("models", {})) != set(v2_experiments.MODEL_KEYS):
        raise ValueError("final lock must contain all five rows and both architectures")
    with np.load(cache_path, allow_pickle=False) as archive:
        if set(archive.files) != {"N0", "0.2", "0.35"}:
            raise ValueError("locked teacher feature cache schema is unexpected")
        arrays = {name: archive[name].copy() for name in archive.files}
    if (
        arrays["N0"].shape != (60_000, 10)
        or arrays["0.2"].shape != (60_000, 12)
        or arrays["0.35"].shape != (60_000, 12)
        or any(value.dtype.kind not in "iu" for value in arrays.values())
    ):
        raise ValueError("locked teacher cache dimensions or types are invalid")
    return run, lock, arrays


def _feature_rows_from_raw(raw_images: np.ndarray, cut: float) -> dict[str, np.ndarray]:
    if __package__:
        from .research_v2 import features as v2_features, preprocessing
    else:
        from research_v2 import features as v2_features, preprocessing
    raw = np.asarray(raw_images)
    if raw.ndim != 2 or raw.shape[1] != 784 or raw.dtype != np.uint8:
        raise ValueError("V2 manual images must be raw uint8 (n, 784)")
    n0 = bayes_net.extract_features(raw)
    normalized, _diagnostics = preprocessing.transform_images(raw)
    n1 = v2_features.extract_features(
        normalized, v2_features.GeometryConfig(cap_ratio_cut=cut)
    )
    return {
        row: (n0 if row == "N0" else n1)[:, v2_experiments.ROWS[row]]
        for row in V2_ROW_NAMES
    }


def _fit_v2_history_models(
    arrays: Mapping[str, np.ndarray],
    y_train: np.ndarray,
    *,
    manifests: tuple[Path, ...],
    current_batch: str,
    cutoff: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    fitted: dict[str, Any] = {}
    selected_hashes: tuple[str, ...] | None = None
    for row in V2_ROW_NAMES:
        teacher_key = "N0" if row == "N0" else str(LOCKED_CUT)
        teacher_X = np.asarray(arrays[teacher_key])[:, v2_experiments.ROWS[row]]
        for architecture in v2_experiments.ARCHITECTURES:
            key = f"{row}__{architecture}"
            model = v2_experiments.make_model(architecture, v2_experiments.ROWS[row])
            transform = lambda raw, selected=row: _feature_rows_from_raw(raw, LOCKED_CUT)[selected]
            returned, records = v2_experiments.fit_with_role_filter(
                model,
                teacher_X,
                y_train,
                manifests,
                cutoff,
                data_protocol="teacher+history",
                current_batch=current_batch,
                feature_fn=transform,
            )
            fitted[key] = model if returned is None else returned
            hashes = tuple(record.sample_hash for record in records)
            if selected_hashes is None:
                selected_hashes = hashes
            elif hashes != selected_hashes:
                raise RuntimeError("V2 rows or architectures received different history samples")
    return fitted, selected_hashes or ()


def load_ui_models(
    *,
    protocol: str = "teacher-only",
    data_dir: str | Path | None = None,
    manual_dir: str | Path | None = None,
    current_batch: str = "B1",
) -> UiModelBundle:
    """Load locked teacher-only V2 models or fit the explicit safe-history bundle."""

    if protocol not in PROTOCOLS:
        raise ValueError("protocol must be teacher-only or teacher+history")
    if current_batch not in ("B1", "B2", "B3", "B4"):
        raise ValueError("select the actual current batch B1, B2, B3, or B4")
    X_train, y_train, data_hashes = _load_official_train(data_dir)
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    if X_train.shape != (60_000, 784) or X_train.dtype != np.uint8:
        raise ValueError("the official train-only loader must return 60,000 raw uint8 images")
    if y_train.shape != (60_000,) or y_train.dtype.kind not in "iu":
        raise ValueError("the official train-only loader must return 60,000 labels")
    run, lock, arrays = _verify_locked_run()
    if data_hashes != lock.get("data_sha256"):
        raise RuntimeError("official train IDX hashes do not match the reviewed final lock")

    cutoff = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    manifests = _history_manifest_paths(manual_dir, current_batch) if protocol == "teacher+history" else ()
    legacy = load_and_fit_models(
        manual_dir=manual_dir,
        data_protocol=protocol,
        current_batch=current_batch,
        train_data=(X_train, y_train),
        train_cutoff=cutoff,
        role_manifests=manifests,
    )
    if protocol == "teacher-only":
        v2 = v2_experiments.load_locked_models(V2_RUN_ID)
        if set(v2) != set(v2_experiments.MODEL_KEYS):
            raise RuntimeError("locked V2 loader returned an incomplete model set")
        if any(not getattr(model, "_is_fitted", False) for model in v2.values()):
            raise RuntimeError("locked V2 archive contains an unfitted classifier")
        v2_cutoff = datetime.fromtimestamp(
            (run / "final_lock.json").stat().st_mtime, timezone.utc
        ).isoformat().replace("+00:00", "Z")
        history_count = 0
    else:
        v2, history_hashes = _fit_v2_history_models(
            arrays,
            y_train,
            manifests=manifests,
            current_batch=current_batch,
            cutoff=cutoff,
        )
        v2_cutoff = cutoff
        if legacy.manual_hashes != history_hashes:
            raise RuntimeError("legacy and V2 protocols received different role-safe history samples")
        history_count = len(history_hashes)

    metadata = {
        "run_id": V2_RUN_ID,
        "model_version": f"{protocol}|{current_batch}|{cutoff[:19]}",
        "lock_sha256": LOCK_SHA256,
        "models_sha256": MODEL_ARCHIVE_SHA256,
        "features_sha256": FEATURE_CACHE_SHA256,
        "config_sha256": CONFIG_SHA256,
        "protocol": protocol,
        "current_batch": current_batch,
        "cut": LOCKED_CUT,
        "train_cutoff": v2_cutoff,
        "legacy_fit_cutoff": legacy.train_cutoff,
        "source_sha256": v2_experiments.source_hashes(),
        "cutoff_source": (
            "final_lock.json filesystem mtime for immutable teacher-only V2 model"
            if protocol == "teacher-only"
            else "strict history role cutoff captured before fitting"
        ),
    }
    return UiModelBundle(
        legacy=dict(legacy),
        v2=dict(v2),
        protocol=protocol,
        current_batch=current_batch,
        metadata=metadata,
        official_samples=len(X_train),
        manual_samples=history_count,
    )


class DigitDrawingApp:
    """Small drawing window that fits models off the Tk main thread."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        data_dir: str | Path | None = None,
        manual_dir: str | Path | None = None,
        models: Mapping[str, Any] | None = None,
        v2_models: Mapping[str, Any] | None = None,
        model_loader: Callable[[], Mapping[str, Any] | UiModelBundle] | None = None,
        poll_interval_ms: int = 60,
    ) -> None:
        if models is not None and set(models) != set(MODEL_NAMES):
            raise ValueError(f"models must define exactly {MODEL_NAMES}")
        if v2_models is not None and set(v2_models) != set(v2_experiments.MODEL_KEYS):
            raise ValueError("v2_models must define all five rows and both architectures")
        if model_loader is not None and (models is not None or v2_models is not None):
            raise ValueError("provide ready models or model_loader, not both")
        self.root = root
        self.data_dir = data_dir
        self.manual_dir = manual_dir
        self.poll_interval_ms = max(10, int(poll_interval_ms))
        self.models: dict[str, Any] = dict(models or {})
        self.legacy_models = self.models
        self.v2_models: dict[str, Any] = dict(v2_models or {})
        self.protocol_models: dict[str, UiModelBundle] = {}
        self.loaded_protocol: str | None = None
        self.loaded_history_batch: str | None = None
        self.target_batch = "B1"
        self._v2_ready = v2_models is not None
        self._ready = models is not None
        self._busy = False
        self._predicting = False
        self._closing = False
        self._after_id: str | None = None
        self._results: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._last_point: tuple[int, int] | None = None
        self._load_error: str | None = None
        self._training_thread: threading.Thread | None = None
        self._model_loader = model_loader
        self.official_sample_count: int | None = None
        self.saved_manual_count = 0
        self.trained_manual_count = 0
        self._drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self._drawing)
        self._preview_photo = None
        self._pending_batch: dict[str, Any] | None = None

        root.title("MNIST Digit Classifier — locked V2")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.resizable(False, False)
        self._build_widgets()
        self._set_window_geometry()
        if self._ready:
            self.status_var.set("Legacy models ready. Locked V2 models load only through the reviewed run adapter.")
            self.recognize_button.configure(state=tk.NORMAL)
            self.retrain_button.configure(state=tk.NORMAL)
        else:
            self.status_var.set("Loading official train-only data and the locked teacher-only bundle…")
            self._start_training(initial=True)

    def _set_window_geometry(self) -> None:
        self.root.update_idletasks()
        screen_width = int(self.root.winfo_screenwidth())
        screen_height = int(self.root.winfo_screenheight())
        width = min(WINDOW_WIDTH, max(900, screen_width - 30))
        height = min(WINDOW_HEIGHT, max(620, screen_height - 90))
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.resizable(False, False)

    def _build_widgets(self) -> None:
        self.status_var = tk.StringVar(value="")
        self.count_var = tk.StringVar(
            value="Official train: pending | manual saved: 0 | trained manual: 0"
        )
        self.manual_label_var = tk.StringVar(value="")
        self.protocol_var = tk.StringVar(value="teacher-only")
        self.batch_var = tk.StringVar(value="B1")
        self.session_var = tk.StringVar(value="")
        self.metadata_var = tk.StringVar(value="Model, role, cutoff, and true-label state appear here.")
        self.v2_protocol_var = tk.StringVar(value="V2 protocol: pending")
        self.model_prediction_vars = {
            name: tk.StringVar(value="—") for name in MODEL_NAMES
        }

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        outer = ttk.Frame(self.root, padding=8)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, minsize=305, weight=0)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(0, weight=1)

        left = ttk.Frame(outer)
        left.grid(row=0, column=0, sticky="nw", padx=(0, 10))
        self.canvas = tk.Canvas(
            left, width=CANVAS_SIZE, height=CANVAS_SIZE, background="black",
            highlightthickness=0, borderwidth=0, takefocus=True,
        )
        self.canvas.grid(row=0, column=0, sticky="nw")
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        buttons = ttk.Frame(left)
        buttons.grid(row=1, column=0, sticky="ew", pady=(6, 4))
        self.recognize_button = ttk.Button(
            buttons, text="Recognize all", command=self.recognize, state=tk.DISABLED
        )
        self.recognize_button.grid(row=0, column=0, padx=(0, 5))
        self.clear_button = ttk.Button(buttons, text="Clear", command=self.clear_drawing)
        self.clear_button.grid(row=0, column=1)
        self.retrain_button = ttk.Button(
            buttons, text="Load selected protocol", command=self.reload_protocol,
            state=tk.DISABLED,
        )
        self.retrain_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        self.protocol_menu = ttk.Combobox(
            left, state="readonly", width=37, textvariable=self.protocol_var,
            values=PROTOCOLS,
        )
        self.protocol_menu.grid(row=2, column=0, sticky="ew", pady=(2, 3))
        self.protocol_menu.bind("<<ComboboxSelected>>", self._on_protocol_selected)

        label_frame = ttk.LabelFrame(left, text="Explicit user true label")
        label_frame.grid(row=3, column=0, sticky="ew", pady=(2, 4))
        ttk.Label(label_frame, text="Digit 0–9:").grid(
            row=0, column=0, padx=(5, 3), pady=4
        )
        self.manual_label_entry = ttk.Entry(
            label_frame, width=5, textvariable=self.manual_label_var, justify="center"
        )
        self.manual_label_entry.grid(row=0, column=1, padx=(0, 5), pady=4)
        self.save_button = ttk.Button(
            label_frame, text="Save unassigned", command=self.save_labeled_sample
        )
        self.save_button.grid(row=0, column=2, padx=(0, 3), pady=3)
        self.queue_button = ttk.Button(
            label_frame, text="Queue batch", command=self.queue_current_for_batch
        )
        self.queue_button.grid(row=0, column=3, padx=(0, 3), pady=3)

        preview = ttk.Frame(left)
        preview.grid(row=4, column=0, sticky="w", pady=(2, 3))
        ttk.Label(preview, text="28×28 model input").grid(
            row=0, column=0, sticky="nw", padx=(0, 8)
        )
        self.preview_label = ttk.Label(preview, text="(after recognition)")
        self.preview_label.grid(row=0, column=1, sticky="nw")

        batch_frame = ttk.LabelFrame(left, text="Real forward batch")
        batch_frame.grid(row=5, column=0, sticky="ew", pady=(2, 3))
        ttk.Label(batch_frame, text="Batch").grid(row=0, column=0, padx=(4, 2), pady=2)
        self.batch_menu = ttk.Combobox(
            batch_frame, state="readonly", width=5, textvariable=self.batch_var,
            values=("B1", "B2", "B3", "B4"),
        )
        self.batch_menu.grid(row=0, column=1, padx=(0, 4), pady=2)
        self.batch_menu.bind("<<ComboboxSelected>>", self._on_batch_selected)
        ttk.Label(batch_frame, text="True session ID").grid(row=1, column=0, padx=(4, 2), pady=2)
        self.session_entry = ttk.Entry(batch_frame, width=25, textvariable=self.session_var)
        self.session_entry.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(0, 4), pady=2)
        self.archive_button = ttk.Button(
            batch_frame, text="Archive both protocols’ predictions",
            command=self.archive_queued_batch, state=tk.DISABLED,
        )
        self.archive_button.grid(row=2, column=0, columnspan=4, sticky="ew", padx=4, pady=2)
        self.score_button = ttk.Button(
            batch_frame, text="Review labels and score", command=self.score_queued_batch,
            state=tk.DISABLED,
        )
        self.score_button.grid(row=3, column=0, columnspan=2, sticky="ew", padx=(4, 2), pady=(0, 3))
        self.promote_button = ttk.Button(
            batch_frame, text="Promote B1–B3", command=self.promote_queued_batch,
            state=tk.DISABLED,
        )
        self.promote_button.grid(row=3, column=2, columnspan=2, sticky="ew", padx=(2, 4), pady=(0, 3))
        ttk.Label(left, textvariable=self.metadata_var, wraplength=300, justify="left").grid(
            row=6, column=0, sticky="ew", pady=(2, 2)
        )
        ttk.Label(left, textvariable=self.count_var, wraplength=300, justify="left").grid(
            row=7, column=0, sticky="ew", pady=(2, 2)
        )
        ttk.Label(left, textvariable=self.status_var, wraplength=300, justify="left").grid(
            row=8, column=0, sticky="ew", pady=(2, 0)
        )

        right = ttk.Frame(outer)
        self._right_frame = right
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        cards = ttk.Frame(right)
        cards.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        for column, name in enumerate(MODEL_NAMES):
            cards.columnconfigure(column, weight=1)
            card = ttk.LabelFrame(cards, text=_MODEL_LABELS[name], padding=(6, 3))
            card.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0))
            ttk.Label(
                card, textvariable=self.model_prediction_vars[name],
                font=("Segoe UI", 16, "bold"), anchor="center",
            ).grid(row=0, column=0, sticky="ew")
            card.columnconfigure(0, weight=1)

        ttk.Label(right, text="Posterior probabilities for all three models").grid(
            row=1, column=0, sticky="w"
        )
        self.posterior_table = ttk.Treeview(
            right, columns=("class", "pb", "pc", "bn"),
            show="headings", height=10, selectmode="none",
        )
        for column, heading, width, anchor in (
            ("class", "Class", 55, "center"),
            ("pb", "P-B", 110, "e"),
            ("pc", "P-C", 110, "e"),
            ("bn", "BN", 110, "e"),
        ):
            self.posterior_table.heading(column, text=heading)
            self.posterior_table.column(
                column, width=width, minwidth=width, anchor=anchor, stretch=False
            )
        self.posterior_table.grid(row=2, column=0, sticky="ew", pady=(2, 3))
        for class_id in range(10):
            self.posterior_table.insert(
                "", "end", iid=f"class-{class_id}",
                values=(class_id, "—", "—", "—"),
            )

        self.margin_var = tk.StringVar(value="BN factor margin: shown after recognition.")
        ttk.Label(right, textvariable=self.margin_var, wraplength=680, justify="left").grid(
            row=3, column=0, sticky="ew", pady=(2, 4)
        )
        ttk.Label(right, text="BN feature states and local CPT factor contributions").grid(
            row=4, column=0, sticky="w"
        )
        self.feature_table = ttk.Treeview(
            right, columns=("feature", "state", "meaning", "parent", "contribution"),
            show="headings", height=10, selectmode="none",
        )
        for column, heading, width, anchor in (
            ("feature", "Feature", 52, "center"),
            ("state", "State", 48, "center"),
            ("meaning", "Meaning", 230, "w"),
            ("parent", "Parent", 76, "center"),
            ("contribution", "Δ log factor", 112, "e"),
        ):
            self.feature_table.heading(column, text=heading)
            self.feature_table.column(
                column, width=width, minwidth=width, anchor=anchor, stretch=False
            )
        self.feature_table.grid(row=5, column=0, sticky="ew", pady=(2, 2))
        for index, name in enumerate(FEATURE_NAMES):
            self.feature_table.insert(
                "", "end", iid=f"feature-{index}",
                values=(name, "—", "—", "—", "—"),
            )
        ttk.Label(right, text=_FACTOR_NOTE, wraplength=680, justify="left").grid(
            row=6, column=0, sticky="ew", pady=(2, 0)
        )

        for child in right.grid_slaves():
            if int(child.grid_info().get("row", 0)) > 0:
                child.grid_remove()
        right.rowconfigure(1, weight=1)
        self.notebook = ttk.Notebook(right)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.summary_tab = ttk.Frame(self.notebook, padding=5)
        self.details_tab = ttk.Frame(self.notebook, padding=5)
        self.lifecycle_tab = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(self.summary_tab, text="V2 five-row summary")
        self.notebook.add(self.details_tab, text="Posteriors and BN detail")
        self.notebook.add(self.lifecycle_tab, text="Data and protocol state")

        ttk.Label(self.summary_tab, textvariable=self.v2_protocol_var).grid(
            row=0, column=0, sticky="w", pady=(0, 3)
        )
        self.v2_table = ttk.Treeview(
            self.summary_tab, columns=("row", "nb", "bn"),
            show="headings", height=5, selectmode="none",
        )
        for column, heading, width, anchor in (
            ("row", "Feature row", 125, "w"),
            ("nb", "NB prediction", 145, "center"),
            ("bn", "BN prediction", 145, "center"),
        ):
            self.v2_table.heading(column, text=heading)
            self.v2_table.column(column, width=width, minwidth=width, anchor=anchor, stretch=True)
        self.v2_table.grid(row=1, column=0, sticky="nsew")
        self.summary_tab.columnconfigure(0, weight=1)
        self.summary_tab.rowconfigure(1, weight=1)
        for row in V2_ROW_NAMES:
            self.v2_table.insert("", "end", iid=f"v2-{row}", values=(row, "—", "—"))

        ttk.Label(
            self.details_tab,
            text="Legacy normalized posteriors; probabilities are not calibrated confidence.",
        ).grid(row=0, column=0, sticky="w")
        self.posterior_table = ttk.Treeview(
            self.details_tab, columns=("class", "pb", "pc", "bn"),
            show="headings", height=7, selectmode="none",
        )
        for column, heading, width, anchor in (
            ("class", "Class", 55, "center"), ("pb", "P-B", 105, "e"),
            ("pc", "P-C", 105, "e"), ("bn", "BN", 105, "e"),
        ):
            self.posterior_table.heading(column, text=heading)
            self.posterior_table.column(column, width=width, minwidth=width, anchor=anchor, stretch=True)
        self.posterior_table.grid(row=1, column=0, sticky="ew", pady=3)
        for class_id in range(10):
            self.posterior_table.insert(
                "", "end", iid=f"class-{class_id}", values=(class_id, "—", "—", "—")
            )
        ttk.Label(self.details_tab, textvariable=self.margin_var, wraplength=675, justify="left").grid(
            row=2, column=0, sticky="ew", pady=3
        )
        ttk.Label(self.details_tab, text="BN local CPT contributions").grid(row=3, column=0, sticky="w")
        self.feature_table = ttk.Treeview(
            self.details_tab,
            columns=("feature", "state", "meaning", "parent", "contribution"),
            show="headings", height=7, selectmode="none",
        )
        for column, heading, width, anchor in (
            ("feature", "Feature", 54, "center"), ("state", "State", 50, "center"),
            ("meaning", "Meaning", 205, "w"), ("parent", "Parent", 70, "center"),
            ("contribution", "Δ log factor", 100, "e"),
        ):
            self.feature_table.heading(column, text=heading)
            self.feature_table.column(column, width=width, minwidth=width, anchor=anchor, stretch=True)
        self.feature_table.grid(row=4, column=0, sticky="nsew", pady=2)
        for index, name in enumerate(FEATURE_NAMES):
            self.feature_table.insert(
                "", "end", iid=f"feature-{index}", values=(name, "—", "—", "—", "—")
            )
        ttk.Label(self.details_tab, text=_FACTOR_NOTE, wraplength=675, justify="left").grid(
            row=5, column=0, sticky="ew", pady=2
        )
        self.details_tab.columnconfigure(0, weight=1)
        self.details_tab.rowconfigure(4, weight=1)
        lifecycle_text = (
            "Teacher-only uses the frozen numeric final-lock models. Teacher + history fits B0 and already-promoted earlier batches through the role-safe loader.\n\n"
            "Current, future, validation, locked-final, and unassigned samples never enter fitting.\n\n"
            "Batch flow: queued → 20 predictions archived → explicit user review/score → B1–B3 promotion.\n\n"
            "B4 is locked-final and cannot be promoted. Real B1–B4 session data must be supplied by the user."
        )
        ttk.Label(self.lifecycle_tab, text=lifecycle_text, wraplength=675, justify="left").grid(
            row=0, column=0, sticky="nw"
        )

    @staticmethod
    def _load_worker(loader: Callable[[], Mapping[str, Any] | UiModelBundle], result_queue: queue.Queue) -> None:
        try:
            result_queue.put(("ready", loader()))
        except Exception as exc:  # Surface background errors on the Tk thread.
            result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _start_training(self, *, initial: bool = False) -> None:
        if self._closing or self._busy:
            return
        protocol = "teacher-only" if initial else self.protocol_var.get()
        batch = self.batch_var.get()
        if protocol not in PROTOCOLS or batch not in ("B1", "B2", "B3", "B4"):
            self.status_var.set("Select a registered protocol and real batch B1–B4.")
            return
        self._busy = True
        self._load_error = None
        self.recognize_button.configure(state=tk.DISABLED)
        self.retrain_button.configure(state=tk.DISABLED)
        self.save_button.configure(state=tk.DISABLED)
        self.queue_button.configure(state=tk.DISABLED)
        self.status_var.set("Loading locked teacher-only models…" if protocol == "teacher-only"
                            else f"Fitting teacher + role-safe history before {batch}…")
        loader = self._model_loader or (
            lambda: load_ui_models(protocol=protocol, data_dir=self.data_dir,
                                   manual_dir=self.manual_dir, current_batch=batch)
        )
        self._training_thread = threading.Thread(
            target=self._load_worker,
            args=(loader, self._results),
            name="assignment2-ui-model-loader",
            daemon=True,
        )
        self._training_thread.start()
        self._schedule_poll()

    def reload_protocol(self) -> None:
        self._start_training(initial=False)

    def retrain_with_manual(self) -> None:
        """Legacy callback alias; fitting still requires explicit role-safe history."""
        self.reload_protocol()

    def _on_protocol_selected(self, _event: Any = None) -> None:
        self._clear_result_views()
        self.status_var.set("Protocol selected. Load it before predictions or batch capture.")

    def _on_batch_selected(self, _event: Any = None) -> None:
        batch = self.batch_var.get()
        if batch in ("B1", "B2", "B3", "B4"):
            self.target_batch = batch
            self._clear_result_views()
            self.status_var.set(f"Target {batch} selected; load history fitted as of this batch.")
            self._update_batch_buttons()

    def _schedule_poll(self) -> None:
        if self._closing or not self._busy:
            return
        try:
            self._after_id = self.root.after(self.poll_interval_ms, self._poll_results)
        except tk.TclError:
            self._after_id = None

    def _poll_results(self) -> None:
        self._after_id = None
        if self._closing:
            return
        try:
            kind, payload = self._results.get_nowait()
        except queue.Empty:
            self._schedule_poll()
            return
        if kind == "ready":
            if isinstance(payload, UiModelBundle):
                if set(payload.legacy) != set(MODEL_NAMES) or set(payload.v2) != set(v2_experiments.MODEL_KEYS):
                    self._finish_training_error("model loader returned an incomplete model bundle")
                    return
                self.protocol_models[payload.protocol] = payload
                self.loaded_protocol = payload.protocol
                self.protocol_var.set(payload.protocol)
                self.target_batch = payload.current_batch
                self.batch_var.set(payload.current_batch)
                self.loaded_history_batch = payload.current_batch if payload.protocol == "teacher+history" else None
                self.legacy_models = dict(payload.legacy)
                self.v2_models = dict(payload.v2)
                self.models = self.legacy_models
                self._v2_ready = True
                self.official_sample_count = payload.official_samples
                self.trained_manual_count = payload.manual_samples
                self.v2_protocol_var.set(
                    f"{payload.protocol}; cut={payload.metadata.get('cut', LOCKED_CUT):.2f}; "
                    f"version={payload.metadata.get('model_version', V2_RUN_ID)}"
                )
                self.metadata_var.set(
                    f"protocol={payload.protocol}; batch={payload.current_batch}; "
                    f"role=teacher train + {payload.manual_samples} permitted historical samples; "
                    f"cutoff={payload.metadata.get('train_cutoff')}; "
                    f"model={payload.metadata.get('model_version', V2_RUN_ID)}"
                )
            elif isinstance(payload, Mapping) and set(payload) == set(MODEL_NAMES):
                self.legacy_models = dict(payload)
                self.models = self.legacy_models
                self.official_sample_count = getattr(payload, "official_samples", None)
                self.trained_manual_count = getattr(payload, "manual_samples", 0)
                self._v2_ready = False
            else:
                self._finish_training_error("model loader returned an incomplete model set")
                return
            self._ready = True
            self._busy = False
            self._load_error = None
            self.recognize_button.configure(state=tk.NORMAL)
            self.retrain_button.configure(state=tk.NORMAL)
            self.save_button.configure(state=tk.NORMAL)
            self.queue_button.configure(state=tk.NORMAL)
            self._clear_result_views()
            self._update_count_text()
            self.status_var.set("Models ready. New manual labels remain unassigned unless promoted explicitly.")
            self._update_batch_buttons()
        else:
            self._finish_training_error(str(payload))

    def _finish_training_error(self, message: str) -> None:
        self._load_error = message
        self._busy = False
        self.recognize_button.configure(
            state=tk.NORMAL if self._ready else tk.DISABLED
        )
        self.retrain_button.configure(state=tk.NORMAL)
        self.save_button.configure(state=tk.NORMAL)
        self.queue_button.configure(state=tk.NORMAL)
        self.status_var.set(f"Model load/fit failed; no fallback prediction was substituted: {message}")
        self._update_batch_buttons()

    def _update_count_text(self) -> None:
        official = (
            "pending" if self.official_sample_count is None
            else f"{self.official_sample_count:,}"
        )
        self.count_var.set(
            f"Official train: {official}  |  manual saved: {self.saved_manual_count}  |  "
            f"trained manual: {self.trained_manual_count}"
        )

    def _on_press(self, event: Any) -> None:
        point = self._canvas_point(event.x, event.y)
        self._last_point = point
        self._draw_dot(point)
        self._input_changed()

    def _on_drag(self, event: Any) -> None:
        point = self._canvas_point(event.x, event.y)
        if self._last_point is None:
            self._last_point = point
            self._draw_dot(point)
        else:
            self.canvas.create_line(
                *self._last_point,
                *point,
                fill="white",
                width=20,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
                smooth=True,
                splinesteps=12,
            )
            self._pillow_draw.line(
                (self._last_point, point), fill=255, width=20
            )
            self._draw_dot(point)
        self._last_point = point
        self._input_changed()

    def _on_release(self, _event: Any) -> None:
        self._last_point = None

    @staticmethod
    def _canvas_point(x: int, y: int) -> tuple[int, int]:
        return (
            max(0, min(CANVAS_SIZE - 1, int(x))),
            max(0, min(CANVAS_SIZE - 1, int(y))),
        )

    def _draw_dot(self, point: tuple[int, int]) -> None:
        radius = 10
        x, y = point
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            fill="white",
            outline="white",
        )
        self._pillow_draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=255
        )

    def _input_changed(self) -> None:
        self._clear_result_views()
        self._preview_photo = None
        self.preview_label.configure(image="", text="(after recognition)")
        if self._busy:
            self.status_var.set("Drawing changed. Training is in progress.")
        elif self._ready:
            self.status_var.set(
                "Drawing changed. Recognize, save an unassigned label, or queue a real batch sample."
            )

    def _clear_result_views(self) -> None:
        for variable in self.model_prediction_vars.values():
            variable.set("—")
        for row in V2_ROW_NAMES:
            self.v2_table.item(f"v2-{row}", values=(row, "—", "—"))
        for class_id in range(10):
            self.posterior_table.item(
                f"class-{class_id}", values=(class_id, "—", "—", "—")
            )
        for index, name in enumerate(FEATURE_NAMES):
            self.feature_table.item(
                f"feature-{index}", values=(name, "—", "—", "—", "—")
            )
        self.margin_var.set("BN factor margin: shown after recognition.")

    def _show_preview(self, X: np.ndarray) -> None:
        image = Image.fromarray(X.reshape(MODEL_SIZE, MODEL_SIZE))
        enlarged = image.resize(
            (MODEL_SIZE * 5, MODEL_SIZE * 5), Image.Resampling.NEAREST
        )
        self._preview_photo = ImageTk.PhotoImage(enlarged, master=self.root)
        self.preview_label.configure(image=self._preview_photo, text="")

    def _render_bn_explanation(self, model: Any, features: np.ndarray) -> None:
        details = _explanation_function()(model, features)
        top1 = int(details["top1"])
        top2 = int(details["top2"])
        prior = float(details["prior_contribution"])
        margin = float(details["score_margin"])
        decomposition = float(details["decomposition_sum"])
        names = tuple(details["names"])
        states = np.asarray(details["features"])
        factors = np.asarray(details["factor_contributions"], dtype=np.float64)
        parents = tuple(details["parent_states"])
        if (
            names != tuple(FEATURE_NAMES)
            or states.shape != (10,)
            or factors.shape != (10,)
            or len(parents) != 10
        ):
            raise ValueError("BN explanation returned an invalid feature layout")
        if (
            not np.all(np.isfinite(factors))
            or not np.isfinite(prior)
            or not np.isfinite(margin)
            or not np.isclose(prior + float(factors.sum()), margin, atol=1e-12, rtol=0.0)
            or not np.isclose(decomposition, margin, atol=1e-12, rtol=0.0)
        ):
            raise ValueError("BN log-factor contributions do not sum to the score margin")
        for index, (name, state, meaning) in enumerate(decode_feature_states(states)):
            parent = parents[index]
            if parent is None:
                parent_text = "—"
            elif name == "E":
                parent_text = f"C={int(parent)}"
            elif name == "J":
                parent_text = f"H={int(parent)}"
            else:
                parent_text = str(parent)
            self.feature_table.item(
                f"feature-{index}",
                values=(name, state, meaning, parent_text, f"{factors[index]:+.4f}"),
            )
        self.margin_var.set(
            f"BN log-joint margin (class {top1} − {top2}): {margin:+.6f} = "
            f"prior {prior:+.6f} + feature factors {float(factors.sum()):+.6f}."
        )

    def recognize(self) -> None:
        if not self._ready or self._busy or self._predicting:
            return
        X = prepare_model_input(self._drawing)
        v2_input = prepare_v2_input(self._drawing)
        if X is None or v2_input is None:
            self.status_var.set("Blank drawing. Draw a digit before recognizing.")
            return
        self._predicting = True
        self.recognize_button.configure(state=tk.DISABLED)
        self.save_button.configure(state=tk.DISABLED)
        self.queue_button.configure(state=tk.DISABLED)
        self.status_var.set("Predicting with legacy and V2 models…")
        self.root.update_idletasks()
        try:
            results = {
                name: predict_one(self.legacy_models[name], X) for name in MODEL_NAMES
            }
            v2_results: dict[str, int] = {}
            if self._v2_ready:
                feature_rows = _feature_rows_from_raw(v2_input, LOCKED_CUT)
                for row in V2_ROW_NAMES:
                    for architecture in ("NB", "BN"):
                        key = f"{row}__{architecture}"
                        prediction = np.asarray(self.v2_models[key].predict(feature_rows[row]))
                        if (prediction.shape != (1,) or prediction.dtype.kind not in "iu"
                                or not 0 <= int(prediction[0]) <= 9):
                            raise ValueError(f"{key} returned an invalid digit prediction")
                        v2_results[key] = int(prediction[0])
            for name, (label, _probabilities) in results.items():
                self.model_prediction_vars[name].set(str(label))
            for class_id in range(10):
                self.posterior_table.item(
                    f"class-{class_id}",
                    values=(
                        class_id,
                        f"{results['P-B'][1][class_id]:.6f}",
                        f"{results['P-C'][1][class_id]:.6f}",
                        f"{results['BN'][1][class_id]:.6f}",
                    ),
                )
            for row in V2_ROW_NAMES:
                self.v2_table.item(
                    f"v2-{row}",
                    values=(row, str(v2_results.get(f"{row}__NB", "—")),
                            str(v2_results.get(f"{row}__BN", "—"))),
                )
        except Exception as exc:
            self.status_var.set(f"Prediction failed: {type(exc).__name__}: {exc}")
        else:
            self._show_preview(X)
            try:
                self._render_bn_explanation(
                    self.legacy_models["BN"], extract_features(X)[0]
                )
            except Exception as exc:
                self.margin_var.set("BN factor explanation is unavailable.")
                self.status_var.set(
                    "All three predictions are ready; BN factor explanation "
                    f"unavailable: {type(exc).__name__}: {exc}"
                )
            else:
                self.status_var.set(
                    f"Legacy and {'ten V2' if self._v2_ready else 'no V2'} predictions are ready under "
                    f"{self.loaded_protocol or 'test fixture'}; probabilities are not calibrated confidence."
                )
        finally:
            self._predicting = False
            self.recognize_button.configure(
                state=tk.NORMAL if self._ready and not self._busy else tk.DISABLED
            )
            self.save_button.configure(state=tk.NORMAL if not self._busy else tk.DISABLED)
            self._update_batch_buttons()

    def save_labeled_sample(self) -> None:
        if self._busy or self._closing:
            return
        raw_label = self.manual_label_var.get().strip()
        if len(raw_label) != 1 or raw_label not in "0123456789":
            self.status_var.set("Enter a true digit label from 0 to 9 before saving.")
            return
        X = prepare_v2_input(self._drawing)
        if X is None:
            self.status_var.set("Blank drawing. Draw a digit before saving a labeled sample.")
            return
        label = int(raw_label)
        try:
            result = _manual_module().save_manual_sample(
                X, label, manual_dir=self.manual_dir
            )
            self.saved_manual_count = int(result["sample_count"])
            self._update_count_text()
            sample_hash = str(result["sample_id"])
            bundle = self.protocol_models.get(self.loaded_protocol or "")
            sample_metadata = {
                "schema_version": 1,
                "sample_hash": sample_hash,
                "created_utc": result["created_utc"],
                "batch_id": None,
                "session_id": None,
                "role": "unassigned",
                "transform_version": TRANSFORM_VERSION,
                "label_source": "user",
                "true_label": label,
                "model_version": (
                    bundle.metadata.get("model_version", V2_RUN_ID) if bundle else "models-unavailable"
                ),
                "train_cutoff": bundle.metadata.get("train_cutoff") if bundle else None,
                "prediction": None,
                "predicted_utc": None,
                "reviewed_utc": None,
                "true_label_status": "user-entered; unassigned; never prefilled from prediction",
            }
            metadata_path = _manual_root(self.manual_dir) / "ui_records" / f"{sample_hash}.json"
            if result.get("saved", True) and not metadata_path.exists():
                _atomic_local_json(metadata_path, sample_metadata)
            self.metadata_var.set(
                f"sample={sample_hash[:12]}…; batch=unknown; role=unassigned; "
                f"model={sample_metadata['model_version']}; cutoff={sample_metadata['train_cutoff']}; "
                f"true label=user:{label}; not used for fitting."
            )
            if result.get("saved", True):
                self.status_var.set(
                    f"Saved user true label {label}; role=unassigned. No model received the label and no refit occurred."
                )
            else:
                self.status_var.set(
                    f"This image is already saved. It remains unassigned and was not added to fitting."
                )
        except Exception as exc:
            self.status_var.set(
                f"Could not save manual sample: {type(exc).__name__}: {exc}"
            )

    def _pending_batch_path(self, batch: str) -> Path:
        return _manual_root(self.manual_dir) / "ui_pending" / f"{batch}.queue.json"

    def _read_pending_batch(self, batch: str) -> dict[str, Any] | None:
        path = self._pending_batch_path(batch)
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("batch_id") != batch or not isinstance(value.get("samples"), list):
            raise ValueError("local queued batch metadata is malformed")
        return value

    def _on_protocol_selected(self, _event: Any = None) -> None:
        self._clear_result_views()
        self.status_var.set("Protocol selected. Load selected protocol before prediction or capture.")

    def _on_batch_selected(self, _event: Any = None) -> None:
        batch = self.batch_var.get()
        if batch in ("B1", "B2", "B3", "B4"):
            self.target_batch = batch
            self._clear_result_views()
            self.status_var.set(f"Target {batch} selected; history must be loaded as of this batch.")
            self._update_batch_buttons()

    def queue_current_for_batch(self) -> None:
        """Persist the explicit user label as queued local data, outside model fitting."""

        if self._busy or self._closing:
            return
        value = self.manual_label_var.get().strip()
        if len(value) != 1 or value not in "0123456789":
            self.status_var.set("Enter the user's true digit label before queueing.")
            return
        label = int(value)
        batch = self.batch_var.get()
        session = self.session_var.get().strip()
        if batch not in ("B1", "B2", "B3", "B4") or not session:
            self.status_var.set("A real B1–B4 target and user session ID are required.")
            return
        teacher = self.protocol_models.get("teacher-only")
        history = self.protocol_models.get("teacher+history")
        if teacher is None or history is None or history.current_batch != batch:
            self.status_var.set(f"Load both protocols for {batch} before queueing.")
            return
        pixels = prepare_v2_input(self._drawing)
        if pixels is None:
            self.status_var.set("Blank drawing. Draw a digit before queueing.")
            return
        try:
            pending = self._read_pending_batch(batch)
            if pending and pending.get("status") != "queued":
                raise ValueError("this batch already entered prediction, scoring, or promotion")
            if pending and pending.get("session_id") != session:
                raise ValueError("all samples in one batch must share its original session ID")
            image = np.ascontiguousarray(pixels.reshape(28, 28), dtype=np.uint8)
            sample_hash = hashlib.sha256(image.tobytes(order="C")).hexdigest()
            if pending and any(item.get("sample_hash") == sample_hash for item in pending["samples"]):
                raise ValueError("this exact image is already queued in the selected batch")
            stored = _manual_module().save_manual_sample(pixels, label, manual_dir=self.manual_dir)
            if not stored.get("saved", True):
                raise ValueError("this image is already stored; redraw it before assigning a future role")
            created = stored["created_utc"]
            bundle = history
            pending = pending or {
                "schema_version": 1,
                "batch_id": batch,
                "session_id": session,
                "status": "queued",
                "transform_version": TRANSFORM_VERSION,
                "samples": [],
                "protocol_versions": {
                    "teacher-only": f"{V2_RUN_ID}|lock={LOCK_SHA256[:12]}",
                    "teacher+history": bundle.metadata.get("model_version", f"history-{batch}"),
                },
                "train_cutoffs": {
                    "teacher-only": teacher.metadata["train_cutoff"],
                    "teacher+history": bundle.metadata["train_cutoff"],
                },
            }
            pending["samples"].append({
                "sample_hash": sample_hash,
                "image_path": stored["image_path"],
                "created_utc": created,
                "label_source": "user",
                "true_label": label,
                "true_label_status": "user-entered; queued; awaits prediction archive and review",
                "role": "queued-validation" if batch != "B4" else "queued-locked-final",
            })
            _atomic_local_json(self._pending_batch_path(batch), pending)
            self._pending_batch = pending
            self.saved_manual_count = int(stored["sample_count"])
            self._update_count_text()
            self.metadata_var.set(
                f"sample={sample_hash[:12]}…; batch={batch}; role={pending['samples'][-1]['role']}; "
                f"session={session}; model versions/cutoffs recorded; true label=user:{label}; queued, not fitted."
            )
            self.status_var.set(f"Queued {batch} sample. It is not a training sample.")
        except Exception as exc:
            self.status_var.set(f"Could not queue batch sample: {type(exc).__name__}: {exc}")
        self._update_batch_buttons()

    def _rolling(self):
        manual_root = _manual_root(self.manual_dir)
        historical = _load_validated_b0_hashes(manual_root) if (manual_root / "roles_v2.json").is_file() else ()
        return v2_experiments.ManualRolling(_manual_root(self.manual_dir) / "rolling", historical_hashes=historical)

    def _rolling_models(self, batch: str) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
        teacher = self.protocol_models.get("teacher-only")
        history = self.protocol_models.get("teacher+history")
        if teacher is None or history is None or history.current_batch != batch:
            raise ValueError("both protocols must be loaded as of the selected batch")
        return (
            {"teacher-only": teacher.v2, "teacher+history": history.v2},
            {
                "teacher-only": f"{V2_RUN_ID}|lock={LOCK_SHA256[:12]}",
                "teacher+history": str(history.metadata.get("model_version", f"history-{batch}")),
            },
            {
                "teacher-only": str(teacher.metadata["train_cutoff"]),
                "teacher+history": str(history.metadata["train_cutoff"]),
            },
        )

    def archive_queued_batch(self) -> None:
        batch = self.batch_var.get()
        try:
            pending = self._read_pending_batch(batch)
            if not pending or pending.get("status") != "queued" or not pending.get("samples"):
                raise ValueError("no queued batch is ready for prediction")
            session = self.session_var.get().strip()
            if not session or session != pending.get("session_id"):
                raise ValueError("re-enter the true session ID saved with this batch")
            models, versions, cutoffs = self._rolling_models(batch)
            manual_root = _manual_root(self.manual_dir)
            images = []
            hashes = []
            for record in pending["samples"]:
                path = (manual_root / record["image_path"]).resolve(strict=True)
                if manual_root not in path.parents:
                    raise ValueError("queued image path escaped the local manual directory")
                with Image.open(path) as image:
                    pixels = np.asarray(image.convert("L"), dtype=np.uint8)
                if pixels.shape != (28, 28):
                    raise ValueError("queued image is not 28×28 grayscale")
                images.append(pixels.reshape(784))
                hashes.append(str(record["sample_hash"]))
            X = np.stack(images).astype(np.uint8, copy=False)
            created_utc = max(item["created_utc"] for item in pending["samples"])
            result = self._rolling().predict_batch(
                batch, X, hashes, models, versions, cutoffs,
                cut=LOCKED_CUT, session_id=session, transform_version=TRANSFORM_VERSION,
                created_utc=created_utc, final_selection_locked=(batch == "B4"),
            )
            pending["status"] = "predicted"
            pending["prediction_archive"] = result["prediction_archive"]
            pending["predicted_utc"] = result["predicted_utc"]
            _atomic_local_json(self._pending_batch_path(batch), pending)
            self.metadata_var.set(
                f"batch={batch}; role={result['role']}; all 20 predictions archived; "
                "user labels remain unscored."
            )
            self.status_var.set(f"Archived all 20 {batch} predictions; review labels, then score explicitly.")
        except Exception as exc:
            self.status_var.set(f"Prediction archive failed: {type(exc).__name__}: {exc}")
        self._update_batch_buttons()

    def score_queued_batch(self) -> None:
        batch = self.batch_var.get()
        try:
            pending = self._read_pending_batch(batch)
            if not pending or pending.get("status") != "predicted":
                raise ValueError("scoring requires archived predictions first")
            session = self.session_var.get().strip()
            if not session or session != pending.get("session_id"):
                raise ValueError("re-enter the true session ID before review and score")
            labels = np.asarray([item["true_label"] for item in pending["samples"]], dtype=np.int64)
            scores = self._rolling().score_batch(batch, labels, label_source="user")
            pending["status"] = "scored"
            pending["scored_utc"] = _utc_now()
            pending["aggregate_scores"] = scores
            _atomic_local_json(self._pending_batch_path(batch), pending)
            self.metadata_var.set(
                f"batch={batch}; role={'locked-final' if batch == 'B4' else 'validation'}; "
                "user labels reviewed; both protocols and ten models scored; no fitting occurred."
            )
            self.status_var.set("User labels scored for both protocols and all ten models.")
        except Exception as exc:
            self.status_var.set(f"User-label score failed: {type(exc).__name__}: {exc}")
        self._update_batch_buttons()

    def promote_queued_batch(self) -> None:
        batch = self.batch_var.get()
        if batch == "B4":
            self.status_var.set("B4 is locked-final and can never be promoted.")
            self._update_batch_buttons()
            return
        try:
            pending = self._read_pending_batch(batch)
            if not pending or pending.get("status") != "scored":
                raise ValueError("promotion needs completed user-label scores for both protocols")
            result = self._rolling().promote_batch(batch)
            pending["status"] = "promoted"
            pending["promoted_utc"] = result["promoted_utc"]
            pending["promoted_manifests"] = result["promoted_manifests"]
            _atomic_local_json(self._pending_batch_path(batch), pending)
            self.metadata_var.set(
                f"batch={batch}; role=train/promoted; true user labels preserved; "
                "one fixed carrier per protocol is available for later safe history fits."
            )
            self.status_var.set(f"{batch} promoted after both protocol archives were scored; reload for a later batch.")
        except Exception as exc:
            self.status_var.set(f"Promotion failed: {type(exc).__name__}: {exc}")
        self._update_batch_buttons()

    def _update_batch_buttons(self) -> None:
        batch = self.batch_var.get()
        try:
            pending = self._read_pending_batch(batch)
        except Exception:
            pending = None
        status = pending.get("status") if pending else None
        teacher = self.protocol_models.get("teacher-only")
        history = self.protocol_models.get("teacher+history")
        both_ready = teacher is not None and history is not None and history.current_batch == batch
        self.archive_button.configure(state=tk.NORMAL if status == "queued" and both_ready else tk.DISABLED)
        self.score_button.configure(state=tk.NORMAL if status == "predicted" else tk.DISABLED)
        self.promote_button.configure(
            state=tk.NORMAL if status == "scored" and batch in ("B1", "B2", "B3") else tk.DISABLED
        )

    def clear_drawing(self) -> None:
        self.canvas.delete("all")
        self.manual_label_var.set("")
        self._drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self._drawing)
        self._last_point = None
        self._clear_result_views()
        self._preview_photo = None
        self.preview_label.configure(image="", text="(after recognition)")
        if self._load_error:
            if self._ready:
                self.status_var.set(
                    f"Retraining failed; previous models remain active: {self._load_error}"
                )
            else:
                self.status_var.set(
                    f"Could not load or fit MNIST training data: {self._load_error}"
                )
        elif self._busy:
            self.status_var.set("Loading or retraining models…")
        elif self._ready:
            self.status_var.set(
                "Ready. Draw a digit, then recognize or save its true label."
            )
        else:
            self.status_var.set("Models are not ready.")

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="MNIST directory containing manifest.json and the four course IDX gzip files",
    )
    parser.add_argument(
        "--manual-dir",
        type=Path,
        default=None,
        help="manual sample directory (defaults to assignment2/manual)",
    )
    args = parser.parse_args(argv)
    root = tk.Tk()
    DigitDrawingApp(root, data_dir=args.data_dir, manual_dir=args.manual_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
