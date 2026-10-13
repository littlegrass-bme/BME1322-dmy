"""Read-only validation and reporting for saved V2 evaluation artifacts.

This module never trains a model and never reads the official data source or
manual sample directory. It recomputes metrics from saved ``y_true`` and
``y_pred`` arrays, compares them with ``results.json``, and can render a
Markdown report after the registered runs are complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from assignment2.research_v2.evaluation import metrics


EXPECTED_ROWS = ("N0", "N1", "N1+G", "N1+Q", "N1+G+Q")
EXPECTED_ROW_COLUMNS = {
    "N0": tuple(range(10)),
    "N1": tuple(range(10)),
    "N1+G": tuple(range(11)),
    "N1+Q": tuple(range(10)) + (11,),
    "N1+G+Q": tuple(range(12)),
}
EXPECTED_ARCHITECTURES = ("NB", "BN")
EXPECTED_FOLDS = tuple(range(6))
METRIC_KEYS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
PERMUTATION_GROUPS = ("C+E", "H+J", "G", "Q")
PERMUTATION_SEED = 2026
PERMUTATION_REPEATS = 5
class ArtifactValidationError(ValueError):
    """Raised when a saved evaluation cannot be tied to its recorded run."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Use experiments.py's canonical JSON encoding for config verification."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def current_source_hashes(source_root: str | Path) -> dict[str, str]:
    """Match the experiment runner's flat ``research_v2/*.py`` source map."""
    root = Path(source_root).resolve()
    return {path.name: sha256_file(path) for path in sorted(root.glob("*.py"))}


def _validate_config(config: object, *, source_root: str | Path | None) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ArtifactValidationError("results.json has no config object")
    recorded_hash = config.get("config_sha256")
    if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
        raise ArtifactValidationError("config_sha256 is missing or malformed")
    unsigned = {key: value for key, value in config.items() if key != "config_sha256"}
    if sha256_json(unsigned) != recorded_hash:
        raise ArtifactValidationError("config_sha256 does not match the saved config")

    sources = config.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        raise ArtifactValidationError("config has no source_sha256 map")
    if any(
        not isinstance(name, str)
        or not isinstance(digest, str)
        or len(digest) != 64
        for name, digest in sources.items()
    ):
        raise ArtifactValidationError("source_sha256 map is malformed")
    data_hashes = config.get("data_sha256")
    if not isinstance(data_hashes, dict) or not data_hashes:
        raise ArtifactValidationError("config has no data_sha256 map")
    if any(
        not isinstance(name, str)
        or not name
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest.lower())
        for name, digest in data_hashes.items()
    ):
        raise ArtifactValidationError("data_sha256 map is malformed")
    if source_root is not None:
        actual_sources = current_source_hashes(source_root)
        if actual_sources != sources:
            missing = sorted(set(sources) - set(actual_sources))
            added = sorted(set(actual_sources) - set(sources))
            changed = sorted(
                name
                for name in set(sources) & set(actual_sources)
                if sources[name] != actual_sources[name]
            )
            raise ArtifactValidationError(
                "current source hashes differ from run config "
                f"(missing={missing}, added={added}, changed={changed})"
            )
    return config


def _assert_same(expected: Any, actual: Any, path: str = "metrics") -> None:
    """Compare saved JSON metrics with a deterministic recomputation."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ArtifactValidationError(f"{path} keys differ from recomputed metrics")
        for key in expected:
            _assert_same(expected[key], actual[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ArtifactValidationError(f"{path} length differs from recomputed metrics")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _assert_same(left, right, f"{path}[{index}]")
        return
    if expected is None or actual is None:
        if expected is not actual:
            raise ArtifactValidationError(f"{path} differs from recomputed metrics")
        return
    if isinstance(expected, bool) or isinstance(actual, bool):
        if expected is not actual:
            raise ArtifactValidationError(f"{path} differs from recomputed metrics")
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not math.isclose(float(expected), float(actual), rel_tol=1e-12, abs_tol=1e-12):
            raise ArtifactValidationError(f"{path} differs from recomputed metrics")
        return
    if expected != actual:
        raise ArtifactValidationError(f"{path} differs from recomputed metrics")


def _safe_artifact_path(run_dir: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ArtifactValidationError("prediction artifact path is missing")
    candidate = (run_dir / relative).resolve()
    try:
        candidate.relative_to(run_dir.resolve())
    except ValueError as exc:
        raise ArtifactValidationError("prediction artifact escapes the run directory") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".npz":
        raise ArtifactValidationError(f"prediction artifact is missing or not NPZ: {relative}")
    return candidate


def _resolve_run_results(
    repository_root: Path,
    run_value: str | Path | None,
    *,
    stage: str,
) -> Path | None:
    """Resolve an explicitly selected unique run, without guessing a run ID."""
    if run_value is None:
        return None
    selected = Path(run_value)
    if not selected.is_absolute():
        selected = repository_root / selected
    selected = selected.resolve()
    try:
        selected.relative_to(repository_root.resolve())
    except ValueError as exc:
        raise ValueError("selected run must stay inside repository_root") from exc
    if selected.is_dir():
        if stage == "official_final":
            selected = selected / "official_test" / "results.json"
        else:
            selected = selected / "results.json"
    selected = selected.resolve()
    try:
        selected.relative_to(repository_root.resolve())
    except ValueError as exc:
        raise ValueError("selected results path must stay inside repository_root") from exc
    if stage == "official_final" and selected.parent.name != "official_test":
        raise ValueError("official-final results must be inside the selected run's official_test directory")
    if not selected.is_file():
        raise FileNotFoundError(selected)
    return selected


def _load_prediction(run_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    artifact_path = _safe_artifact_path(run_dir, entry.get("predictions"))
    artifact_hash = sha256_file(artifact_path)
    expected_hash = entry.get("predictions_sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ArtifactValidationError(
            f"prediction artifact has no valid saved SHA256: {artifact_path.name}"
        )
    if expected_hash != artifact_hash:
        raise ArtifactValidationError(
            f"prediction hash mismatch for {artifact_path.name}"
        )
    try:
        with np.load(artifact_path, allow_pickle=False) as archive:
            if "y_true" not in archive or "y_pred" not in archive:
                raise ArtifactValidationError(
                    f"{artifact_path.name} must contain y_true and y_pred"
                )
            y_true = np.asarray(archive["y_true"])
            y_pred = np.asarray(archive["y_pred"])
            indices = np.asarray(archive["indices"]) if "indices" in archive else None
    except (OSError, ValueError, KeyError) as exc:
        if isinstance(exc, ArtifactValidationError):
            raise
        raise ArtifactValidationError(f"cannot read {artifact_path.name}: {exc}") from exc
    try:
        recomputed = metrics(y_true, y_pred)
    except (TypeError, ValueError) as exc:
        raise ArtifactValidationError(
            f"invalid labels in {artifact_path.name}: {exc}"
        ) from exc
    saved_metrics = entry.get("metrics")
    if not isinstance(saved_metrics, dict):
        raise ArtifactValidationError(f"{artifact_path.name} has no saved metrics entry")
    _assert_same(saved_metrics, recomputed)
    if int(entry.get("validation_n", entry.get("metrics", {}).get("n", -1))) != len(y_true):
        raise ArtifactValidationError(f"sample count differs for {artifact_path.name}")
    if indices is not None:
        if (
            indices.ndim != 1
            or len(indices) != len(y_true)
            or indices.dtype.kind not in "iu"
            or len(np.unique(indices)) != len(indices)
        ):
            raise ArtifactValidationError(f"indices are malformed for {artifact_path.name}")
    return {
        "entry": entry,
        "artifact": artifact_path,
        "artifact_sha256": artifact_hash,
        "hash_recorded": expected_hash is not None,
        "y_true": y_true.astype(np.int64, copy=False),
        "y_pred": y_pred.astype(np.int64, copy=False),
        "indices": indices,
        "metrics": recomputed,
    }


def _validate_permutation(entry: dict[str, Any], *, required: bool) -> None:
    """Validate the saved, validation-only five-repeat permutation summary."""
    item = entry.get("permutation")
    if not required:
        if item is not None:
            raise ArtifactValidationError(
                "permutation summaries are registered only for teacher N1+G+Q rows"
            )
        return
    if not isinstance(item, dict):
        raise ArtifactValidationError("teacher N1+G+Q rows need saved grouped permutation")
    seed = item.get("seed")
    repeats = item.get("repeats")
    if isinstance(seed, bool) or seed != PERMUTATION_SEED:
        raise ArtifactValidationError("grouped permutation must use seed=2026")
    if isinstance(repeats, bool) or repeats != PERMUTATION_REPEATS:
        raise ArtifactValidationError("grouped permutation must use five repeats")
    baseline = item.get("baseline_accuracy")
    saved_accuracy = entry.get("metrics", {}).get("accuracy")
    if (
        not isinstance(baseline, (int, float))
        or isinstance(baseline, bool)
        or not math.isfinite(float(baseline))
        or not math.isclose(
            float(baseline), float(saved_accuracy), rel_tol=1e-12, abs_tol=1e-12
        )
    ):
        raise ArtifactValidationError(
            "permutation baseline does not match the saved N1+G+Q validation accuracy"
        )
    groups = item.get("groups")
    if not isinstance(groups, dict) or set(groups) != set(PERMUTATION_GROUPS):
        raise ArtifactValidationError("grouped permutation must contain C+E, H+J, G and Q")
    for name in PERMUTATION_GROUPS:
        values = groups[name]
        if not isinstance(values, dict):
            raise ArtifactValidationError(f"permutation group {name} is malformed")
        drops = values.get("drops")
        if not isinstance(drops, list) or len(drops) != PERMUTATION_REPEATS:
            raise ArtifactValidationError(f"permutation group {name} must save five drops")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not -1.0 <= float(value) <= 1.0
            for value in drops
        ):
            raise ArtifactValidationError(f"permutation group {name} contains invalid drops")
        mean = values.get("accuracy_drop_mean")
        standard_deviation = values.get("accuracy_drop_std")
        expected_mean = float(np.mean(drops))
        expected_sd = float(np.std(drops, ddof=0))
        if (
            isinstance(mean, bool)
            or not isinstance(mean, (int, float))
            or not math.isfinite(float(mean))
            or not math.isclose(float(mean), expected_mean, rel_tol=1e-12, abs_tol=1e-12)
            or isinstance(standard_deviation, bool)
            or not isinstance(standard_deviation, (int, float))
            or not math.isfinite(float(standard_deviation))
            or not math.isclose(
                float(standard_deviation), expected_sd, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise ArtifactValidationError(
                f"permutation group {name} summary differs from its five saved drops"
            )
    interpretation = item.get("interpretation")
    if not isinstance(interpretation, str) or "not causal" not in interpretation.lower():
        raise ArtifactValidationError("permutation interpretation must disclaim causal meaning")


def load_run(
    results_path: str | Path,
    *,
    stage: str,
    source_root: str | Path | None = None,
    require_full_splits: bool = True,
) -> dict[str, Any]:
    """Read one completed result JSON and verify all listed prediction arrays.

    ``source_root`` enables exact comparison with the run's stored source map.
    Production report rendering passes the current V2 source directory. Tests
    can point it to a temporary fixture tree. A compact test fixture may set
    ``require_full_splits=False``; report rendering never does.
    """
    path = Path(results_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
        raise ArtifactValidationError("results.json must contain a results list")
    config = _validate_config(raw.get("config"), source_root=source_root)

    if config.get("alpha") != 1:
        raise ArtifactValidationError("registered runs must use alpha=1")
    if config.get("data_protocol") != "teacher-only":
        raise ArtifactValidationError("teacher artifacts must use the teacher-only protocol")
    row_config = config.get("rows")
    if not isinstance(row_config, dict) or set(row_config) != set(EXPECTED_ROWS):
        raise ArtifactValidationError("config rows do not match the five registered rows")
    normalized_rows = {
        name: tuple(columns) if isinstance(columns, list) else columns
        for name, columns in row_config.items()
    }
    if normalized_rows != EXPECTED_ROW_COLUMNS:
        raise ArtifactValidationError("config feature columns differ from the registered ablations")
    if stage == "teacher_development":
        if config.get("seed") != 2026 or raw.get("smoke") is not False:
            raise ArtifactValidationError("teacher_development is not the registered full run")
        if config.get("optional_gq") is not False or config.get("optional_hstar") is not False:
            raise ArtifactValidationError("optional structures must remain disabled in this run")
        if config.get("config_sha256") != raw.get("config", {}).get("config_sha256"):
            raise ArtifactValidationError("teacher development config hash is inconsistent")
    elif stage == "official_final":
        if config.get("seed") != 2026:
            raise ArtifactValidationError("official final must use seed=2026")
        if config.get("optional_gq", False) is not False or config.get("optional_hstar", False) is not False:
            raise ArtifactValidationError("optional structures must remain disabled in the official final")
        prior = config.get("prior_official_test_use", "")
        if "frozen v1" not in prior.lower() or "not historically unseen" not in prior.lower():
            raise ArtifactValidationError(
                "official final must disclose the frozen v1 official-test history"
            )
        selection = config.get("selection", {})
        if config.get("cut") not in (0.20, 0.35) or selection.get("chosen") != config.get("cut"):
            raise ArtifactValidationError("official final cut must match its locked inner selection")
    else:
        raise ValueError("stage must be teacher_development or official_final")

    if stage == "official_final":
        if path.parent.name != "official_test":
            raise ArtifactValidationError(
                "official-final results.json must be inside the run's official_test directory"
            )
        run_dir = path.parent.parent
        prediction_dir = path.parent
    else:
        run_dir = path.parent
        prediction_dir = run_dir
    loaded: list[dict[str, Any]] = []
    keys: set[tuple[int | None, str, str]] = set()
    for entry in raw["results"]:
        if not isinstance(entry, dict):
            raise ArtifactValidationError("each results row must be an object")
        row = entry.get("row")
        architecture = entry.get("architecture")
        fold = entry.get("fold")
        if row not in EXPECTED_ROWS or architecture not in EXPECTED_ARCHITECTURES:
            raise ArtifactValidationError("unregistered row or architecture in results")
        expected_role = (
            "outer development validation"
            if stage == "teacher_development"
            else "locked official final"
        )
        if entry.get("domain") != "teacher" or entry.get("role") != expected_role:
            raise ArtifactValidationError("result domain/role does not match its registered evaluation stage")
        if stage == "teacher_development":
            if isinstance(fold, bool) or fold not in EXPECTED_FOLDS:
                raise ArtifactValidationError("teacher result row needs fold 0 through 5")
        elif fold is not None:
            raise ArtifactValidationError("official final result rows cannot carry outer folds")
        key = (fold, row, architecture)
        if key in keys:
            raise ArtifactValidationError(f"duplicate result row: {key}")
        keys.add(key)
        record = _load_prediction(prediction_dir, entry)
        for timing_name in ("fit_seconds", "predict_seconds"):
            timing_value = entry.get(timing_name)
            if (
                isinstance(timing_value, bool)
                or not isinstance(timing_value, (int, float))
                or not math.isfinite(float(timing_value))
                or float(timing_value) < 0.0
            ):
                raise ArtifactValidationError(
                    f"{timing_name} must be a finite nonnegative number"
                )
        _validate_permutation(
            entry,
            required=(stage == "teacher_development" and row == "N1+G+Q"),
        )
        loaded.append(record)

    if stage == "teacher_development":
        expected = {
            (fold, row, architecture)
            for fold in EXPECTED_FOLDS
            for row in EXPECTED_ROWS
            for architecture in EXPECTED_ARCHITECTURES
        }
        if keys != expected:
            raise ArtifactValidationError("teacher run does not contain all 6×5×2 result rows")
        selections = raw.get("selections")
        if (
            not isinstance(selections, list)
            or len(selections) != len(EXPECTED_FOLDS)
            or any(not isinstance(item, dict) for item in selections)
            or {item.get("fold") for item in selections} != set(EXPECTED_FOLDS)
        ):
            raise ArtifactValidationError("teacher run needs one inner selection per fold")
        selected_cuts = {}
        for selection in selections:
            fold = selection["fold"]
            cut = selection.get("chosen")
            if isinstance(fold, bool) or fold not in EXPECTED_FOLDS or cut not in (0.20, 0.35):
                raise ArtifactValidationError("inner selection used an unregistered G cut")
            selected_cuts[int(fold)] = float(cut)
            if require_full_splits and (
                int(selection.get("fit_n", -1)) != 40_000
                or int(selection.get("validation_n", -1)) != 10_000
            ):
                raise ArtifactValidationError(
                    "each inner selection must use 40k train / 10k validation"
                )
        fold_indices: dict[int, np.ndarray] = {}
        for fold in EXPECTED_FOLDS:
            fold_records = [item for item in loaded if int(item["entry"]["fold"]) == fold]
            reference = fold_records[0]
            if reference["indices"] is None:
                raise ArtifactValidationError("teacher predictions must carry split indices")
            for item in fold_records[1:]:
                if item["indices"] is None or not np.array_equal(
                    reference["indices"], item["indices"]
                ):
                    raise ArtifactValidationError(
                        "rows within a fold do not share the same validation indices"
                    )
                if not np.array_equal(reference["y_true"], item["y_true"]):
                    raise ArtifactValidationError(
                        "rows within a fold do not share the same validation labels"
                    )
            fold_indices[fold] = reference["indices"]
            for item in fold_records:
                entry = item["entry"]
                if float(entry.get("cut", -1)) != selected_cuts[fold]:
                    raise ArtifactValidationError(
                        "outer row cut differs from its inner selection"
                    )
        if require_full_splits:
            for item in loaded:
                entry = item["entry"]
                fold = int(entry["fold"])
                if len(item["y_true"]) != 10_000 or int(entry.get("fit_n", -1)) != 50_000:
                    raise ArtifactValidationError("each teacher fold must be 50k fit / 10k validation")
                if int(entry.get("validation_n", -1)) != 10_000:
                    raise ArtifactValidationError("teacher validation_n must equal 10,000")
            all_indices = np.concatenate([fold_indices[f] for f in EXPECTED_FOLDS])
            if len(np.unique(all_indices)) != 60_000 or set(all_indices.tolist()) != set(range(60_000)):
                raise ArtifactValidationError("outer folds are not a disjoint partition of 60,000 rows")
    else:
        expected = {(None, row, architecture) for row in EXPECTED_ROWS for architecture in EXPECTED_ARCHITECTURES}
        if keys != expected:
            raise ArtifactValidationError("official final lacks one or more registered row/model pairs")
        reference_truth = loaded[0]["y_true"]
        if any(not np.array_equal(reference_truth, item["y_true"]) for item in loaded[1:]):
            raise ArtifactValidationError(
                "official-final rows do not share the same truth labels"
            )
        if require_full_splits:
            for item in loaded:
                if len(item["y_true"]) != 10_000:
                    raise ArtifactValidationError("official final arrays must contain 10,000 labels")
        lock_path = run_dir / "final_lock.json"
        if not lock_path.is_file():
            raise ArtifactValidationError("official final is missing its unique-run final_lock.json")
        lock_bytes = lock_path.read_bytes()
        lock_sha256 = hashlib.sha256(lock_bytes).hexdigest()
        if raw.get("lock_sha256") != lock_sha256:
            raise ArtifactValidationError("official-final result does not match its final lock hash")
        try:
            lock = json.loads(lock_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactValidationError("final_lock.json is not valid UTF-8 JSON") from exc
        if not isinstance(lock, dict) or lock.get("config_sha256") != config.get("config_sha256"):
            raise ArtifactValidationError("official-final config differs from final_lock.json")
        expected_model_keys = {
            f"{row}__{architecture}"
            for row in EXPECTED_ROWS
            for architecture in EXPECTED_ARCHITECTURES
        }
        locked_models = lock.get("models")
        if not isinstance(locked_models, dict) or set(locked_models) != expected_model_keys:
            raise ArtifactValidationError("final lock does not contain all ten registered model timings")
        for item in loaded:
            entry = item["entry"]
            model_key = f"{entry['row']}__{entry['architecture']}"
            lock_entry = locked_models[model_key]
            fit_seconds = lock_entry.get("fit_seconds") if isinstance(lock_entry, dict) else None
            if (
                isinstance(fit_seconds, bool)
                or not isinstance(fit_seconds, (int, float))
                or not math.isfinite(float(fit_seconds))
                or float(fit_seconds) < 0.0
                or not math.isclose(
                    float(entry.get("fit_seconds", -1.0)),
                    float(fit_seconds),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ArtifactValidationError(
                    f"{model_key} full-training fit_seconds differs from final_lock.json"
                )

    by_key = {
        (item["entry"].get("fold"), item["entry"]["row"], item["entry"]["architecture"]): item
        for item in loaded
    }
    return {
        "stage": stage,
        "path": path,
        "run_dir": run_dir,
        "results_sha256": sha256_file(path),
        "config": config,
        "payload": raw,
        "records": loaded,
        "by_key": by_key,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def _mean_sd(values: list[float | None]) -> str:
    if not values or any(value is None for value in values):
        return "NA"
    numbers = np.asarray(values, dtype=np.float64)
    return f"{np.mean(numbers):.4f} ± {np.std(numbers, ddof=0):.4f}"


def _md_link(path: Path, base_dir: Path, label: str) -> str:
    rel = path.resolve().relative_to(base_dir.resolve()).as_posix()
    return f"[{label}]({rel})"


def _metric_table(run: dict[str, Any]) -> str:
    lines = [
        "| Registered row | Model | Folds | Accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in EXPECTED_ROWS:
        for architecture in EXPECTED_ARCHITECTURES:
            entries = [run["by_key"][(fold, row, architecture)]["metrics"] for fold in EXPECTED_FOLDS]
            summaries = {
                key: _mean_sd([item.get(key) for item in entries]) for key in METRIC_KEYS
            }
            lines.append(
                f"| {row} | {architecture} | 6 | {summaries['accuracy']} | "
                f"{summaries['macro_precision']} | {summaries['macro_recall']} | {summaries['macro_f1']} |"
            )
    return "\n".join(lines)


def _difference(left: dict[str, Any], right: dict[str, Any], key: str) -> float | None:
    first = left.get(key)
    second = right.get(key)
    if first is None or second is None:
        return None
    return float(first) - float(second)


def _paired_difference_table(run: dict[str, Any]) -> str:
    """Summarize paired outer-fold differences without treating folds as tests."""
    lines = [
        "Paired fold differences use the same validation indices, labels, and selected cut. "
        "They are descriptive development summaries, not an independent test or significance claim.",
        "",
        "**Row effect relative to N1 (same architecture)**",
        "",
        "| Row | Model | Δ Accuracy | Δ Macro F1 |",
        "|---|---|---:|---:|",
    ]
    for row in EXPECTED_ROWS:
        for architecture in EXPECTED_ARCHITECTURES:
            accuracy_deltas: list[float | None] = []
            f1_deltas: list[float | None] = []
            for fold in EXPECTED_FOLDS:
                current = run["by_key"][(fold, row, architecture)]["metrics"]
                baseline = run["by_key"][(fold, "N1", architecture)]["metrics"]
                accuracy_deltas.append(_difference(current, baseline, "accuracy"))
                f1_deltas.append(_difference(current, baseline, "macro_f1"))
            lines.append(
                f"| {row} | {architecture} | {_mean_sd(accuracy_deltas)} | "
                f"{_mean_sd(f1_deltas)} |"
            )
    lines.extend(
        [
            "",
            "**Fixed SmallBN minus categorical NB (same feature row and fold)**",
            "",
            "| Row | Δ Accuracy (BN − NB) | Δ Macro F1 (BN − NB) |",
            "|---|---:|---:|",
        ]
    )
    for row in EXPECTED_ROWS:
        accuracy_deltas = []
        f1_deltas = []
        for fold in EXPECTED_FOLDS:
            bn = run["by_key"][(fold, row, "BN")]["metrics"]
            nb = run["by_key"][(fold, row, "NB")]["metrics"]
            accuracy_deltas.append(_difference(bn, nb, "accuracy"))
            f1_deltas.append(_difference(bn, nb, "macro_f1"))
        lines.append(
            f"| {row} | {_mean_sd(accuracy_deltas)} | {_mean_sd(f1_deltas)} |"
        )
    return "\n".join(lines)


def _final_difference_table(run: dict[str, Any]) -> str:
    """Show single locked-set contrasts without fold-spread language."""
    lines = [
        "These are direct differences on the same locked official-test examples; the set is used once after all choices were frozen.",
        "",
        "| Row | Model | Δ Accuracy vs same-model N1 | Δ Macro F1 vs same-model N1 |",
        "|---|---|---:|---:|",
    ]
    for row in EXPECTED_ROWS:
        for architecture in EXPECTED_ARCHITECTURES:
            current = run["by_key"][(None, row, architecture)]["metrics"]
            baseline = run["by_key"][(None, "N1", architecture)]["metrics"]
            lines.append(
                f"| {row} | {architecture} | "
                f"{_fmt(_difference(current, baseline, 'accuracy'), 6)} | "
                f"{_fmt(_difference(current, baseline, 'macro_f1'), 6)} |"
            )
    lines.extend(
        [
            "",
            "| Row | Δ Accuracy (BN − NB) | Δ Macro F1 (BN − NB) |",
            "|---|---:|---:|",
        ]
    )
    for row in EXPECTED_ROWS:
        bn = run["by_key"][(None, row, "BN")]["metrics"]
        nb = run["by_key"][(None, row, "NB")]["metrics"]
        lines.append(
            f"| {row} | {_fmt(_difference(bn, nb, 'accuracy'), 6)} | "
            f"{_fmt(_difference(bn, nb, 'macro_f1'), 6)} |"
        )
    return "\n".join(lines)


def _fold_artifact_table(run: dict[str, Any], base_dir: Path) -> str:
    lines = [
        "| Fold | Row | Model | Accuracy | Macro F1 | Δ Acc vs N1 | Δ Macro F1 vs N1 | Fit s | Predict s | Prediction/CM source | NPZ SHA256 | Stored hash check |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for fold in EXPECTED_FOLDS:
        for row in EXPECTED_ROWS:
            for architecture in EXPECTED_ARCHITECTURES:
                item = run["by_key"][(fold, row, architecture)]
                entry = item["entry"]
                baseline_metrics = run["by_key"][(fold, "N1", architecture)]["metrics"]
                hash_status = "recorded and matched" if item["hash_recorded"] else "computed; no stored reference"
                link = _md_link(item["artifact"], base_dir, item["artifact"].name)
                lines.append(
                f"| {fold} | {row} | {architecture} | {_fmt(item['metrics']['accuracy'])} | "
                f"{_fmt(item['metrics']['macro_f1'])} | "
                f"{_fmt(_difference(item['metrics'], baseline_metrics, 'accuracy'))} | "
                f"{_fmt(_difference(item['metrics'], baseline_metrics, 'macro_f1'))} | "
                f"{_fmt(entry.get('fit_seconds'))} | "
                f"{_fmt(entry.get('predict_seconds'))} | {link} | `{item['artifact_sha256']}` | {hash_status} |"
                )
    return "\n".join(lines)


def _pooled_details(run: dict[str, Any], base_dir: Path, *, stage: str) -> str:
    lines: list[str] = []
    folds: tuple[int | None, ...] = EXPECTED_FOLDS if stage == "teacher_development" else (None,)
    label = "six-fold pooled out-of-fold predictions" if stage == "teacher_development" else "locked official-test predictions"
    for row in EXPECTED_ROWS:
        for architecture in EXPECTED_ARCHITECTURES:
            items = [run["by_key"][(fold, row, architecture)] for fold in folds]
            y_true = np.concatenate([item["y_true"] for item in items])
            y_pred = np.concatenate([item["y_pred"] for item in items])
            pooled = metrics(y_true, y_pred)
            lines.extend(
                [
                    f"<details><summary>{row} / {architecture}: {label}; pooled confusion matrix and per-class metrics</summary>",
                    "",
                    "Confusion matrix orientation: true labels are rows, predictions are columns.",
                    "",
                    "| True \\ Pred | " + " | ".join(str(i) for i in range(10)) + " |",
                    "|---|" + "---:|" * 10,
                ]
            )
            for class_id, row_values in enumerate(pooled["confusion_matrix"]):
                lines.append(f"| {class_id} | " + " | ".join(str(v) for v in row_values) + " |")
            lines.extend(
                [
                    "",
                    "| Label | Support | Precision | Recall | F1 |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for class_metric in pooled["per_class"]:
                lines.append(
                    f"| {class_metric['label']} | {class_metric['support']} | "
                    f"{_fmt(class_metric['precision'])} | {_fmt(class_metric['recall'])} | "
                    f"{_fmt(class_metric['f1'])} |"
                )
            artifact_links = ", ".join(
                _md_link(item["artifact"], base_dir, f"fold {item['entry'].get('fold', 'final')}")
                for item in items
            )
            lines.extend(["", f"Saved per-fold prediction arrays: {artifact_links}", "", "</details>", ""])
    return "\n".join(lines)


def _selection_section(run: dict[str, Any], *, stage: str) -> str:
    if stage == "teacher_development":
        selections = sorted(run["payload"].get("selections", []), key=lambda item: item["fold"])
        lines = [
            "| Outer fold | Chosen cap-ratio cut | Inner train n | Inner validation n | Selection rule |",
            "|---:|---:|---:|---:|---|",
        ]
        for item in selections:
            lines.append(
                f"| {item['fold']} | {item['chosen']:.2f} | {item.get('fit_n', 'NA')} | "
                f"{item.get('validation_n', 'NA')} | mean inner NB/BN G+Q accuracy; tie .20 |"
            )
        return "\n".join(lines)
    selection = run["config"].get("selection", {})
    scores = selection.get("scores", {})
    lines = [
        f"Final locked cap-ratio cut: **{run['config'].get('cut', 'NA')}**.",
        "",
        f"Selection record: `{json.dumps(selection, ensure_ascii=False, sort_keys=True)}`.",
    ]
    if scores:
        lines.extend(["", "Candidate inner scores:", "", "| Cut | NB accuracy | BN accuracy | Mean accuracy |", "|---:|---:|---:|---:|"])
        for cut, values in sorted(scores.items(), key=lambda pair: float(pair[0])):
            lines.append(
                f"| {cut} | {_fmt(values.get('nb_accuracy'))} | {_fmt(values.get('bn_accuracy'))} | "
                f"{_fmt(values.get('mean_accuracy'))} |"
            )
    return "\n".join(lines)


def _validity_section(run: dict[str, Any], *, stage: str) -> str:
    validity = run["payload"].get("validity")
    if not isinstance(validity, dict):
        return "Feature validity counts are not present in the saved result metadata."
    total = 60_000 if stage == "teacher_development" else 10_000
    lines = [
        "| Geometry cut | Feature | Valid count | Unavailable count | Valid rate |",
        "|---:|---|---:|---:|---:|",
    ]
    for cut, columns in sorted(validity.items(), key=lambda pair: float(pair[0])):
        for feature in ("G", "Q"):
            values = columns.get(feature)
            if not isinstance(values, dict):
                continue
            valid = int(values.get("valid", 0))
            unavailable = int(values.get("unavailable", 0))
            denominator = valid + unavailable
            rate = f"{valid / denominator:.4%}" if denominator else "NA"
            if denominator != total:
                rate += f" (counts total {denominator}, expected {total})"
            lines.append(f"| {cut} | {feature} | {valid} | {unavailable} | {rate} |")
    return "\n".join(lines)


def _permutation_section(run: dict[str, Any]) -> str:
    groups: dict[str, list[tuple[float, float]]] = {}
    for fold in EXPECTED_FOLDS:
        for architecture in EXPECTED_ARCHITECTURES:
            item = run["by_key"][(fold, "N1+G+Q", architecture)]["entry"].get("permutation")
            if not isinstance(item, dict):
                continue
            for name, values in item.get("groups", {}).items():
                groups.setdefault(f"{architecture}:{name}", []).append(
                    (float(values["accuracy_drop_mean"]), float(values["accuracy_drop_std"]))
                )
    if not groups:
        return "Grouped permutation artifacts are absent; no contribution values are reported."
    lines = [
        "The values below summarize predictive dependence after joint permutation without refitting. "
        "Each outer validation fold uses seed 2026 and five repeats. Permutation breaks a group's joint relation to the remaining features; it is not causal importance.",
        "",
        "| Architecture / group | Folds | Mean accuracy drop across fold means | SD across fold means | Mean within-fold permutation SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, values in sorted(groups.items()):
        means = np.asarray([pair[0] for pair in values])
        within_fold_sd = np.asarray([pair[1] for pair in values])
        lines.append(
            f"| {group} | {len(values)} | {np.mean(means):.6f} | {np.std(means, ddof=0):.6f} | "
            f"{np.mean(within_fold_sd):.6f} |"
        )
    return "\n".join(lines)


def _runtime_section(run: dict[str, Any], base_dir: Path) -> str:
    timing = run["payload"].get("timing", {})
    extraction_path = run["path"].parent / "extraction.json"
    machine = processor = batch_size = "not recorded"
    if extraction_path.is_file():
        try:
            extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
            machine = extraction.get("machine", machine)
            processor = extraction.get("processor", processor)
            batch_size = extraction.get("batch_size", batch_size)
            timing = extraction.get("timing", timing)
        except (OSError, json.JSONDecodeError):
            machine = "extraction.json unreadable"
    lines = [
        f"Machine: `{machine}`; processor: `{processor}`; extraction batch size: `{batch_size}`.",
        "",
        "| Stage | Seconds |",
        "|---|---:|",
    ]
    for name, seconds in sorted(timing.items()):
        if isinstance(seconds, (int, float)):
            lines.append(f"| {name} | {float(seconds):.6f} |")
    result_times = [item["entry"] for item in run["records"]]
    if result_times:
        fit = [float(entry["fit_seconds"]) for entry in result_times if "fit_seconds" in entry]
        predict = [float(entry["predict_seconds"]) for entry in result_times if "predict_seconds" in entry]
        if fit:
            lines.append(f"| model fit mean ± population SD | {np.mean(fit):.6f} ± {np.std(fit):.6f} |")
        if predict:
            lines.append(f"| model prediction mean ± population SD | {np.mean(predict):.6f} ± {np.std(predict):.6f} |")
    if extraction_path.is_file():
        lines.append("")
        lines.append(f"Extraction details: {_md_link(extraction_path, base_dir, 'extraction.json')}.")
    return "\n".join(lines)


def _hash_section(run: dict[str, Any], base_dir: Path) -> str:
    config = run["config"]
    result_link = _md_link(run["path"], base_dir, "results.json")
    lines = [
        f"- Saved result JSON: {result_link}; SHA256 `{run['results_sha256']}`.",
        f"- Canonical config SHA256: `{config['config_sha256']}`.",
        "- Recorded source SHA256 values (full values remain in the linked run JSON):",
    ]
    for name, digest in sorted(config["source_sha256"].items()):
        relative = f"research_v2/{name}"
        lines.append(f"  - [`{name}`]({relative}) — `{digest}`")
    lines.append("- Verified training-data file SHA256 values:")
    for name, digest in sorted(config["data_sha256"].items()):
        lines.append(f"  - `{name}` — `{digest}`")
    if config.get("protocol_sha256"):
        lines.append(f"- Frozen protocol SHA256: `{config['protocol_sha256']}`.")
    split_path = run["run_dir"] / "split.json"
    if split_path.is_file():
        lines.append(
            f"- Split metadata: {_md_link(split_path, base_dir, 'split.json')}; "
            f"SHA256 `{sha256_file(split_path)}`."
        )
    return "\n".join(lines)


def _references() -> str:
    return """## Method references

These references provide dataset, feature, and evaluation context only. They do not establish performance for this V2 feature combination.

- MNIST authors' database description documents the 60,000/10,000 split and the original 20×20 aspect-preserving normalization and center-of-mass placement: [LeCun, Cortes & Burges, MNIST database](https://yann.lecun.org/exdb/mnist/).
- A handwritten-digit benchmark survey compares feature extraction and classification methods on established digit datasets; its systems and results are not this implementation: [Liu et al. (2003)](https://doi.org/10.1016/S0031-3203(03)00085-2).
- A prior offline digit recognizer derives skeletons and structural graphs before classification: [Behnke, Pfister & Rojas (1997)](https://www.inf.fu-berlin.de/inst/ag-ki/rojas_home/documents/1997/Recognition_of_Handwritten_Digits.pdf).
- Stroke tracing work describes direction and length based structural matching in its own handprinted-digit system: [Parker (1995)](https://doi.org/10.1109/ANZIIS.1995.705716).
- HOG develops local gradient-orientation histograms for pedestrian detection; it is a method reference, not evidence of a digit-recognition gain: [Dalal & Triggs (2005)](https://www.cs.cmu.edu/~efros/courses/LBMV07/Papers/dalal-cvpr-05.pdf).
- Out-of-sample evaluation background: [Tashman (2000)](https://doi.org/10.1016/S0169-2070(00)00065-0).
- Sequential predictive evaluation background: [Dawid (1984), “The Prequential Approach”](https://academic.oup.com/jrsssa/article/147/2/278/7106293) and [Gama et al. (2009)](https://doi.org/10.1145/1557019.1557060).
- Rolling-origin evaluation is described for time-series forecasting, which is a methodological analogy rather than a digit-recognition result: [Hyndman & Athanasopoulos, time-series cross-validation](https://otexts.com/fpptr/tscv.html).
"""


def render_report(
    repository_root: str | Path,
    *,
    output_path: str | Path | None = None,
    source_root: str | Path | None = None,
    require_full_splits: bool = True,
    development_run: str | Path | None = None,
    final_run: str | Path | None = None,
) -> str:
    """Render a report from real result JSON/NPZ files; never runs models.

    Missing runs are described as not run yet. Present runs must pass config,
    source, prediction-array, and recomputed-metric checks before any metric is
    included. ``require_full_splits`` is true in production use; it exists so
    unit tests can use small in-memory fixture runs.
    """
    root = Path(repository_root).resolve()
    package_dir = Path(source_root).resolve() if source_root is not None else root / "assignment2/research_v2"
    runs: dict[str, dict[str, Any] | None] = {}
    selected_runs = {
        "teacher_development": _resolve_run_results(root, development_run, stage="teacher_development"),
        "official_final": _resolve_run_results(root, final_run, stage="official_final"),
    }
    for stage, path in selected_runs.items():
        if path is None:
            runs[stage] = None
            continue
        runs[stage] = load_run(
            path,
            stage=stage,
            source_root=package_dir,
            require_full_splits=require_full_splits,
        )

    lines = [
        "# Assignment 2 — V2 research report",
        "",
        "This report is rendered from saved V2 result JSON and prediction NPZ artifacts. It does not fit models or tune parameters.",
        "",
        f"Report rendering time (UTC): `{datetime.now(timezone.utc).isoformat()}`.",
        "",
        "## Evaluation status",
    ]
    development = runs["teacher_development"]
    final = runs["official_final"]
    if development is None:
        lines.append("- Teacher six-fold development: **not run yet**; no result metrics are reported.")
    else:
        lines.append(
            f"- Teacher six-fold development: verified; {len(development['records'])} row/model/fold artifacts. "
            f"{_md_link(development['path'], root, development['path'].relative_to(root).as_posix())}"
        )
    if final is None:
        lines.append("- Locked official-test evaluation: **not run yet**; no final metrics are reported. Frozen V1 already used this test, so V2 will not be historically unseen.")
    else:
        lines.append(
            f"- Locked official-test evaluation: verified; {len(final['records'])} row/model artifacts. "
            f"{_md_link(final['path'], root, final['path'].relative_to(root).as_posix())}. "
            "The final run is an acceptance evaluation, not a historically unseen blind test."
        )
    lines.extend(
        [
            "",
            "## Registered teacher development results",
            "",
        ]
    )
    if development is None:
        lines.append("No teacher development result artifact exists yet. The five registered rows and their NB/BN comparisons are pending.")
    else:
        lines.extend(
            [
                "Each cell is the mean ± population standard deviation across the six registered stratified outer folds. "
                "These are development summaries, not nested or untouched final estimates. The six-fold mean also informs development choices and is not an unbiased final estimate.",
                "",
                _metric_table(development),
                "",
                "### Paired fold differences",
                "",
                _paired_difference_table(development),
                "",
                "N0 is a new-run reference adapter using the frozen ten-feature path on the same V2 split and estimator budget. "
                "The earlier six published V1 runs were not rerun or overwritten.",
                "",
                "### Inner selections",
                "",
                _selection_section(development, stage="teacher_development"),
                "",
                "### G/Q feature availability",
                "",
                _validity_section(development, stage="teacher_development"),
                "",
                "### Per-fold results and prediction/CM source artifacts",
                "",
                "Each linked NPZ contains saved truth and predictions; teacher archives also carry validation indices. "
                "The report recomputed the metrics from these arrays and checked them against results.json. "
                "Its arrays are sufficient to reproduce each fold's 10-class confusion matrix.",
                "",
                _fold_artifact_table(development, root),
                "",
                "### Grouped permutation summary",
                "",
                _permutation_section(development),
                "",
                "### Pooled out-of-fold confusion matrices and per-class metrics",
                "",
                "Matrices below pool the saved out-of-fold predictions over all six folds. The primary comparison remains the fold mean and spread above.",
                "",
                _pooled_details(development, root, stage="teacher_development"),
                "",
                "### Runtime and hardware",
                "",
                _runtime_section(development, root),
                "",
                "### Development run hashes",
                "",
                _hash_section(development, root),
            ]
        )

    lines.extend(["", "## Locked official-test results", ""])
    if final is None:
        lines.append("The final-lock configuration and one-time official-test result are pending. V2 selection and tuning do not use the official test; frozen V1 already used it historically.")
    else:
        rows = [
            "| Registered row | Model | n | Accuracy | Macro precision | Macro recall | Macro F1 | Fit s | Predict s | Prediction/CM source |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in EXPECTED_ROWS:
            for architecture in EXPECTED_ARCHITECTURES:
                item = final["by_key"][(None, row, architecture)]
                entry = item["entry"]
                link = _md_link(item["artifact"], root, item["artifact"].name)
                met = item["metrics"]
                rows.append(
                f"| {row} | {architecture} | {met['n']} | {_fmt(met['accuracy'])} | "
                f"{_fmt(met['macro_precision'])} | {_fmt(met['macro_recall'])} | {_fmt(met['macro_f1'])} | "
                f"{_fmt(entry.get('fit_seconds'))} | {_fmt(entry.get('predict_seconds'))} | {link}; "
                f"SHA256 `{item['artifact_sha256']}` |"
                )
        lines.extend(
            [
                "The frozen V1 work had already used the official test and recorded errors. V2's official-test result is a locked acceptance check, not data historically unseen by this project; it was not used to choose features or thresholds.",
                "",
                "### Inner selection used for the locked final",
                "",
                _selection_section(final, stage="official_final"),
                "",
                "### Final results and NPZ source artifacts",
                "",
                "The saved truth/prediction arrays were hashed and their metrics were recomputed against the saved result JSON.",
                "",
                "### Same-set differences",
                "",
                _final_difference_table(final),
                "",
                "\n".join(rows),
                "",
                "### Pooled official-test confusion matrices and per-class metrics",
                "",
                _pooled_details(final, root, stage="official_final"),
                "",
                "### Runtime and hardware",
                "",
                _runtime_section(final, root),
                "",
                "### Official-final run hashes",
                "",
                _hash_section(final, root),
            ]
        )

    lines.extend(
        [
            "",
            "## Manual data roles and limits",
            "",
            "- B0 is historical training data only. The last local snapshot contained about 55 samples; the user reported no active retraining, but the training history/provenance is incomplete. B0 is not a held-out score source.",
            "- Future batches B1–B3 are rolling development observations. For each batch, the saved prediction must precede user labels, scoring, and promotion. They are not an untouched final set.",
            "- B4 is the additional locked manual final. It remains unavailable for fitting, candidate selection, threshold changes, or post-error model changes until its locked evaluation is complete.",
            "- No B1–B4 results are present in these teacher artifacts. Manual rolling results and B4 final are **pending real future collection**; no random B0 split, duplicate, augmentation, or toy fixture substitutes for them.",
            "- Teacher-only versus teacher-plus-historical-manual training on the same B1–B4 batches is **pending**. The two domains are not combined into one score.",
            "- The future batches from one writer support conclusions about that writer's later writing only, not unseen-writer generalization.",
            "",
            "## Scope and unrun branches",
            "",
            "- The executed registration contains N0, N1, N1+G, N1+Q and N1+G+Q, each with categorical NB and fixed SmallBN, alpha=1.",
            "- The optional BN G→Q edge ablation and H* repair branch are **not run**. No result is implied for either branch.",
            "- N1 reapplies a deterministic normalization to MNIST images that were already size-normalized and center-of-mass centered. N0/N1 is a preprocessing-module comparison; it does not by itself establish why a performance difference occurred.",
            "- Manual UI images available to this project are already processed 28×28 images. A repeated transform cannot reconstruct the original 280×280 drawing surface.",
            "- The six teacher folds are stratified, not writer-disjoint: the local training data has no dependable writer IDs for this split. No significance or stable-gain claim follows from six folds alone.",
            "- G/Q state rates and measured results only describe these saved artifacts. Toy fixtures verify definitions and determinism; they are not model accuracy evidence. Claims about 1/7 or 3/5 separability require the real held-out results and remain unsupported if those results do not support them.",
            "",
            "## Interpretation",
            "",
            "The registered rows isolate preprocessing, feature additions, and the two specified graphical structures by sharing the saved folds and label supports. Any measured differences are specific to these data and protocols. Grouped permutation describes prediction dependence after feature groups are disrupted; it is not causal importance. UI log-score margins, if later reported, are local explanations and do not replace the global permutation summary.",
            "",
            _references(),
        ]
    )
    report = "\n".join(lines).rstrip() + "\n"
    if output_path is not None:
        destination = Path(output_path).resolve()
        try:
            destination.relative_to(root)
        except ValueError as exc:
            raise ValueError("report output must stay inside repository_root") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "research_v2_report.md",
    )
    parser.add_argument(
        "--development-run",
        type=Path,
        help="explicit unique teacher-dev run directory or its results.json",
    )
    parser.add_argument(
        "--final-run",
        type=Path,
        help="explicit unique final run directory or its official_test/results.json",
    )
    args = parser.parse_args(argv)
    render_report(
        args.root,
        output_path=args.output,
        development_run=args.development_run,
        final_run=args.final_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
