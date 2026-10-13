"""Role-aware loading for the isolated V2 manual-data workflow.

The manifest is UTF-8 JSON with this shape::

    {"schema_version": "bme1322-v2-role-manifest-v1",
     "image_root": ".",
     "records": [{...SampleRecord fields...}]}

``image_root`` and each ``image_path`` are relative paths contained beneath
the manifest directory.  ``sample_hash`` is SHA-256 over the decoded 28x28
grayscale pixel bytes in row-major order, matching the existing manual-data
sample-id convention.  Metadata is filtered before any image is opened.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import csv
import struct
from typing import Iterable, Mapping

import numpy as np
from PIL import Image, UnidentifiedImageError


ROLE_MANIFEST_SCHEMA = "bme1322-v2-role-manifest-v2"
SAMPLE_HASH_SCHEME = "sha256-gray28-row-major-v1"
_SAMPLE_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_ROLES = {"train", "validation", "locked-final", "unassigned"}
_FUTURE_ROLLING_BATCHES = {"B1", "B2", "B3", "B4"}
_DEVELOPMENT_BATCHES = ("B1", "B2", "B3")
_BATCH_STATES = {"pending_prediction", "predicted", "scored", "promoted"}
_RECORD_FIELDS = (
    "sample_hash",
    "image_path",
    "created_utc",
    "batch_id",
    "session_id",
    "role",
    "transform_version",
    "label_source",
    "label",
    "model_version",
    "train_cutoff",
    "predicted_utc",
    "reviewed_utc",
    "prediction",
    "batch_state",
    "scored_utc",
    "promoted_utc",
)
_REQUIRED_RECORD_FIELDS = _RECORD_FIELDS[:13]
_DEFAULT_MNIST_DATA_DIR = (
    Path(__file__).resolve().parents[2] / "assignment2-data" / "mnist"
)
_TRAIN_IMAGES_FILENAME = "train-images-idx3-ubyte.gz"
_TRAIN_LABELS_FILENAME = "train-labels-idx1-ubyte.gz"
_MNIST_TRAIN_COUNT = 60_000


class DatasetRoleError(ValueError):
    """Raised when a role manifest, image, or fit boundary is unsafe."""


@dataclass(frozen=True)
class SampleRecord:
    """Auditable metadata for one stored grayscale sample.

    Historical provenance fields may be ``None``.  A present label is always
    a user-supplied true label; a prediction cannot be used as ``label``.
    """

    sample_hash: str
    image_path: str
    created_utc: str | None = None
    batch_id: str | None = None
    session_id: str | None = None
    role: str | None = None
    transform_version: str | None = None
    label_source: str | None = None
    label: int | None = None
    model_version: str | None = None
    train_cutoff: str | None = None
    predicted_utc: str | None = None
    reviewed_utc: str | None = None
    prediction: int | None = None
    batch_state: str | None = None
    scored_utc: str | None = None
    promoted_utc: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchScore:
    """Aggregate result of scoring one archived batch against user labels."""

    batch_id: str
    sample_count: int
    correct_count: int
    accuracy: float
    scored_utc: str


def _parse_utc(value: object, field_name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise DatasetRoleError(f"{field_name} must be an ISO 8601 UTC string or null")
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DatasetRoleError(f"{field_name} must be an ISO 8601 UTC string") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise DatasetRoleError(f"{field_name} must include a UTC timezone")
    if parsed.utcoffset().total_seconds() != 0:
        raise DatasetRoleError(f"{field_name} must be expressed in UTC")
    return parsed.astimezone(timezone.utc)


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetRoleError(f"{field_name} must be a non-empty string")
    return value


def _optional_text(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DatasetRoleError(f"{field_name} must be a non-empty string or null")
    return value


def _record_from_mapping(value: object, row_number: int) -> SampleRecord:
    if not isinstance(value, Mapping):
        raise DatasetRoleError(f"record {row_number} must be a JSON object")
    missing = [field for field in _REQUIRED_RECORD_FIELDS if field not in value]
    if missing:
        raise DatasetRoleError(
            f"record {row_number} is missing required fields: {', '.join(missing)}"
        )
    extra = set(value) - set(_RECORD_FIELDS)
    if extra:
        raise DatasetRoleError(
            f"record {row_number} has unsupported fields: {', '.join(sorted(extra))}"
        )

    sample_hash = _required_text(value["sample_hash"], "sample_hash")
    if not _SAMPLE_HASH_PATTERN.fullmatch(sample_hash):
        raise DatasetRoleError("sample_hash must be a lowercase SHA-256 hex digest")
    image_path = _required_text(value["image_path"], "image_path")
    _safe_relative_path(image_path, "image_path")

    for field_name in (
        "created_utc",
        "train_cutoff",
        "predicted_utc",
        "reviewed_utc",
        "scored_utc",
        "promoted_utc",
    ):
        _parse_utc(value.get(field_name), field_name)
    created_time = _parse_utc(value.get("created_utc"), "created_utc")
    cutoff_time = _parse_utc(value.get("train_cutoff"), "train_cutoff")
    predicted_time = _parse_utc(value.get("predicted_utc"), "predicted_utc")
    reviewed_time = _parse_utc(value.get("reviewed_utc"), "reviewed_utc")
    scored_time = _parse_utc(value.get("scored_utc"), "scored_utc")
    promoted_time = _parse_utc(value.get("promoted_utc"), "promoted_utc")
    if created_time is not None and reviewed_time is not None and reviewed_time < created_time:
        raise DatasetRoleError("reviewed_utc cannot precede created_utc")
    if cutoff_time is not None and created_time is not None and cutoff_time >= created_time:
        raise DatasetRoleError("train_cutoff must precede created_utc")
    if predicted_time is not None and created_time is not None and predicted_time < created_time:
        raise DatasetRoleError("predicted_utc cannot precede created_utc")
    if predicted_time is not None and cutoff_time is not None and predicted_time < cutoff_time:
        raise DatasetRoleError("predicted_utc cannot precede train_cutoff")
    if reviewed_time is not None and predicted_time is not None and reviewed_time < predicted_time:
        raise DatasetRoleError("reviewed_utc cannot precede predicted_utc")
    if scored_time is not None and reviewed_time is not None and scored_time < reviewed_time:
        raise DatasetRoleError("scored_utc cannot precede reviewed_utc")
    if promoted_time is not None and scored_time is not None and promoted_time < scored_time:
        raise DatasetRoleError("promoted_utc cannot precede scored_utc")
    for field_name in (
        "batch_id",
        "session_id",
        "transform_version",
        "label_source",
        "model_version",
    ):
        _optional_text(value[field_name], field_name)

    role = value["role"]
    if role is not None and (
        not isinstance(role, str) or role not in _ALLOWED_ROLES
    ):
        raise DatasetRoleError(
            "role must be train, validation, locked-final, unassigned, or null"
        )
    label = value["label"]
    if label is not None:
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label <= 9:
            raise DatasetRoleError("label must be a user-supplied integer from 0 through 9")
        if value["label_source"] != "user":
            raise DatasetRoleError("a stored label is valid only when label_source is 'user'")

    prediction = value.get("prediction")
    if prediction is not None:
        if (
            isinstance(prediction, bool)
            or not isinstance(prediction, int)
            or not 0 <= prediction <= 9
        ):
            raise DatasetRoleError("prediction must be an integer from 0 through 9 or null")
        if value.get("model_version") is None or value.get("train_cutoff") is None:
            raise DatasetRoleError("a prediction requires model_version and train_cutoff")
        if value.get("predicted_utc") is None:
            raise DatasetRoleError("a prediction requires predicted_utc")

    batch_state = value.get("batch_state")
    if batch_state is not None and (
        not isinstance(batch_state, str) or batch_state not in _BATCH_STATES
    ):
        raise DatasetRoleError("batch_state is not a supported rolling state")
    if batch_state in {"predicted", "scored", "promoted"} and prediction is None:
        raise DatasetRoleError("a predicted batch state requires an archived prediction")
    if batch_state in {"scored", "promoted"} and (
        label is None or value["label_source"] != "user" or reviewed_time is None or scored_time is None
    ):
        raise DatasetRoleError("a scored batch requires a reviewed user label")
    if batch_state == "promoted" and promoted_time is None:
        raise DatasetRoleError("a promoted batch requires promoted_utc")
    if batch_state == "promoted" and (
        value.get("batch_id") not in _DEVELOPMENT_BATCHES or role != "train"
    ):
        raise DatasetRoleError("only scored B1-B3 records may have the promoted state")
    if value.get("batch_id") in _FUTURE_ROLLING_BATCHES:
        expected_role = "locked-final" if value.get("batch_id") == "B4" else "validation"
        if batch_state == "promoted":
            expected_role = "train"
        if role != expected_role:
            raise DatasetRoleError("rolling batch role does not match its lifecycle state")

    return SampleRecord(
        sample_hash=sample_hash,
        image_path=image_path,
        created_utc=value["created_utc"],
        batch_id=value["batch_id"],
        session_id=value["session_id"],
        role=role,
        transform_version=value["transform_version"],
        label_source=value["label_source"],
        label=label,
        model_version=value["model_version"],
        train_cutoff=value["train_cutoff"],
        predicted_utc=value["predicted_utc"],
        reviewed_utc=value["reviewed_utc"],
        prediction=prediction,
        batch_state=batch_state,
        scored_utc=value.get("scored_utc"),
        promoted_utc=value.get("promoted_utc"),
    )


def _validate_unique_hashes(records: Iterable[SampleRecord]) -> tuple[SampleRecord, ...]:
    raw_values = tuple(records)
    if any(not isinstance(record, SampleRecord) for record in raw_values):
        raise DatasetRoleError("records must contain only SampleRecord values")
    result = tuple(
        _record_from_mapping(record.to_dict(), index)
        for index, record in enumerate(raw_values, start=1)
    )
    seen: dict[str, SampleRecord] = {}
    for record in result:
        previous = seen.get(record.sample_hash)
        if previous is not None:
            if previous.role != record.role:
                raise DatasetRoleError(
                    "duplicate sample_hash appears across roles; refusing possible leakage"
                )
            raise DatasetRoleError("duplicate sample_hash appears more than once")
        seen[record.sample_hash] = record
    return result


def _safe_relative_path(value: str, field_name: str) -> Path:
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or any(part == ".." for part in posix.parts)
        or any(part == ".." for part in windows.parts)
    ):
        raise DatasetRoleError(f"{field_name} must be a contained relative path")
    return Path(*[part for part in re.split(r"[/\\]+", value) if part not in ("", ".")])


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _manifest_parts(manifest_path: str | Path) -> tuple[Path, tuple[SampleRecord, ...]]:
    manifest = Path(manifest_path).expanduser()
    try:
        manifest = manifest.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DatasetRoleError(f"cannot resolve role manifest: {exc}") from exc
    if not manifest.is_file():
        raise DatasetRoleError("role manifest path must name a file")
    try:
        with manifest.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetRoleError(f"cannot read role manifest: {exc}") from exc
    if not isinstance(document, dict):
        raise DatasetRoleError("role manifest must be a JSON object")
    if document.get("schema_version") != ROLE_MANIFEST_SCHEMA:
        raise DatasetRoleError(f"unsupported role manifest schema: {manifest}")
    if set(document) != {"schema_version", "image_root", "records"}:
        raise DatasetRoleError(
            "role manifest must contain only schema_version, image_root, and records"
        )
    image_root_value = _required_text(document["image_root"], "image_root")
    image_root_relative = _safe_relative_path(image_root_value, "image_root")
    try:
        manifest_parent = manifest.parent.resolve(strict=True)
        image_root = (manifest_parent / image_root_relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DatasetRoleError(f"cannot resolve image_root: {exc}") from exc
    if not _is_within(image_root, manifest_parent) or not image_root.is_dir():
        raise DatasetRoleError("image_root must be an existing directory beneath the manifest")

    raw_records = document["records"]
    if not isinstance(raw_records, list):
        raise DatasetRoleError("records must be a JSON array")
    records = _validate_unique_hashes(
        _record_from_mapping(raw, row_number)
        for row_number, raw in enumerate(raw_records, start=1)
    )
    return image_root, records


def read_role_manifest(manifest_path: str | Path) -> tuple[Path, tuple[SampleRecord, ...]]:
    """Read and validate manifest metadata without opening any sample image."""

    return _manifest_parts(manifest_path)


def write_role_manifest(
    manifest_path: str | Path,
    records: Iterable[SampleRecord],
    *,
    image_root: str = ".",
) -> Path:
    """Write a new role manifest without replacing an existing file.

    This helper only writes metadata; callers remain responsible for choosing
    an ignored, local destination.  Relative path rules match the reader.
    """

    if not isinstance(image_root, str) or not image_root:
        raise DatasetRoleError("image_root must be a non-empty relative path")
    _safe_relative_path(image_root, "image_root")
    record_values = tuple(records)
    if any(not isinstance(record, SampleRecord) for record in record_values):
        raise DatasetRoleError("records must contain only SampleRecord values")
    normalized_records = tuple(
        _record_from_mapping(record.to_dict(), index)
        for index, record in enumerate(record_values, start=1)
    )
    normalized_records = _validate_unique_hashes(normalized_records)

    destination = Path(manifest_path).expanduser()
    if destination.exists():
        raise DatasetRoleError("refusing to replace an existing role manifest")
    if not destination.parent.is_dir():
        raise DatasetRoleError("manifest parent directory must already exist")
    document = {
        "schema_version": ROLE_MANIFEST_SCHEMA,
        "image_root": image_root,
        "records": [record.to_dict() for record in normalized_records],
    }
    try:
        with destination.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
    except FileExistsError as exc:
        raise DatasetRoleError("refusing to replace an existing role manifest") from exc
    except OSError as exc:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise DatasetRoleError(f"cannot write role manifest: {exc}") from exc
    return destination


def import_legacy_manual_csv(
    csv_path: str | Path,
    manifest_path: str | Path,
    *,
    role_by_sample_hash: Mapping[str, str | None] | None = None,
    batch_id: str = "B0",
) -> Path:
    """Create a separate role manifest from legacy CSV metadata only.

    The helper never opens image files and never edits the source CSV.  Roles
    default to ``None`` because a legacy CSV cannot establish training
    provenance; callers must explicitly assign verified roles by sample hash.
    The sidecar must live beside the CSV so its image paths remain contained.
    """

    source_csv = Path(csv_path).expanduser().resolve(strict=True)
    destination = Path(manifest_path).expanduser()
    if source_csv.parent.resolve(strict=True) != destination.parent.resolve(strict=True):
        raise DatasetRoleError(
            "legacy role manifest must be written beside the source CSV"
        )
    if not isinstance(batch_id, str) or not batch_id:
        raise DatasetRoleError("batch_id must be a non-empty string")
    assignments = {} if role_by_sample_hash is None else dict(role_by_sample_hash)
    if any(
        role is not None and (not isinstance(role, str) or role not in _ALLOWED_ROLES)
        for role in assignments.values()
    ):
        raise DatasetRoleError("role assignments contain an unsupported role")

    try:
        with source_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            expected = {"sample_id", "image_path", "label", "created_utc"}
            if reader.fieldnames is None or set(reader.fieldnames) != expected:
                raise DatasetRoleError("legacy CSV header does not match manual_data schema")
            records: list[SampleRecord] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise DatasetRoleError(f"legacy CSV row {row_number} has extra fields")
                sample_hash = _required_text(row.get("sample_id"), "sample_id")
                if not _SAMPLE_HASH_PATTERN.fullmatch(sample_hash):
                    raise DatasetRoleError(
                        f"legacy CSV row {row_number} has an invalid sample_id"
                    )
                image_path = _required_text(row.get("image_path"), "image_path")
                _safe_relative_path(image_path, "image_path")
                label_text = _required_text(row.get("label"), "label")
                try:
                    label = int(label_text)
                except ValueError as exc:
                    raise DatasetRoleError(
                        f"legacy CSV row {row_number} has an invalid label"
                    ) from exc
                created_utc = _required_text(row.get("created_utc"), "created_utc")
                role = assignments.get(sample_hash)
                records.append(
                    SampleRecord(
                        sample_hash=sample_hash,
                        image_path=image_path,
                        created_utc=created_utc,
                        batch_id=batch_id,
                        session_id=None,
                        role=role,
                        transform_version=None,
                        label_source="user",
                        label=label,
                        model_version=None,
                        train_cutoff=None,
                        predicted_utc=None,
                        reviewed_utc=None,
                    )
                )
    except DatasetRoleError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise DatasetRoleError(f"cannot read legacy manual CSV: {exc}") from exc
    return write_role_manifest(destination, records, image_root=".")


def _utc_cutoff(cutoff: str | datetime) -> datetime:
    if isinstance(cutoff, datetime):
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise DatasetRoleError("cutoff must include a UTC timezone")
        if cutoff.utcoffset().total_seconds() != 0:
            raise DatasetRoleError("cutoff must be expressed in UTC")
        return cutoff.astimezone(timezone.utc)
    parsed = _parse_utc(cutoff, "cutoff")
    assert parsed is not None
    return parsed


def select_training_records(
    records: Iterable[SampleRecord],
    cutoff: str | datetime,
    current_batch: str | None = None,
    allowed_batches: Iterable[str] | None = None,
) -> tuple[SampleRecord, ...]:
    """Return only user-labeled historical ``train`` records eligible to fit.

    Validation, locked-final, unassigned, and role-missing records are always
    excluded.  A current batch is excluded, and unknown batch IDs are excluded
    whenever a rolling ``current_batch`` is supplied.  If ``allowed_batches``
    is supplied, a record must name one of those historical batches.
    """

    cutoff_time = _utc_cutoff(cutoff)
    if current_batch is not None and (
        not isinstance(current_batch, str)
        or current_batch not in {"B0", *_FUTURE_ROLLING_BATCHES}
    ):
        raise DatasetRoleError("current_batch must be B0 through B4 or null")
    allowed: set[str] | None = None
    if allowed_batches is not None:
        if isinstance(allowed_batches, str):
            raise DatasetRoleError("allowed_batches must be an iterable of batch IDs")
        try:
            allowed = set(allowed_batches)
        except TypeError as exc:
            raise DatasetRoleError("allowed_batches must be an iterable of strings") from exc
        if any(not isinstance(batch, str) or not batch for batch in allowed):
            raise DatasetRoleError("allowed_batches must contain non-empty strings")

    unique_records = _validate_unique_hashes(records)
    max_history_index = None
    if current_batch in _FUTURE_ROLLING_BATCHES:
        rolling_order = (*_DEVELOPMENT_BATCHES, "B4")
        max_history_index = rolling_order.index(current_batch) - 1
    eligible: list[SampleRecord] = []
    for record in unique_records:
        if record.role != "train" or record.label is None or record.label_source != "user":
            continue
        created = _parse_utc(record.created_utc, "created_utc")
        if created is None or created >= cutoff_time:
            continue
        batch_id = record.batch_id
        if batch_id is None or batch_id == "B4":
            continue
        if max_history_index is not None and batch_id in _FUTURE_ROLLING_BATCHES:
            rolling_order = (*_DEVELOPMENT_BATCHES, "B4")
            if rolling_order.index(batch_id) > max_history_index:
                continue
        if allowed is not None and batch_id not in allowed:
            continue
        if batch_id in _DEVELOPMENT_BATCHES:
            if record.batch_state != "promoted":
                continue
            if not record.model_version:
                continue
            batch_cutoff = _parse_utc(record.train_cutoff, "train_cutoff")
            predicted = _parse_utc(record.predicted_utc, "predicted_utc")
            reviewed = _parse_utc(record.reviewed_utc, "reviewed_utc")
            scored = _parse_utc(record.scored_utc, "scored_utc")
            promoted = _parse_utc(record.promoted_utc, "promoted_utc")
            if (
                batch_cutoff is None
                or predicted is None
                or reviewed is None
                or scored is None
                or promoted is None
                or batch_cutoff >= created
                or predicted < created
                or reviewed >= cutoff_time
                or scored >= cutoff_time
                or promoted >= cutoff_time
            ):
                continue
        elif batch_id != "B0":
            continue
        eligible.append(record)
    return tuple(eligible)


def _timestamp_text(value: str | datetime, field_name: str) -> str:
    return _utc_cutoff(value).isoformat().replace("+00:00", "Z")


def _one_rolling_batch(
    records: Iterable[SampleRecord], *, allowed_states: set[str | None]
) -> tuple[str, tuple[SampleRecord, ...]]:
    values = _validate_unique_hashes(records)
    if not values:
        raise DatasetRoleError("rolling batch cannot be empty")
    batch_ids = {record.batch_id for record in values}
    if len(batch_ids) != 1:
        raise DatasetRoleError("rolling transition requires exactly one batch_id")
    batch_id = next(iter(batch_ids))
    if batch_id not in _FUTURE_ROLLING_BATCHES:
        raise DatasetRoleError("rolling transitions require a real B1 through B4 batch")
    states = {record.batch_state for record in values}
    if not states <= allowed_states:
        raise DatasetRoleError("batch records are in the wrong lifecycle state")
    return str(batch_id), values


def _require_prior_batches(
    batch_id: str,
    prior_batch_states: Mapping[str, str] | None,
) -> None:
    order = (*_DEVELOPMENT_BATCHES, "B4")
    prior_batches = order[: order.index(batch_id)]
    states = {} if prior_batch_states is None else dict(prior_batch_states)
    for prior in prior_batches:
        if states.get(prior) != "promoted":
            raise DatasetRoleError(
                f"{prior} must be scored and promoted before {batch_id}"
            )


def archive_batch_predictions(
    records: Iterable[SampleRecord],
    predictions: object,
    *,
    model_version: str,
    train_cutoff: str | datetime,
    predicted_utc: str | datetime,
    prior_batch_states: Mapping[str, str] | None = None,
    final_selection_locked: bool = False,
) -> tuple[SampleRecord, ...]:
    """Record predictions for one future batch before any user labels exist.

    The returned records are an immutable snapshot suitable for writing to a
    new ignored local manifest.  Each snapshot represents one model version;
    compared protocols should keep separate prediction artifacts.
    """

    batch_id, values = _one_rolling_batch(
        records, allowed_states={None, "pending_prediction"}
    )
    if not isinstance(model_version, str) or not model_version.strip():
        raise DatasetRoleError("model_version must be a non-empty string")
    cutoff_text = _timestamp_text(train_cutoff, "train_cutoff")
    prediction_text = _timestamp_text(predicted_utc, "predicted_utc")
    cutoff_time = _utc_cutoff(cutoff_text)
    prediction_time = _utc_cutoff(prediction_text)
    expected_role = "locked-final" if batch_id == "B4" else "validation"
    for record in values:
        if record.role != expected_role:
            raise DatasetRoleError(
                f"{batch_id} prediction records must have role={expected_role!r}"
            )
        if record.label is not None or record.label_source is not None:
            raise DatasetRoleError("prediction archive must precede user-label scoring")
        if not record.session_id:
            raise DatasetRoleError("future batch requires a true session_id")
        created = _parse_utc(record.created_utc, "created_utc")
        if created is None or cutoff_time >= created:
            raise DatasetRoleError("train_cutoff must precede current batch creation")
        if prediction_time < created or prediction_time < cutoff_time:
            raise DatasetRoleError("prediction time must follow batch creation and train cutoff")
        if not record.transform_version:
            raise DatasetRoleError("future batch requires a transform_version")
    _require_prior_batches(batch_id, prior_batch_states)
    if batch_id == "B4" and not final_selection_locked:
        raise DatasetRoleError("B4 prediction requires candidate selection to be locked")

    prediction_values = np.asarray(predictions)
    if (
        prediction_values.ndim != 1
        or prediction_values.shape[0] != len(values)
        or prediction_values.dtype.kind not in "iu"
        or np.any(prediction_values < 0)
        or np.any(prediction_values > 9)
    ):
        raise DatasetRoleError("predictions must be one integer label 0..9 per sample")

    return tuple(
        _record_from_mapping(
            {
                **record.to_dict(),
                "model_version": model_version,
                "train_cutoff": cutoff_text,
                "predicted_utc": prediction_text,
                "prediction": int(prediction),
                "batch_state": "predicted",
            },
            index,
        )
        for index, (record, prediction) in enumerate(zip(values, prediction_values), start=1)
    )


def score_batch_predictions(
    records: Iterable[SampleRecord],
    true_labels: object,
    *,
    reviewed_utc: str | datetime,
    scored_utc: str | datetime | None = None,
) -> tuple[tuple[SampleRecord, ...], BatchScore]:
    """Attach user truth after prediction and return aggregate score only."""

    batch_id, values = _one_rolling_batch(records, allowed_states={"predicted"})
    labels = np.asarray(true_labels)
    if (
        labels.ndim != 1
        or labels.shape[0] != len(values)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 0)
        or np.any(labels > 9)
    ):
        raise DatasetRoleError("true_labels must contain one integer label 0..9 per sample")
    reviewed_text = _timestamp_text(reviewed_utc, "reviewed_utc")
    score_text = _timestamp_text(scored_utc or reviewed_utc, "scored_utc")
    reviewed_time = _utc_cutoff(reviewed_text)
    score_time = _utc_cutoff(score_text)
    for record in values:
        predicted = _parse_utc(record.predicted_utc, "predicted_utc")
        if predicted is None or reviewed_time < predicted:
            raise DatasetRoleError("review must occur after the prediction archive")
        if score_time < reviewed_time:
            raise DatasetRoleError("scored_utc cannot precede reviewed_utc")
    correct = sum(int(record.prediction == int(label)) for record, label in zip(values, labels))
    scored = tuple(
        _record_from_mapping(
            {
                **record.to_dict(),
                "label": int(label),
                "label_source": "user",
                "reviewed_utc": reviewed_text,
                "scored_utc": score_text,
                "batch_state": "scored",
            },
            index,
        )
        for index, (record, label) in enumerate(zip(values, labels), start=1)
    )
    return scored, BatchScore(
        batch_id=batch_id,
        sample_count=len(values),
        correct_count=correct,
        accuracy=correct / len(values),
        scored_utc=score_text,
    )


def promote_scored_batch(
    records: Iterable[SampleRecord],
    *,
    promoted_utc: str | datetime,
    prior_batch_states: Mapping[str, str] | None = None,
) -> tuple[SampleRecord, ...]:
    """Promote a scored B1-B3 batch for later training; B4 never promotes."""

    batch_id, values = _one_rolling_batch(records, allowed_states={"scored"})
    if batch_id == "B4":
        raise DatasetRoleError("B4 is locked-final and cannot be promoted")
    _require_prior_batches(batch_id, prior_batch_states)
    promoted_text = _timestamp_text(promoted_utc, "promoted_utc")
    promoted_time = _utc_cutoff(promoted_text)
    for record in values:
        scored = _parse_utc(record.scored_utc, "scored_utc")
        if scored is None or promoted_time < scored:
            raise DatasetRoleError("promotion must occur after scoring")
        if record.role != "validation" or record.label_source != "user" or record.label is None:
            raise DatasetRoleError("only user-scored development batches can be promoted")
    return tuple(
        _record_from_mapping(
            {
                **record.to_dict(),
                "role": "train",
                "batch_state": "promoted",
                "promoted_utc": promoted_text,
            },
            index,
        )
        for index, record in enumerate(values, start=1)
    )


def _read_train_idx_images(path: Path) -> np.ndarray:
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(16)
            if len(header) != 16:
                raise DatasetRoleError("training image IDX header is truncated")
            magic, count, rows, columns = struct.unpack(">IIII", header)
            if magic != 2051 or count != _MNIST_TRAIN_COUNT or (rows, columns) != (28, 28):
                raise DatasetRoleError("training image IDX header does not match MNIST train")
            payload = stream.read(count * rows * columns)
            if len(payload) != count * rows * columns or stream.read(1):
                raise DatasetRoleError("training image IDX payload has an invalid length")
    except DatasetRoleError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile, struct.error) as exc:
        raise DatasetRoleError("cannot read official MNIST training image file") from exc
    return np.frombuffer(payload, dtype=np.uint8).reshape(count, rows * columns).copy()


def _read_train_idx_labels(path: Path) -> np.ndarray:
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(8)
            if len(header) != 8:
                raise DatasetRoleError("training label IDX header is truncated")
            magic, count = struct.unpack(">II", header)
            if magic != 2049 or count != _MNIST_TRAIN_COUNT:
                raise DatasetRoleError("training label IDX header does not match MNIST train")
            payload = stream.read(count)
            if len(payload) != count or stream.read(1):
                raise DatasetRoleError("training label IDX payload has an invalid length")
    except DatasetRoleError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile, struct.error) as exc:
        raise DatasetRoleError("cannot read official MNIST training label file") from exc
    labels = np.frombuffer(payload, dtype=np.uint8).copy()
    if np.any(labels > 9):
        raise DatasetRoleError("MNIST training labels must be digits 0 through 9")
    return labels.astype(np.int64, copy=False)


def load_mnist_training_data(
    data_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load only the official 60,000-row MNIST training IDX files.

    The function constructs the two canonical train paths itself and has no
    test-path argument, so development code cannot ask this loader to read the
    official test images or labels.
    """

    directory = Path(data_dir) if data_dir is not None else _DEFAULT_MNIST_DATA_DIR
    images_path = directory / _TRAIN_IMAGES_FILENAME
    labels_path = directory / _TRAIN_LABELS_FILENAME
    if not images_path.is_file() or not labels_path.is_file():
        raise DatasetRoleError("official MNIST training IDX files are missing")
    images = _read_train_idx_images(images_path)
    labels = _read_train_idx_labels(labels_path)
    if len(images) != len(labels):
        raise DatasetRoleError("MNIST training image and label counts do not match")
    return images, labels


def _resolve_sample_path(image_root: Path, relative_value: str) -> Path:
    relative = _safe_relative_path(relative_value, "image_path")
    try:
        image_path = (image_root / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DatasetRoleError(f"cannot resolve selected image_path: {exc}") from exc
    if not _is_within(image_path, image_root):
        raise DatasetRoleError("selected image_path resolves outside image_root")
    if not image_path.is_file():
        raise DatasetRoleError("selected image_path must name a file")
    return image_path


def _read_and_verify_pixels(image_root: Path, record: SampleRecord) -> np.ndarray:
    image_path = _resolve_sample_path(image_root, record.image_path)
    try:
        with Image.open(image_path) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (28, 28):
                raise DatasetRoleError(
                    "selected images must be 28x28 grayscale PNG files"
                )
            image.load()
            pixels = np.asarray(image, dtype=np.uint8).copy(order="C")
    except DatasetRoleError:
        raise
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise DatasetRoleError(f"cannot read selected image {record.image_path!r}") from exc
    actual_hash = hashlib.sha256(pixels.tobytes(order="C")).hexdigest()
    if actual_hash != record.sample_hash:
        raise DatasetRoleError(
            f"sample_hash does not match decoded pixels for {record.image_path!r}"
        )
    return pixels


def load_training_manifests(
    manifest_paths: Iterable[str | Path] | str | Path,
    cutoff: str | datetime,
    current_batch: str | None = None,
    allowed_batches: Iterable[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[SampleRecord, ...]]:
    """Load eligible records across manifests after one global role filter.

    Metadata from all manifests is read and duplicate hashes are rejected
    before any selected image is resolved, opened, decoded, or verified.
    Returned ``X`` contains stored raw 28x28 grayscale pixels flattened to
    ``(n, 784)``; callers apply :func:`transform_images` with the shared config.
    """

    if isinstance(manifest_paths, (str, Path)):
        paths = (manifest_paths,)
    else:
        paths = tuple(manifest_paths)
    if not paths:
        raise DatasetRoleError("at least one role manifest is required")
    all_records: list[SampleRecord] = []
    image_roots: dict[str, Path] = {}
    for manifest_path in paths:
        image_root, records = _manifest_parts(manifest_path)
        for record in records:
            image_roots[record.sample_hash] = image_root
            all_records.append(record)
    eligible = select_training_records(
        all_records,
        cutoff=cutoff,
        current_batch=current_batch,
        allowed_batches=allowed_batches,
    )
    if not eligible:
        return (
            np.empty((0, 784), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            eligible,
        )

    images = [
        _read_and_verify_pixels(image_roots[record.sample_hash], record)
        for record in eligible
    ]
    X = np.stack(images).reshape(len(images), 784).astype(np.uint8, copy=False)
    y = np.asarray([record.label for record in eligible], dtype=np.int64)
    return X, y, eligible


def load_training_data(
    manifest_path: str | Path,
    cutoff: str | datetime,
    current_batch: str | None = None,
    allowed_batches: Iterable[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[SampleRecord, ...]]:
    """Load only eligible train-role pixels and user-supplied labels."""

    return load_training_manifests(
        (manifest_path,),
        cutoff=cutoff,
        current_batch=current_batch,
        allowed_batches=allowed_batches,
    )
