from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime
import gzip
import hashlib
import json
import sys
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from PIL import Image


ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from research_v2.dataset_roles import (  # noqa: E402
    DatasetRoleError,
    ROLE_MANIFEST_SCHEMA,
    SampleRecord,
    archive_batch_predictions,
    import_legacy_manual_csv,
    load_mnist_training_data,
    load_training_data,
    load_training_manifests,
    promote_scored_batch,
    read_role_manifest,
    score_batch_predictions,
    select_training_records,
    write_role_manifest,
)


class DatasetRoleTests(unittest.TestCase):
    cutoff = "2026-10-13T12:00:00Z"

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "role_manifest.json"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def pixels(seed: int) -> np.ndarray:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[4:12, seed % 20 : seed % 20 + 3] = 150 + seed
        return image

    def save_image(self, name: str, pixels: np.ndarray) -> str:
        relative = f"images/{name}.png"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path, format="PNG")
        return relative

    @staticmethod
    def digest(pixels: np.ndarray) -> str:
        return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()

    def record(
        self,
        sample_hash: str,
        image_path: str,
        *,
        role: str | None = "train",
        created_utc: str | None = "2026-10-12T12:00:00Z",
        batch_id: str | None = "B0",
        label: int | None = 4,
        label_source: str | None = "user",
        reviewed_utc: str | None = None,
    ) -> SampleRecord:
        return SampleRecord(
            sample_hash=sample_hash,
            image_path=image_path,
            created_utc=created_utc,
            batch_id=batch_id,
            session_id="toy-session" if batch_id in {"B1", "B2", "B3", "B4"} else None,
            role=role,
            transform_version="N1-v1" if batch_id in {"B1", "B2", "B3", "B4"} else "ui-28-v1",
            label_source=label_source,
            label=label,
            model_version=None,
            train_cutoff=None,
            predicted_utc=None,
            reviewed_utc=reviewed_utc,
        )

    def promoted_record(
        self,
        sample_hash: str,
        image_path: str,
        *,
        batch_id: str = "B1",
        created_utc: str = "2026-10-13T10:00:00Z",
        reviewed_utc: str = "2026-10-13T11:00:00Z",
        scored_utc: str = "2026-10-13T11:05:00Z",
        promoted_utc: str = "2026-10-13T11:10:00Z",
    ) -> SampleRecord:
        return replace(
            self.record(
                sample_hash,
                image_path,
                role="train",
                batch_id=batch_id,
                created_utc=created_utc,
                reviewed_utc=reviewed_utc,
            ),
            model_version="toy-model-v1",
            train_cutoff="2026-10-13T09:00:00Z",
            predicted_utc="2026-10-13T10:30:00Z",
            prediction=4,
            batch_state="promoted",
            scored_utc=scored_utc,
            promoted_utc=promoted_utc,
        )

    def test_only_prior_train_role_is_loaded_after_metadata_filter(self) -> None:
        pixels = self.pixels(1)
        image_path = self.save_image("eligible", pixels)
        eligible = self.record(self.digest(pixels), image_path)

        blocked = [
            self.record(
                self.digest(self.pixels(2)),
                "missing/validation.png",
                role="validation",
            ),
            self.record(self.digest(self.pixels(3)), "missing-final.png", role="locked-final"),
            self.record(self.digest(self.pixels(4)), "missing-unassigned.png", role="unassigned"),
            self.record(self.digest(self.pixels(5)), "missing-no-role.png", role=None),
            self.record(
                self.digest(self.pixels(6)),
                "missing-current.png",
                role="validation",
                batch_id="B1",
            ),
            self.record(
                self.digest(self.pixels(7)),
                "missing-equal-cutoff.png",
                created_utc=self.cutoff,
            ),
            self.record(
                self.digest(self.pixels(8)),
                "missing-future.png",
                created_utc="2026-10-14T00:00:00Z",
            ),
            self.record(
                self.digest(self.pixels(9)),
                "missing-other-batch.png",
                role="validation",
                batch_id="B2",
            ),
            self.record(
                self.digest(self.pixels(10)),
                "missing-unknown-batch.png",
                batch_id=None,
            ),
        ]
        write_role_manifest(self.manifest, [eligible, *blocked])

        X, y, records = load_training_data(
            self.manifest,
            cutoff=self.cutoff,
            current_batch="B1",
            allowed_batches={"B0"},
        )

        self.assertEqual(X.shape, (1, 784))
        self.assertEqual(X.dtype, np.uint8)
        np.testing.assert_array_equal(X[0], pixels.reshape(784))
        np.testing.assert_array_equal(y, np.asarray([4], dtype=np.int64))
        self.assertEqual(tuple(record.sample_hash for record in records), (eligible.sample_hash,))

    def test_training_selection_requires_user_label_and_prior_timestamp(self) -> None:
        records = (
            self.record("a" * 64, "a.png", label=None, label_source="prediction"),
            self.record("b" * 64, "b.png", label=None, label_source=None),
            self.record("c" * 64, "c.png", created_utc=None),
            self.record("d" * 64, "d.png", role="validation"),
            self.record(
                "e" * 64,
                "e.png",
                role="validation",
                batch_id="B1",
                reviewed_utc="2026-10-13T12:00:00Z",
            ),
            self.record("f" * 64, "f.png", role="validation", batch_id="B2"),
        )
        self.assertEqual(select_training_records(records, self.cutoff), ())

    def test_future_batch_requires_review_before_training_cutoff(self) -> None:
        reviewed_before_cutoff = self.promoted_record(
            "a" * 64,
            "already-reviewed.png",
            batch_id="B1",
            reviewed_utc="2026-10-13T11:59:59Z",
            scored_utc="2026-10-13T11:59:59Z",
            promoted_utc="2026-10-13T11:59:59Z",
        )
        reviewed_at_cutoff = self.promoted_record(
            "b" * 64,
            "reviewed-at-cutoff.png",
            batch_id="B1",
            reviewed_utc=self.cutoff,
            scored_utc=self.cutoff,
            promoted_utc=self.cutoff,
        )
        not_yet_reviewed = self.record(
            "c" * 64,
            "not-reviewed.png",
            role="validation",
            batch_id="B1",
        )

        selected = select_training_records(
            (reviewed_before_cutoff, reviewed_at_cutoff, not_yet_reviewed),
            cutoff=self.cutoff,
            current_batch="B2",
            allowed_batches={"B1"},
        )

        self.assertEqual(selected, (reviewed_before_cutoff,))

    def test_role_manifest_reader_returns_metadata_without_reading_pixels(self) -> None:
        broken_path = self.record("e" * 64, "not-present.png", role="validation")
        write_role_manifest(self.manifest, [broken_path])
        root, records = read_role_manifest(self.manifest)
        self.assertEqual(root, self.root.resolve())
        self.assertEqual(records, (broken_path,))
        X, y, loaded = load_training_data(self.manifest, cutoff=self.cutoff)
        self.assertEqual(X.shape, (0, 784))
        self.assertEqual(y.shape, (0,))
        self.assertEqual(loaded, ())

    def test_selected_path_escape_is_rejected(self) -> None:
        record = self.record("f" * 64, "../outside.png")
        with self.assertRaisesRegex(DatasetRoleError, "contained relative path"):
            write_role_manifest(self.manifest, [record])

    def test_selected_pixel_hash_mismatch_is_rejected(self) -> None:
        pixels = self.pixels(11)
        image_path = self.save_image("tampered", pixels)
        record = self.record("0" * 64, image_path)
        write_role_manifest(self.manifest, [record])
        with self.assertRaisesRegex(DatasetRoleError, "sample_hash does not match"):
            load_training_data(self.manifest, cutoff=self.cutoff)

    def test_duplicate_hash_across_roles_is_rejected(self) -> None:
        shared_hash = "1" * 64
        records = (
            self.record(shared_hash, "train.png", role="train"),
            self.record(shared_hash, "validation.png", role="validation"),
        )
        with self.assertRaisesRegex(DatasetRoleError, "across roles"):
            select_training_records(records, self.cutoff)

    def test_predicted_label_cannot_be_stored_as_true_label(self) -> None:
        invalid = self.record("2" * 64, "x.png", label_source="model-prediction")
        with self.assertRaisesRegex(DatasetRoleError, "label_source"):
            write_role_manifest(self.manifest, [invalid])

    def test_timezone_naive_creation_time_is_rejected(self) -> None:
        invalid = self.record("3" * 64, "x.png", created_utc="2026-10-12T12:00:00")
        with self.assertRaisesRegex(DatasetRoleError, "UTC timezone"):
            write_role_manifest(self.manifest, [invalid])

    def test_missing_validation_final_current_and_later_roles_never_load_pixels(self) -> None:
        pixels = self.pixels(20)
        eligible = self.record(self.digest(pixels), self.save_image("b0", pixels))
        records = (
            eligible,
            self.record("a" * 64, "missing-unassigned.png", role=None),
            self.record("b" * 64, "missing-validation.png", role="validation", batch_id="B1", label=None, label_source=None),
            self.record("c" * 64, "missing-final.png", role="locked-final", batch_id="B4"),
            self.promoted_record("d" * 64, "missing-current.png", batch_id="B1"),
            self.promoted_record("e" * 64, "missing-later.png", batch_id="B2"),
        )
        write_role_manifest(self.manifest, records)

        X, y, selected = load_training_data(
            self.manifest,
            cutoff=self.cutoff,
            current_batch="B1",
        )

        self.assertEqual(tuple(record.sample_hash for record in selected), (eligible.sample_hash,))
        np.testing.assert_array_equal(X[0], pixels.reshape(784))
        np.testing.assert_array_equal(y, np.asarray([4], dtype=np.int64))

    def test_current_batch_order_allows_only_earlier_promoted_batches(self) -> None:
        b1_pixels = self.pixels(21)
        b2_pixels = self.pixels(22)
        b1 = self.promoted_record(self.digest(b1_pixels), self.save_image("b1", b1_pixels))
        b2 = self.promoted_record(
            self.digest(b2_pixels), self.save_image("b2", b2_pixels), batch_id="B2"
        )

        selected = select_training_records((b1, b2), self.cutoff, current_batch="B2")

        self.assertEqual(selected, (b1,))

    def test_rolling_batch_requires_predict_then_user_score_then_promote(self) -> None:
        records = (
            self.record("1" * 64, "images/b1a.png", role="validation", batch_id="B1", label=None, label_source=None, created_utc="2026-10-13T10:00:00Z"),
            self.record("2" * 64, "images/b1b.png", role="validation", batch_id="B1", label=None, label_source=None, created_utc="2026-10-13T10:00:00Z"),
        )
        predicted = archive_batch_predictions(
            records,
            np.asarray([7, 4], dtype=np.int64),
            model_version="toy-nb-v1",
            train_cutoff="2026-10-13T09:00:00Z",
            predicted_utc="2026-10-13T10:30:00Z",
        )
        self.assertEqual(tuple(record.batch_state for record in predicted), ("predicted", "predicted"))
        self.assertTrue(all(record.label is None for record in predicted))
        with self.assertRaisesRegex(DatasetRoleError, "lifecycle state"):
            promote_scored_batch(predicted, promoted_utc="2026-10-13T11:06:00Z")

        scored, score = score_batch_predictions(
            predicted,
            np.asarray([7, 5], dtype=np.int64),
            reviewed_utc="2026-10-13T11:00:00Z",
            scored_utc="2026-10-13T11:05:00Z",
        )
        self.assertEqual(score.sample_count, 2)
        self.assertEqual(score.correct_count, 1)
        self.assertEqual(score.accuracy, 0.5)
        self.assertTrue(all(record.label_source == "user" for record in scored))
        self.assertEqual(tuple(record.label for record in scored), (7, 5))
        with self.assertRaisesRegex(DatasetRoleError, "after scoring"):
            promote_scored_batch(scored, promoted_utc="2026-10-13T11:04:00Z")

        promoted = promote_scored_batch(scored, promoted_utc="2026-10-13T11:06:00Z")
        self.assertTrue(all(record.role == "train" for record in promoted))
        self.assertTrue(all(record.batch_state == "promoted" for record in promoted))
        self.assertEqual(
            select_training_records(promoted, "2026-10-13T11:06:00Z", current_batch="B2"),
            (),
        )
        self.assertEqual(
            select_training_records(promoted, "2026-10-13T11:07:00Z", current_batch="B2"),
            promoted,
        )

    def test_batch_prediction_cutoff_and_prior_batch_order_are_enforced(self) -> None:
        b2 = self.record(
            "3" * 64,
            "images/b2.png",
            role="validation",
            batch_id="B2",
            label=None,
            label_source=None,
            created_utc="2026-10-13T10:00:00Z",
        )
        with self.assertRaisesRegex(DatasetRoleError, "B1 must be scored and promoted"):
            archive_batch_predictions(
                (b2,),
                [2],
                model_version="toy-v1",
                train_cutoff="2026-10-13T09:00:00Z",
                predicted_utc="2026-10-13T10:30:00Z",
            )
        with self.assertRaisesRegex(DatasetRoleError, "precede current batch creation"):
            archive_batch_predictions(
                (b2,),
                [2],
                model_version="toy-v1",
                train_cutoff="2026-10-13T10:00:00Z",
                predicted_utc="2026-10-13T10:30:00Z",
                prior_batch_states={"B1": "promoted"},
            )

    def test_b4_can_be_predicted_and_scored_but_never_promoted(self) -> None:
        b4 = self.record(
            "4" * 64,
            "images/b4.png",
            role="locked-final",
            batch_id="B4",
            label=None,
            label_source=None,
            created_utc="2026-10-13T10:00:00Z",
        )
        history = {"B1": "promoted", "B2": "promoted", "B3": "promoted"}
        with self.assertRaisesRegex(DatasetRoleError, "selection to be locked"):
            archive_batch_predictions(
                (b4,),
                [3],
                model_version="locked-v1",
                train_cutoff="2026-10-13T09:00:00Z",
                predicted_utc="2026-10-13T10:30:00Z",
                prior_batch_states=history,
            )
        predicted = archive_batch_predictions(
            (b4,),
            [3],
            model_version="locked-v1",
            train_cutoff="2026-10-13T09:00:00Z",
            predicted_utc="2026-10-13T10:30:00Z",
            prior_batch_states=history,
            final_selection_locked=True,
        )
        scored, _ = score_batch_predictions(
            predicted,
            [3],
            reviewed_utc="2026-10-13T11:00:00Z",
        )
        with self.assertRaisesRegex(DatasetRoleError, "B4 is locked-final"):
            promote_scored_batch(scored, promoted_utc="2026-10-13T11:01:00Z")

    def test_utc_cutoffs_use_aware_instants_and_exclude_equal_timestamp(self) -> None:
        before = self.record(
            "5" * 64,
            "before.png",
            created_utc="2026-10-13T11:59:59.900000Z",
        )
        equal = self.record("6" * 64, "equal.png", created_utc="2026-10-13T12:00:00Z")
        cutoff = datetime.fromisoformat("2026-10-13T12:00:00+00:00")
        self.assertEqual(select_training_records((before, equal), cutoff), (before,))
        with self.assertRaisesRegex(DatasetRoleError, "timezone"):
            select_training_records((before,), "2026-10-13T12:00:00")

    def test_duplicate_hash_across_manifests_fails_before_image_decode(self) -> None:
        shared_hash = "7" * 64
        first = self.root / "first.json"
        second = self.root / "second.json"
        write_role_manifest(first, [self.record(shared_hash, "missing-train.png")])
        write_role_manifest(second, [self.record(shared_hash, "missing-validation.png", role="validation")])
        with self.assertRaisesRegex(DatasetRoleError, "across roles"):
            load_training_manifests((first, second), cutoff=self.cutoff)

    def test_legacy_csv_import_writes_separate_unassigned_manifest(self) -> None:
        csv_path = self.root / "labels.csv"
        csv_path.write_text(
            "sample_id,image_path,label,created_utc\n"
            f"{'4' * 64},images/not-read.png,7,2026-10-12T08:00:00Z\n",
            encoding="utf-8",
        )
        before = csv_path.read_bytes()
        manifest_path = self.root / "legacy_roles.json"

        result = import_legacy_manual_csv(csv_path, manifest_path)

        self.assertEqual(result, manifest_path)
        self.assertEqual(csv_path.read_bytes(), before)
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(document["schema_version"], ROLE_MANIFEST_SCHEMA)
        self.assertEqual(document["image_root"], ".")
        root, records = read_role_manifest(manifest_path)
        self.assertEqual(root, self.root.resolve())
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0].role)
        self.assertEqual(records[0].batch_id, "B0")
        self.assertIsNone(records[0].session_id)
        self.assertEqual(records[0].label_source, "user")
        self.assertIsNone(records[0].transform_version)
        X, y, selected = load_training_data(manifest_path, cutoff=self.cutoff)
        self.assertEqual(X.shape, (0, 784))
        self.assertEqual(y.shape, (0,))
        self.assertEqual(selected, ())

    def test_legacy_role_assignment_must_be_explicit_and_manifest_never_overwrites(self) -> None:
        pixels = self.pixels(12)
        sample_hash = self.digest(pixels)
        csv_path = self.root / "labels.csv"
        csv_path.write_text(
            "sample_id,image_path,label,created_utc\n"
            f"{sample_hash},images/{sample_hash}.png,6,2026-10-12T08:00:00Z\n",
            encoding="utf-8",
        )
        manifest_path = self.root / "legacy_roles.json"
        import_legacy_manual_csv(
            csv_path,
            manifest_path,
            role_by_sample_hash={sample_hash: "train"},
        )
        _, records = read_role_manifest(manifest_path)
        self.assertEqual(records[0].role, "train")
        with self.assertRaisesRegex(DatasetRoleError, "refusing to replace"):
            import_legacy_manual_csv(csv_path, manifest_path)


class TrainOnlyMNISTLoaderTests(unittest.TestCase):
    count = 60_000

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_train_files(self) -> None:
        image_path = self.root / "train-images-idx3-ubyte.gz"
        label_path = self.root / "train-labels-idx1-ubyte.gz"
        with gzip.open(image_path, "wb", compresslevel=1) as stream:
            stream.write(struct.pack(">IIII", 2051, self.count, 28, 28))
            stream.write(bytes(self.count * 28 * 28))
        with gzip.open(label_path, "wb", compresslevel=1) as stream:
            stream.write(struct.pack(">II", 2049, self.count))
            stream.write(bytes(index % 10 for index in range(self.count)))

    def test_loader_reads_only_canonical_train_files(self) -> None:
        self.write_train_files()
        (self.root / "t10k-images-idx3-ubyte.gz").write_bytes(b"not a gzip file")
        (self.root / "t10k-labels-idx1-ubyte.gz").write_bytes(b"not a gzip file")

        images, labels = load_mnist_training_data(self.root)

        self.assertEqual(images.shape, (self.count, 784))
        self.assertEqual(images.dtype, np.uint8)
        self.assertEqual(labels.shape, (self.count,))
        self.assertEqual(labels.dtype, np.int64)
        self.assertEqual(labels[:12].tolist(), list(range(10)) + [0, 1])

    def test_test_files_cannot_substitute_for_missing_train_files(self) -> None:
        (self.root / "t10k-images-idx3-ubyte.gz").write_bytes(b"sentinel")
        (self.root / "t10k-labels-idx1-ubyte.gz").write_bytes(b"sentinel")

        with self.assertRaisesRegex(DatasetRoleError, "training IDX files are missing"):
            load_mnist_training_data(self.root)

    def test_malformed_train_idx_is_rejected(self) -> None:
        with gzip.open(self.root / "train-images-idx3-ubyte.gz", "wb") as stream:
            stream.write(struct.pack(">IIII", 2051, 2, 28, 28))
        with gzip.open(self.root / "train-labels-idx1-ubyte.gz", "wb") as stream:
            stream.write(struct.pack(">II", 2049, 2))

        with self.assertRaisesRegex(DatasetRoleError, "does not match MNIST train"):
            load_mnist_training_data(self.root)


if __name__ == "__main__":
    unittest.main()
