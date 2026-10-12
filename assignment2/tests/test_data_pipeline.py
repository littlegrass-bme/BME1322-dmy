"""Tests for the MNIST data pipeline."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ASSIGNMENT2_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ASSIGNMENT2_DIR.parent
if str(ASSIGNMENT2_DIR) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT2_DIR))

from data_pipeline import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DatasetIntegrityError,
    OfficialTestData,
    ValidationData,
    _prepare_model_arrays,
    _verify_sha256,
    load_official_test,
    load_validation_data,
    resolve_data_dir,
    save_split_artifacts,
    stratified_split_indices,
)


def _toy_labels() -> np.ndarray:
    counts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 15]
    return np.concatenate(
        [np.full(count, class_id, dtype=np.int64) for class_id, count in enumerate(counts)]
    )


def _directory_snapshot(root: Path) -> tuple[bool, tuple[tuple[str, str, str], ...]]:
    """Capture directory existence, relative entries, and file content hashes."""
    if not root.exists():
        return False, ()

    entries: list[tuple[str, str, str]] = []
    paths = sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix())
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append((relative, "file", digest))
        elif path.is_dir():
            entries.append((relative, "directory", ""))
        else:
            entries.append((relative, "other", ""))
    return True, tuple(entries)


class StratifiedSplitTests(unittest.TestCase):
    def test_largest_remainder_ties_coverage_and_reproducibility(self) -> None:
        labels = _toy_labels()
        fit_a, validation_a, quotas = stratified_split_indices(
            labels, validation_size=10, seed=2026
        )
        fit_b, validation_b, quotas_b = stratified_split_indices(
            labels, validation_size=10, seed=2026
        )

        self.assertEqual(quotas, {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 2, 9: 2})
        self.assertEqual(quotas_b, quotas)
        self.assertEqual(fit_a.size, 50)
        self.assertEqual(validation_a.size, 10)
        self.assertTrue(np.array_equal(fit_a, fit_b))
        self.assertTrue(np.array_equal(validation_a, validation_b))
        self.assertEqual(np.intersect1d(fit_a, validation_a).size, 0)
        self.assertTrue(np.array_equal(np.sort(np.concatenate((fit_a, validation_a))), np.arange(labels.size)))
        observed_validation_counts = np.bincount(labels[validation_a], minlength=10)
        self.assertTrue(
            np.array_equal(observed_validation_counts, np.array([quotas[i] for i in range(10)]))
        )

    def test_invalid_split_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([], dtype=np.int64), validation_size=0)
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([0, 1]), validation_size=0)
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([0, 1]), validation_size=2)
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([0.0, 1.0]), validation_size=1)
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([0, 10]), validation_size=1)
        with self.assertRaises(ValueError):
            stratified_split_indices(np.asarray([[0, 1]]), validation_size=1)


class IntegrityTests(unittest.TestCase):
    def test_sha256_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "sample.bin"
            path.write_bytes(b"MNIST test fixture")
            with self.assertRaises(DatasetIntegrityError):
                _verify_sha256(path, "0" * 64)

    def test_model_array_shape_dtype_and_label_checks(self) -> None:
        with self.assertRaises(DatasetIntegrityError):
            _prepare_model_arrays(
                np.zeros((2, 28, 28), dtype=np.uint8),
                np.zeros((2,), dtype=np.uint8),
                "train",
            )
        with self.assertRaises(DatasetIntegrityError):
            _prepare_model_arrays(
                np.zeros((10_000, 28, 28), dtype=np.uint8),
                np.zeros((9_999,), dtype=np.uint8),
                "test",
            )
        with self.assertRaises(DatasetIntegrityError):
            _prepare_model_arrays(
                np.zeros((10_000, 28, 28), dtype=np.float32),
                np.zeros((10_000,), dtype=np.uint8),
                "test",
            )
        labels = np.zeros((10_000,), dtype=np.uint8)
        labels[-1] = 10
        with self.assertRaises(DatasetIntegrityError):
            _prepare_model_arrays(
                np.zeros((10_000, 28, 28), dtype=np.uint8), labels, "test"
            )

    def test_paths_are_module_relative(self) -> None:
        self.assertEqual(resolve_data_dir(), DEFAULT_DATA_DIR.resolve())
        self.assertEqual(
            resolve_data_dir("assignment2-data/mnist"), DEFAULT_DATA_DIR.resolve()
        )

    def test_explicit_artifact_saving_round_trips(self) -> None:
        sample = ValidationData(
            X_fit=np.zeros((2, 784), dtype=np.uint8),
            y_fit=np.asarray([0, 1], dtype=np.int64),
            X_validation=np.zeros((1, 784), dtype=np.uint8),
            y_validation=np.asarray([2], dtype=np.int64),
            fit_indices=np.asarray([0, 1], dtype=np.int64),
            validation_indices=np.asarray([2], dtype=np.int64),
            metadata={"seed": 2026, "verified_file_sha256": {"train.gz": "abc"}},
        )
        with tempfile.TemporaryDirectory() as temporary_dir:
            indices_path, metadata_path = save_split_artifacts(sample, temporary_dir)
            self.assertTrue(indices_path.is_file())
            self.assertTrue(metadata_path.is_file())
            with np.load(indices_path) as saved_indices:
                self.assertTrue(np.array_equal(saved_indices["fit_indices"], [0, 1]))
                self.assertTrue(np.array_equal(saved_indices["validation_indices"], [2]))
            with metadata_path.open("r", encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), sample.metadata)

    def test_import_has_no_dataset_or_output_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            temporary_root = Path(temporary_dir)

            def run_import(module_dir: Path, runs_dir: Path, cwd: Path) -> None:
                cwd.mkdir()
                before = _directory_snapshot(runs_dir)
                code = "\n".join(
                    (
                        "from __future__ import annotations",
                        "import hashlib",
                        "import json",
                        "import sys",
                        "from pathlib import Path",
                        inspect.getsource(_directory_snapshot),
                        f"module_dir = Path({str(module_dir)!r})",
                        f"runs_dir = Path({str(runs_dir)!r})",
                        "before = _directory_snapshot(runs_dir)",
                        "sys.path.insert(0, str(module_dir))",
                        "import data_pipeline",
                        "after = _directory_snapshot(runs_dir)",
                        "assert after == before, 'import changed assignment2/runs'",
                        "print(json.dumps(after, sort_keys=True))",
                    )
                )
                completed = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=cwd,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    json.loads(completed.stdout),
                    json.loads(json.dumps(before)),
                )
                self.assertEqual(_directory_snapshot(runs_dir), before)
                self.assertEqual(list(cwd.iterdir()), [])

            sandbox_module_dir = temporary_root / "sandbox" / "assignment2"
            sandbox_module_dir.mkdir(parents=True)
            (sandbox_module_dir / "data_pipeline.py").write_bytes(
                (ASSIGNMENT2_DIR / "data_pipeline.py").read_bytes()
            )
            sandbox_runs_dir = sandbox_module_dir / "runs"
            self.assertEqual(_directory_snapshot(sandbox_runs_dir), (False, ()))
            run_import(
                sandbox_module_dir,
                sandbox_runs_dir,
                temporary_root / "empty-runs-cwd",
            )
            self.assertEqual(_directory_snapshot(sandbox_runs_dir), (False, ()))

            actual_runs_dir = ASSIGNMENT2_DIR / "runs"
            actual_runs_before = _directory_snapshot(actual_runs_dir)
            run_import(
                ASSIGNMENT2_DIR,
                actual_runs_dir,
                temporary_root / "existing-runs-cwd",
            )
            self.assertEqual(_directory_snapshot(actual_runs_dir), actual_runs_before)

            fixture_root = temporary_root / "snapshot-fixture"
            fixture_root.mkdir()
            fixture_file = fixture_root / "result.bin"
            fixture_file.write_bytes(b"original content")
            content_snapshot = _directory_snapshot(fixture_root)
            fixture_file.write_bytes(b"modified content")
            self.assertNotEqual(content_snapshot, _directory_snapshot(fixture_root))
            fixture_file.write_bytes(b"original content")
            path_snapshot = _directory_snapshot(fixture_root)
            (fixture_root / "new-result.bin").write_bytes(b"new content")
            self.assertNotEqual(path_snapshot, _directory_snapshot(fixture_root))


REAL_DATA_AVAILABLE = all(
    (DEFAULT_DATA_DIR / filename).is_file()
    for filename in (
        "manifest.json",
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
)


@unittest.skipUnless(REAL_DATA_AVAILABLE, "course MNIST files are not available")
class RealMnistTests(unittest.TestCase):
    def test_real_splits_hashes_shapes_ranges_and_cwd_independence(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary_dir:
            try:
                os.chdir(temporary_dir)
                first = load_validation_data()
                second = load_validation_data()
                official_test = load_official_test()
            finally:
                os.chdir(original_cwd)

        self.assertEqual(first.X_fit.shape, (50_000, 784))
        self.assertEqual(first.y_fit.shape, (50_000,))
        self.assertEqual(first.X_validation.shape, (10_000, 784))
        self.assertEqual(first.y_validation.shape, (10_000,))
        self.assertEqual(first.X_fit.dtype, np.uint8)
        self.assertEqual(first.X_validation.dtype, np.uint8)
        self.assertEqual(first.y_fit.dtype, np.int64)
        self.assertEqual(first.y_validation.dtype, np.int64)
        self.assertEqual(int(first.X_fit.min()), 0)
        self.assertEqual(int(first.X_fit.max()), 255)
        self.assertTrue(np.array_equal(first.fit_indices, second.fit_indices))
        self.assertTrue(np.array_equal(first.validation_indices, second.validation_indices))
        self.assertEqual(np.intersect1d(first.fit_indices, first.validation_indices).size, 0)
        self.assertTrue(
            np.array_equal(
                np.sort(np.concatenate((first.fit_indices, first.validation_indices))),
                np.arange(60_000),
            )
        )
        self.assertEqual(
            first.metadata["validation_quotas"],
            {"0": 987, "1": 1124, "2": 993, "3": 1022, "4": 974,
             "5": 904, "6": 986, "7": 1044, "8": 975, "9": 991},
        )
        self.assertFalse(hasattr(first, "X_test"))
        self.assertIsInstance(official_test, OfficialTestData)
        self.assertEqual(official_test.X_test.shape, (10_000, 784))
        self.assertEqual(official_test.y_test.shape, (10_000,))
        self.assertEqual(official_test.X_test.dtype, np.uint8)
        self.assertEqual(official_test.y_test.dtype, np.int64)
        self.assertEqual(int(official_test.X_test.min()), 0)
        self.assertEqual(int(official_test.X_test.max()), 255)

        with (DEFAULT_DATA_DIR / "manifest.json").open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        for filename in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"):
            self.assertEqual(
                first.metadata["verified_file_sha256"][filename],
                manifest["sha256"][filename],
            )
        for filename in ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            self.assertEqual(
                official_test.metadata["verified_file_sha256"][filename],
                manifest["sha256"][filename],
            )
        self.assertEqual(
            sum(first.metadata["validation_class_counts"].values()), 10_000
        )
        self.assertEqual(sum(first.metadata["fit_class_counts"].values()), 50_000)


if __name__ == "__main__":
    unittest.main()
