"""Isolated tests for validated and atomic manual drawing storage."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assignment2 import manual_data


class ManualDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "manual"

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def sample(seed: int = 1) -> np.ndarray:
        pixels = np.zeros((1, 784), dtype=np.uint8)
        pixels[0, seed] = 180 + seed
        pixels[0, 100 + seed] = 90
        return pixels

    def csv_records(self) -> list[dict[str, str]]:
        with (self.root / "labels.csv").open("r", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def write_records(self, rows: list[dict[str, str]], fields=manual_data.CSV_FIELDS) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "labels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_round_trip_preserves_pixels_label_schema_and_hash(self) -> None:
        X = self.sample()
        saved = manual_data.save_manual_sample(X, np.int64(7), self.root)

        expected_id = hashlib.sha256(X.reshape(28, 28).tobytes()).hexdigest()
        self.assertEqual(saved["sample_id"], expected_id)
        self.assertEqual(saved["image_path"], f"images/{expected_id}.png")
        self.assertEqual(saved["label"], 7)
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["sample_count"], 1)
        self.assertTrue(saved["created_utc"].endswith("Z"))
        self.assertEqual(tuple(self.csv_records()[0]), manual_data.CSV_FIELDS)

        image_path = self.root / saved["image_path"]
        from PIL import Image

        with Image.open(image_path) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (28, 28))
        loaded_X, loaded_y = manual_data.load_manual_data(self.root)
        self.assertEqual(loaded_X.dtype, np.uint8)
        self.assertEqual(loaded_X.shape, (1, 784))
        self.assertEqual(loaded_y.dtype, np.int64)
        np.testing.assert_array_equal(loaded_X, X)
        np.testing.assert_array_equal(loaded_y, np.array([7], dtype=np.int64))

    def test_missing_directory_or_csv_is_empty_without_creating_files(self) -> None:
        X, y = manual_data.load_manual_data(self.root)
        self.assertEqual(X.shape, (0, 784))
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(y.shape, (0,))
        self.assertEqual(y.dtype, np.int64)
        self.assertFalse(self.root.exists())

        (self.root / "images").mkdir(parents=True)
        (self.root / "images" / "orphan.png").write_bytes(b"ignored orphan")
        X, y = manual_data.load_manual_data(self.root)
        self.assertEqual((X.shape, y.shape), ((0, 784), (0,)))
        self.assertFalse((self.root / "labels.csv").exists())

        default_root = Path(self.temp.name) / "default-manual"
        with mock.patch.object(manual_data, "DEFAULT_MANUAL_DIR", default_root):
            default_X, default_y = manual_data.load_manual_data()
        self.assertEqual(default_X.shape, (0, 784))
        self.assertEqual(default_y.shape, (0,))
        self.assertFalse(default_root.exists())

    def test_identical_sample_is_idempotent_and_conflicting_label_is_rejected(self) -> None:
        X = self.sample(2)
        first = manual_data.save_manual_sample(X, 3, self.root)
        csv_before = (self.root / "labels.csv").read_bytes()
        second = manual_data.save_manual_sample(X.copy(), 3, self.root)
        self.assertFalse(second["saved"])
        self.assertEqual(second["sample_count"], 1)
        self.assertEqual(second["created_utc"], first["created_utc"])
        self.assertEqual((self.root / "labels.csv").read_bytes(), csv_before)
        with self.assertRaisesRegex(manual_data.ManualDataError, "different label"):
            manual_data.save_manual_sample(X, 4, self.root)
        self.assertEqual((self.root / "labels.csv").read_bytes(), csv_before)
        self.assertEqual(manual_data.load_manual_data(self.root)[1].tolist(), [3])

    def test_invalid_input_is_rejected_before_creating_manual_directory(self) -> None:
        cases = (
            (np.zeros((784,), dtype=np.uint8), 1),
            (np.zeros((1, 784), dtype=np.int16), 1),
            (np.zeros((1, 784), dtype=np.uint8), 1),
            (self.sample(), True),
            (self.sample(), 1.0),
            (self.sample(), -1),
            (self.sample(), 10),
        )
        for X, label in cases:
            with self.subTest(shape=getattr(X, "shape", None), dtype=getattr(X, "dtype", None), label=label):
                with self.assertRaises(manual_data.ManualDataError):
                    manual_data.save_manual_sample(X, label, self.root)
        self.assertFalse(self.root.exists())

    def test_wrong_header_and_duplicate_sample_id_are_rejected(self) -> None:
        self.write_records([], fields=("sample_id", "label"))
        with self.assertRaisesRegex(manual_data.ManualDataError, "header"):
            manual_data.load_manual_data(self.root)

        self.root.joinpath("labels.csv").unlink()
        saved = manual_data.save_manual_sample(self.sample(3), 5, self.root)
        row = self.csv_records()[0]
        self.write_records([row, row])
        with self.assertRaisesRegex(manual_data.ManualDataError, "duplicate sample_id"):
            manual_data.load_manual_data(self.root)
        self.assertTrue((self.root / saved["image_path"]).is_file())

    def test_unsafe_image_path_and_invalid_label_are_rejected(self) -> None:
        manual_data.save_manual_sample(self.sample(4), 6, self.root)
        row = self.csv_records()[0]
        row["image_path"] = "images/../../outside.png"
        self.write_records([row])
        with self.assertRaisesRegex(manual_data.ManualDataError, "unsafe or invalid image_path"):
            manual_data.load_manual_data(self.root)

        row["image_path"] = f"images/{row['sample_id']}.png"
        row["label"] = "10"
        self.write_records([row])
        with self.assertRaisesRegex(manual_data.ManualDataError, "invalid label"):
            manual_data.load_manual_data(self.root)

    def test_corrupt_image_pixels_or_format_are_rejected(self) -> None:
        from PIL import Image

        saved = manual_data.save_manual_sample(self.sample(5), 2, self.root)
        image_path = self.root / saved["image_path"]
        Image.fromarray(np.full((28, 28), 1, dtype=np.uint8)).save(image_path, format="PNG")
        with self.assertRaisesRegex(manual_data.ManualDataError, "does not match its sample_id"):
            manual_data.load_manual_data(self.root)

        Image.fromarray(np.zeros((28, 28, 3), dtype=np.uint8)).save(image_path, format="PNG")
        with self.assertRaisesRegex(manual_data.ManualDataError, "28x28 grayscale"):
            manual_data.load_manual_data(self.root)

        Image.fromarray(np.zeros((28, 28), dtype=np.uint8)).save(image_path, format="JPEG")
        with self.assertRaisesRegex(manual_data.ManualDataError, "28x28 grayscale"):
            manual_data.load_manual_data(self.root)

    def test_symlink_escape_is_rejected_when_symlinks_are_available(self) -> None:
        saved = manual_data.save_manual_sample(self.sample(6), 8, self.root)
        image_path = self.root / saved["image_path"]
        outside = Path(self.temp.name) / "outside.png"
        outside.write_bytes(image_path.read_bytes())
        image_path.unlink()
        try:
            image_path.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable in this environment: {exc}")
        with self.assertRaisesRegex(manual_data.ManualDataError, "outside"):
            manual_data.load_manual_data(self.root)

    def test_resolved_external_image_target_is_rejected(self) -> None:
        self.root.mkdir(parents=True)
        outside = Path(self.temp.name) / "outside.png"
        outside.write_bytes(b"outside")
        with self.assertRaisesRegex(manual_data.ManualDataError, "outside"):
            manual_data._resolve_inside(outside, self.root.resolve(), description="test image")

    def test_csv_replace_failure_keeps_old_dataset_and_ignores_orphan(self) -> None:
        first = self.sample(7)
        second = self.sample(8)
        manual_data.save_manual_sample(first, 1, self.root)
        old_csv = (self.root / "labels.csv").read_bytes()
        actual_replace = manual_data.os.replace
        csv_path = self.root / "labels.csv"

        def fail_csv_replace(source, destination):
            if Path(destination) == csv_path:
                raise OSError("injected CSV commit failure")
            return actual_replace(source, destination)

        with mock.patch.object(manual_data.os, "replace", side_effect=fail_csv_replace):
            with self.assertRaisesRegex(OSError, "injected CSV commit failure"):
                manual_data.save_manual_sample(second, 2, self.root)

        self.assertEqual((self.root / "labels.csv").read_bytes(), old_csv)
        loaded_X, loaded_y = manual_data.load_manual_data(self.root)
        np.testing.assert_array_equal(loaded_X, first)
        np.testing.assert_array_equal(loaded_y, np.array([1], dtype=np.int64))
        orphan_id = hashlib.sha256(second.reshape(28, 28).tobytes()).hexdigest()
        self.assertTrue((self.root / "images" / f"{orphan_id}.png").is_file())
        self.assertFalse(list(self.root.glob(".labels-*.tmp")))

    def test_image_replace_failure_preserves_csv_and_cleans_only_temp_image(self) -> None:
        self.root.mkdir(parents=True)
        (self.root / "labels.csv").write_text(",".join(manual_data.CSV_FIELDS) + "\n", encoding="utf-8")
        old_csv = (self.root / "labels.csv").read_bytes()
        with mock.patch.object(manual_data.os, "replace", side_effect=OSError("injected image failure")):
            with self.assertRaisesRegex(OSError, "injected image failure"):
                manual_data.save_manual_sample(self.sample(9), 9, self.root)
        self.assertEqual((self.root / "labels.csv").read_bytes(), old_csv)
        self.assertEqual(list((self.root / "images").iterdir()), [])

    def test_absolute_module_import_works_from_an_unrelated_directory(self) -> None:
        module_path = PROJECT_ROOT / "assignment2" / "manual_data.py"
        script = (
            "import importlib.util, pathlib, sys; "
            "p=pathlib.Path(sys.argv[1]); "
            "s=importlib.util.spec_from_file_location('manual_data_probe', p); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert m.DEFAULT_MANUAL_DIR == p.resolve().parent / 'manual'"
        )
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(module_path)],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, msg=result.stderr)


if __name__ == "__main__":
    unittest.main()
