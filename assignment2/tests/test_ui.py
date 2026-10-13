"""Tests for the optional Tkinter drawing UI and its image adapter."""

from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from assignment2 import bayes_net, manual_data, ui
from assignment2.naive_bayes import (
    CategoricalNaiveBayesClassifier,
    NaiveBayesClassifier,
)


class DrawingInputTests(unittest.TestCase):
    def test_blank_canvas_returns_none(self):
        self.assertIsNone(ui.prepare_model_input(Image.new("L", (280, 280), 0)))

    def test_horizontal_aspect_padding_shape_dtype_and_range(self):
        source = Image.new("L", (280, 280), 0)
        pixels = np.asarray(source).copy()
        pixels[100:150, 80:180] = 240
        result = ui.prepare_model_input(pixels)

        self.assertEqual(result.shape, (1, 784))
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertLessEqual(int(result.max()), 255)
        fitted = result.reshape(28, 28)
        ys, xs = np.nonzero(fitted)
        self.assertEqual((int(xs.min()), int(xs.max())), (4, 23))
        self.assertEqual((int(ys.min()), int(ys.max())), (9, 18))
        self.assertEqual(int(fitted.max()), 240)
        self.assertTrue(np.all(fitted[:9] == 0))
        self.assertTrue(np.all(fitted[19:] == 0))

    def test_vertical_aspect_and_centering_are_deterministic(self):
        source = np.zeros((280, 280), dtype=np.uint8)
        source[40:180, 95:165] = 255
        first = ui.prepare_model_input(source)
        second = ui.prepare_model_input(source.copy())
        np.testing.assert_array_equal(first, second)
        fitted = first.reshape(28, 28)
        ys, xs = np.nonzero(fitted)
        self.assertEqual((int(xs.min()), int(xs.max())), (9, 18))
        self.assertEqual((int(ys.min()), int(ys.max())), (4, 23))

    def test_v2_inference_and_saved_history_share_the_legacy_prepared28_boundary(self):
        source = np.zeros((280, 280), dtype=np.uint8)
        source[65:190, 103:158] = 255
        expected = ui.prepare_model_input(source)
        np.testing.assert_array_equal(ui.prepare_v2_input(source), expected)
        self.assertEqual(ui.TRANSFORM_VERSION, "ui-shared-prepared28-v1")

    def test_rejects_non_grayscale_or_out_of_range_arrays(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            ui.prepare_model_input(np.zeros((28, 28, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "0..255"):
            ui.prepare_model_input(np.full((28, 28), 300, dtype=np.int16))

    def test_feature_states_are_decoded_with_frozen_semantics(self):
        decoded = ui.decode_feature_states(
            np.asarray((3, 0, 3, 3, 3, 2, 4, 3, 4, 3), dtype=np.uint8)
        )
        self.assertEqual(tuple(item[0] for item in decoded), bayes_net.FEATURE_NAMES)
        self.assertEqual(decoded[6], ("H", 4, "≥2 holes"))
        self.assertEqual(decoded[7], ("C", 3, "≥3 components"))
        self.assertEqual(decoded[8], ("E", 4, "≥4 endpoints"))
        self.assertEqual(decoded[9], ("J", 3, "≥3 branches"))
        with self.assertRaisesRegex(ValueError, "out of range"):
            ui.decode_feature_states(np.asarray((0, 0, 0, 0, 0, 0, 5, 0, 0, 0)))

    def test_public_models_return_normalized_ten_class_posteriors(self):
        images = np.zeros((20, 784), dtype=np.uint8)
        for index in range(20):
            image = images[index].reshape(28, 28)
            image[3:24, 5 + index % 7 : 8 + index % 7] = 255
            image[3 + index % 5 : 6 + index % 5, 5:20] = 180
        labels = np.arange(20, dtype=np.int64) % 10
        for model in (
            NaiveBayesClassifier(alpha=1.0),
            CategoricalNaiveBayesClassifier(alpha=1.0),
            bayes_net.BayesNetClassifier(alpha=1.0),
        ):
            with self.subTest(model=type(model).__name__):
                model.fit(images, labels)
                label, probabilities = ui.predict_one(model, images[:1])
                self.assertIn(label, range(10))
                self.assertEqual(probabilities.shape, (10,))
                self.assertTrue(np.all(np.isfinite(probabilities)))
                self.assertTrue(np.all(probabilities >= 0.0))
                self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=12)

    def test_ui_keeps_legacy_and_v2_loader_modules_distinct(self):
        self.assertIsNot(ui.legacy_experiments, ui.v2_experiments)
        self.assertEqual(ui.legacy_experiments.__name__, "assignment2.experiments")
        self.assertEqual(ui.v2_experiments.__name__, "assignment2.research_v2.experiments")
        self.assertTrue(callable(ui.v2_experiments.fit_with_role_filter))

    def test_history_fit_uses_only_earlier_train_roles(self):
        from assignment2.research_v2 import dataset_roles

        class FitRecorder:
            def __init__(self):
                self.fit_args = None

            def fit(self, images, labels):
                self.fit_args = (np.asarray(images).copy(), np.asarray(labels).copy())
                return self

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_root = root / "images"
            image_root.mkdir()
            records = []
            pixels_by_role = {}
            for batch, role, label, fill in (
                ("B0", "train", 7, 71),
                ("B1", "validation", 9, 91),
            ):
                pixels = np.full((28, 28), fill, dtype=np.uint8)
                digest = __import__("hashlib").sha256(pixels.tobytes()).hexdigest()
                Image.fromarray(pixels).save(image_root / f"{digest}.png")
                pixels_by_role[batch] = pixels
                records.append(dataset_roles.SampleRecord(
                    sample_hash=digest,
                    image_path=f"images/{digest}.png",
                    created_utc="2026-10-01T00:00:00Z",
                    batch_id=batch,
                    session_id=None if batch == "B0" else "real-session-B1",
                    role=role,
                    transform_version="stored-28x28",
                    label_source="user",
                    label=label,
                    model_version=None,
                    train_cutoff=None,
                    predicted_utc=None,
                    reviewed_utc=None,
                    prediction=None,
                    batch_state=None,
                    scored_utc=None,
                    promoted_utc=None,
                ))
            manifest = root / "roles.json"
            dataset_roles.write_role_manifest(manifest, records, image_root=".")
            X = np.zeros((3, 784), dtype=np.uint8)
            y = np.zeros(3, dtype=np.int64)
            models = {name: FitRecorder() for name in ui.MODEL_NAMES}
            factories = {name: (lambda model=models[name]: model) for name in ui.MODEL_NAMES}
            loaded = ui.load_and_fit_models(
                manual_dir=root,
                model_factories=factories,
                data_protocol="teacher+history",
                current_batch="B2",
                train_data=(X, y),
                train_cutoff="2026-10-13T00:00:00Z",
                role_manifests=(manifest,),
            )

        self.assertEqual(set(loaded), set(ui.MODEL_NAMES))
        self.assertEqual(loaded.manual_samples, 1)
        self.assertEqual(len(loaded.manual_hashes), 1)
        for name, model in models.items():
            self.assertEqual(model.fit_args[1].tolist(), [0, 0, 0, 7])
            self.assertEqual(model.fit_args[0].shape[0], 4)

    def test_legacy_bn_safe_history_fit_and_prediction_use_raw_784_pixels(self):
        from assignment2.research_v2 import dataset_roles

        class ShapeRecordingBN(bayes_net.LegacyBayesNetClassifier):
            def fit(self, X, y):
                self.fit_input_shape = np.asarray(X).shape
                return super().fit(X, y)

            def predict(self, X):
                self.predict_input_shape = np.asarray(X).shape
                return super().predict(X)

            def predict_proba(self, X):
                self.predict_proba_input_shape = np.asarray(X).shape
                return super().predict_proba(X)

        teacher_images = np.zeros((20, 784), dtype=np.uint8)
        for index in range(20):
            image = teacher_images[index].reshape(28, 28)
            image[3:24, 5 + index % 7 : 8 + index % 7] = 255
            image[3 + index % 5 : 6 + index % 5, 5:20] = 180
        teacher_labels = np.arange(20, dtype=np.int64) % 10

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_root = root / "images"
            image_root.mkdir()
            records = []
            for batch, role, label, fill in (
                ("B0", "train", 7, 71),
                ("B1", "validation", 9, 91),
            ):
                pixels = np.zeros((28, 28), dtype=np.uint8)
                pixels[4:24, 10:14] = fill
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                Image.fromarray(pixels).save(image_root / f"{digest}.png")
                records.append(dataset_roles.SampleRecord(
                    sample_hash=digest,
                    image_path=f"images/{digest}.png",
                    created_utc="2026-10-01T00:00:00Z",
                    batch_id=batch,
                    session_id=None if batch == "B0" else "real-session-B1",
                    role=role,
                    transform_version="ui-shared-prepared28-v1",
                    label_source="user",
                    label=label,
                    model_version=None,
                    train_cutoff=None,
                    predicted_utc=None,
                    reviewed_utc=None,
                    prediction=None,
                    batch_state=None,
                    scored_utc=None,
                    promoted_utc=None,
                ))
            manifest = root / "roles.json"
            dataset_roles.write_role_manifest(manifest, records, image_root=".")
            factories = {
                "P-B": lambda: NaiveBayesClassifier(alpha=1.0),
                "P-C": lambda: CategoricalNaiveBayesClassifier(alpha=1.0),
                "BN": lambda: ShapeRecordingBN(alpha=1.0),
            }

            loaded = ui.load_and_fit_models(
                manual_dir=root,
                model_factories=factories,
                data_protocol="teacher+history",
                current_batch="B2",
                train_data=(teacher_images, teacher_labels),
                train_cutoff="2026-10-13T00:00:00Z",
                role_manifests=(manifest,),
            )

        self.assertEqual(loaded.manual_samples, 1)
        self.assertEqual(len(loaded.manual_hashes), 1)
        self.assertEqual(loaded["P-B"].n_features_in_, 784)
        self.assertEqual(loaded["P-C"].n_features_in_, 784)
        bn = loaded["BN"]
        self.assertEqual(bn.fit_input_shape, (21, 784))
        label, probabilities = ui.predict_one(bn, teacher_images[:1])
        self.assertIn(label, range(10))
        self.assertEqual(probabilities.shape, (10,))
        self.assertEqual(bn.predict_input_shape, (1, 784))
        self.assertEqual(bn.predict_proba_input_shape, (1, 784))

        teacher_only_bn = ShapeRecordingBN(alpha=1.0)
        teacher_only = ui.load_and_fit_models(
            model_factories={
                "P-B": lambda: NaiveBayesClassifier(alpha=1.0),
                "P-C": lambda: CategoricalNaiveBayesClassifier(alpha=1.0),
                "BN": lambda: teacher_only_bn,
            },
            data_protocol="teacher-only",
            train_data=(teacher_images, teacher_labels),
            train_cutoff="2026-10-13T00:00:00Z",
        )
        self.assertEqual(teacher_only.manual_samples, 0)
        self.assertEqual(teacher_only_bn.fit_input_shape, (20, 784))
        _label, _posterior = ui.predict_one(teacher_only_bn, teacher_images[:1])
        self.assertEqual(teacher_only_bn.predict_input_shape, (1, 784))
        self.assertEqual(teacher_only_bn.predict_proba_input_shape, (1, 784))

    def test_teacher_only_training_uses_empty_manifest_and_alpha_one(self):
        X = np.zeros((10, 784), dtype=np.uint8)
        y = np.arange(10, dtype=np.int64)
        recorder = mock.Mock()
        recorder.fit.return_value = recorder
        calls = []

        def safe_fit(model, teacher_X, teacher_y, manifest, cutoff, **kwargs):
            calls.append((manifest, cutoff, kwargs))
            model.fit(teacher_X, teacher_y)
            return model, ()

        with (
            mock.patch.object(ui, "_load_official_train", return_value=(X, y, {})),
            mock.patch.object(ui.v2_experiments, "fit_with_role_filter", side_effect=safe_fit),
            mock.patch.object(manual_data, "load_manual_data", side_effect=AssertionError("manual CSV bypass")),
            mock.patch.object(ui, "NaiveBayesClassifier", return_value=recorder) as pb,
            mock.patch.object(ui, "CategoricalNaiveBayesClassifier", return_value=recorder) as pc,
            mock.patch.object(ui, "LegacyBayesNetClassifier", return_value=recorder) as bn,
        ):
            loaded = ui.load_and_fit_models(train_data=(X, y), train_cutoff="2026-10-13T00:00:00Z")
        pb.assert_called_once_with(alpha=1.0)
        pc.assert_called_once_with(alpha=1.0)
        bn.assert_called_once_with(alpha=1.0)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call[0] == () for call in calls))
        self.assertTrue(all(call[1] == "2026-10-13T00:00:00Z" for call in calls))
        self.assertEqual(loaded.manual_samples, 0)

    def test_b0_manifest_must_match_the_fixed_one_time_hash_snapshot(self):
        from assignment2.research_v2 import dataset_roles

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "images").mkdir()
            digest = "1" * 64
            record = dataset_roles.SampleRecord(
                sample_hash=digest,
                image_path=f"images/{digest}.png",
                created_utc="2026-10-01T00:00:00Z",
                batch_id="B0",
                session_id=None,
                role="train",
                transform_version="legacy-snapshot",
                label_source="user",
                label=3,
                model_version=None,
                train_cutoff=None,
                predicted_utc=None,
                reviewed_utc=None,
                prediction=None,
                batch_state=None,
                scored_utc=None,
                promoted_utc=None,
            )
            dataset_roles.write_role_manifest(root / "roles_v2.json", (record,), image_root=".")
            provenance = {
                "role": "historical pool B0",
                "count": 1,
                "sample_hash_set_sha256": "0" * 64,
            }
            (root / "v2_provenance.json").write_text(
                json.dumps(provenance), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "fixed one-time provenance"):
                ui._history_manifest_paths(root, "B1")

    def test_history_legacy_and_v2_models_receive_the_same_cutoff(self):
        official_X = np.zeros((60_000, 784), dtype=np.uint8)
        official_y = np.zeros(60_000, dtype=np.int64)
        hashes = {"images_sha256": "train-images", "labels_sha256": "train-labels"}
        cache = {
            "N0": np.zeros((60_000, 10), dtype=np.uint8),
            "0.2": np.zeros((60_000, 12), dtype=np.uint8),
            "0.35": np.zeros((60_000, 12), dtype=np.uint8),
        }
        sample_hash = "a" * 64
        seen = {}

        with tempfile.TemporaryDirectory() as temp_dir:
            run = Path(temp_dir)
            (run / "final_lock.json").write_text("{}", encoding="utf-8")
            legacy = ui.FittedModelSet(
                {name: object() for name in ui.MODEL_NAMES},
                official_samples=60_000,
                manual_samples=1,
            )
            legacy.manual_hashes = (sample_hash,)

            def fit_legacy(**kwargs):
                seen["legacy"] = kwargs["train_cutoff"]
                legacy.train_cutoff = kwargs["train_cutoff"]
                return legacy

            def fit_v2(_arrays, _labels, *, manifests, current_batch, cutoff):
                seen["v2"] = cutoff
                self.assertEqual(manifests, (Path(temp_dir) / "B0.json",))
                self.assertEqual(current_batch, "B2")
                return ({key: object() for key in ui.v2_experiments.MODEL_KEYS}, (sample_hash,))

            with (
                mock.patch.object(ui, "_load_official_train", return_value=(official_X, official_y, hashes)),
                mock.patch.object(ui, "_verify_locked_run", return_value=(run, {"data_sha256": hashes}, cache)),
                mock.patch.object(ui, "_history_manifest_paths", return_value=(Path(temp_dir) / "B0.json",)),
                mock.patch.object(ui, "load_and_fit_models", side_effect=fit_legacy),
                mock.patch.object(ui, "_fit_v2_history_models", side_effect=fit_v2),
            ):
                bundle = ui.load_ui_models(
                    protocol="teacher+history", manual_dir=temp_dir, current_batch="B2"
                )

        self.assertEqual(seen["legacy"], seen["v2"])
        self.assertEqual(bundle.metadata["legacy_fit_cutoff"], bundle.metadata["train_cutoff"])

    def test_import_has_no_window_or_data_loading_side_effect(self):
        script = (
            "import tkinter; "
            "tkinter.Tk = lambda *a, **k: (_ for _ in ()).throw(AssertionError('window')); "
            "import assignment2.ui; "
            "assert callable(assignment2.ui.main)"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=temp_dir,
                env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_direct_script_import_binds_v2_and_legacy_modules_without_window(self):
        script = (
            "import tkinter,runpy,sys,pathlib; sys.path.insert(0,str(pathlib.Path(sys.argv[1]).parent)); "
            "tkinter.Tk=lambda *a,**k: (_ for _ in ()).throw(AssertionError('window')); "
            "ns=runpy.run_path(sys.argv[1],run_name='ui_direct'); "
            "assert ns['legacy_experiments'].__name__=='experiments'; "
            "assert ns['v2_experiments'].__name__=='research_v2.experiments'; "
            "assert callable(ns['v2_experiments'].fit_with_role_filter)"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(Path(ui.__file__).resolve())],
                cwd=temp_dir,
                env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_help_loads_from_an_unrelated_working_directory(self):
        script = Path(ui.__file__).resolve()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [sys.executable, "-B", str(script), "--help"],
                cwd=temp_dir,
                check=False,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--data-dir", result.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows command launcher")
    def test_windows_launcher_selects_the_verified_interpreter_from_any_cwd(self):
        launcher = Path(ui.__file__).resolve().with_name("launch_ui.cmd")
        self.assertTrue(launcher.is_file())
        command_shell = os.environ.get("COMSPEC", "cmd.exe")
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [command_shell, "/d", "/c", str(launcher), "--help"],
                cwd=temp_dir,
                check=False,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--data-dir", result.stdout)


class TkSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            root = tk.Tk()
            root.withdraw()
            root.update_idletasks()
            root.destroy()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk display is unavailable: {exc}") from exc

    @staticmethod
    def _models():
        class ToyModel:
            def __init__(self, label):
                self.label = label
                self.last_input = None
                self.predict_calls = 0

            def predict(self, X):
                self.last_input = np.asarray(X).copy()
                self.predict_calls += 1
                return np.asarray([self.label], dtype=np.int64)

            def predict_proba(self, X):
                row = np.zeros((1, 10), dtype=np.float64)
                row[0, self.label] = 1.0
                return row

        images = np.zeros((20, 784), dtype=np.uint8)
        for index in range(20):
            image = images[index].reshape(28, 28)
            image[3:24, 5 + index % 7 : 8 + index % 7] = 255
            image[3 + index % 5 : 6 + index % 5, 5:20] = 180
        labels = np.arange(20, dtype=np.int64) % 10
        bn = bayes_net.LegacyBayesNetClassifier(alpha=1.0).fit(images, labels)
        return {"P-B": ToyModel(3), "P-C": ToyModel(8), "BN": bn}

    def _wait_for_training(self, root, app):
        deadline = time.monotonic() + 10.0
        while app._busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        self.assertFalse(app._busy, "training worker did not return before timeout")

    def test_fixed_layout_shows_all_probability_and_feature_rows(self):
        root = tk.Tk()
        root.withdraw()
        app = ui.DigitDrawingApp(root, models=self._models())
        try:
            root.deiconify()
            root.attributes("-alpha", 0.0)
            root.update()
            root.update_idletasks()
            self.assertEqual(tuple(int(value) for value in root.resizable()), (0, 0))
            self.assertLessEqual(root.winfo_width(), root.winfo_screenwidth())
            self.assertLessEqual(root.winfo_height(), root.winfo_screenheight())
            self.assertEqual(len(app.model_prediction_vars), 3)
            self.assertEqual(
                tuple(app.v2_table.get_children()),
                tuple(f"v2-{row}" for row in ui.V2_ROW_NAMES),
            )
            for row_id in app.v2_table.get_children():
                bounds = app.v2_table.bbox(row_id)
                self.assertTrue(bounds, f"summary row {row_id} is not visible")
                self.assertLessEqual(bounds[1] + bounds[3], app.v2_table.winfo_height())
            self.assertEqual(
                tuple(app.notebook.tab(tab, "text") for tab in app.notebook.tabs()),
                ("V2 five-row summary", "Posteriors and BN detail", "Data and protocol state"),
            )
            self.assertEqual(app.notebook.select(), str(app.summary_tab))
            self.assertEqual(app.manual_label_var.get(), "")
            self.assertEqual(app.protocol_var.get(), "teacher-only")
            self.assertEqual(str(app.protocol_menu.cget("state")), "readonly")
            self.assertEqual(str(app.batch_menu.cget("state")), "readonly")
            self.assertEqual(str(app.promote_button.cget("state")), "disabled")
            self.assertEqual(
                (root.winfo_width(), root.winfo_height()),
                (ui.WINDOW_WIDTH, ui.WINDOW_HEIGHT),
            )
            for index, row_id in enumerate(app.v2_table.get_children()):
                row = app.v2_table.bbox(row_id)
                self.assertTrue(row, f"V2 summary row {index} is clipped")
                self.assertLessEqual(row[1] + row[3], app.v2_table.winfo_height())
            outer = root.winfo_children()[0]
            right = outer.winfo_children()[1]
            prediction_cards = right.winfo_children()[0].winfo_children()
            self.assertEqual(len(prediction_cards), 3)
            self.assertTrue(all(card.winfo_ismapped() for card in prediction_cards))
        finally:
            app.close()

    def test_direct_main_shows_loading_before_background_fit(self):
        root = tk.Tk()
        root.withdraw()
        app_holder = {}
        observed = []

        class RowModel:
            def predict(self, X):
                return np.asarray([1], dtype=np.int64)

        legacy = self._models()
        v2_models = {key: RowModel() for key in ui.v2_experiments.MODEL_KEYS}
        bundle = ui.UiModelBundle(
            legacy=legacy,
            v2=v2_models,
            protocol="teacher-only",
            current_batch="B1",
            metadata={
                "model_version": "locked-fixture",
                "train_cutoff": "2026-10-12T00:00:00Z",
                "cut": 0.20,
            },
            official_samples=60_000,
            manual_samples=0,
        )

        original_init = ui.DigitDrawingApp.__init__
        original_start = ui.DigitDrawingApp._start_training

        def checked_start(app, *, initial=False):
            root.update_idletasks()
            self.assertTrue(root.winfo_exists())
            self.assertTrue(hasattr(app, "v2_table"))
            self.assertIn("Loading", app.status_var.get())
            observed.append((initial, app.root.winfo_exists(), app.v2_table.winfo_exists()))
            return original_start(app, initial=initial)

        def capture_init(app, *args, **kwargs):
            original_init(app, *args, **kwargs)
            app_holder["app"] = app

        def short_mainloop():
            app = app_holder["app"]
            deadline = time.monotonic() + 3.0
            while app._busy and time.monotonic() < deadline:
                root.update()
                time.sleep(0.01)
            root.update()
            self.assertFalse(app._busy)
            self.assertTrue(app._ready)
            app.close()

        with (
            mock.patch.object(ui.tk, "Tk", return_value=root),
            mock.patch.object(ui, "load_ui_models", return_value=bundle),
            mock.patch.object(ui.DigitDrawingApp, "__init__", capture_init),
            mock.patch.object(ui.DigitDrawingApp, "_start_training", checked_start),
            mock.patch.object(root, "mainloop", short_mainloop),
        ):
            self.assertEqual(ui.main([]), 0)
        self.assertEqual(observed, [(True, True, True)])

    def test_draw_recognizes_all_three_models_and_clear_resets_views(self):
        root = tk.Tk()
        root.withdraw()
        app = ui.DigitDrawingApp(root, models=self._models())
        try:
            root.update()
            self.assertEqual(str(app.recognize_button["state"]), "normal")
            app.recognize()
            self.assertIn("Blank drawing", app.status_var.get())

            app._on_press(SimpleNamespace(x=90, y=80))
            app._on_drag(SimpleNamespace(x=110, y=100))
            app._on_release(SimpleNamespace(x=110, y=100))
            root.update()
            self.assertIsNotNone(app._drawing.getbbox())

            app.recognize()
            root.update()
            self.assertEqual(app.model_prediction_vars["P-B"].get(), "3")
            self.assertEqual(app.model_prediction_vars["P-C"].get(), "8")
            self.assertIn(app.model_prediction_vars["BN"].get(), [str(i) for i in range(10)])
            self.assertEqual(app.models["P-B"].last_input.shape, (1, 784))
            self.assertEqual(app.models["P-C"].last_input.shape, (1, 784))
            self.assertEqual(app.models["P-B"].predict_calls, 1)
            self.assertEqual(app.models["P-C"].predict_calls, 1)
            self.assertEqual(app.preview_label.cget("image") != "", True)
            for class_id in range(10):
                values = app.posterior_table.item(f"class-{class_id}", "values")
                self.assertEqual(values[0], str(class_id))
                for value in values[1:]:
                    self.assertTrue(np.isfinite(float(value)))
            feature_rows = [
                app.feature_table.item(f"feature-{index}", "values")
                for index in range(10)
            ]
            self.assertEqual(tuple(row[0] for row in feature_rows), bayes_net.FEATURE_NAMES)
            self.assertTrue(all(row[2] for row in feature_rows))
            self.assertTrue(feature_rows[8][3].startswith("C="))
            self.assertTrue(feature_rows[9][3].startswith("H="))
            self.assertIn("log-joint margin", app.margin_var.get())

            app.manual_label_var.set("5")
            app.clear_button.invoke()
            root.update()
            self.assertIsNone(app._drawing.getbbox())
            self.assertEqual(app.model_prediction_vars["P-B"].get(), "—")
            self.assertEqual(app.posterior_table.item("class-0", "values")[1], "—")
            self.assertEqual(app.feature_table.item("feature-0", "values")[1], "—")
            self.assertIn("Ready", app.status_var.get())
            self.assertEqual(app.manual_label_var.get(), "")
        finally:
            app.close()
        self.assertTrue(app._closing)
        self.assertIsNone(app._after_id)

    def test_recognition_updates_all_five_v2_rows_without_filling_true_label(self):
        root = tk.Tk()
        root.withdraw()

        class RowModel:
            def __init__(self, label):
                self.label = label
                self.calls = 0

            def predict(self, X):
                self.calls += 1
                self.asserted_shape = np.asarray(X).shape
                return np.asarray([self.label], dtype=np.int64)

        v2_models = {
            f"{row}__{architecture}": RowModel(index + 1)
            for index, row in enumerate(ui.V2_ROW_NAMES)
            for architecture in ("NB", "BN")
        }
        app = ui.DigitDrawingApp(root, models=self._models(), v2_models=v2_models)
        try:
            app._on_press(SimpleNamespace(x=90, y=80))
            app._on_drag(SimpleNamespace(x=110, y=100))
            app.recognize()
            for index, row in enumerate(ui.V2_ROW_NAMES):
                self.assertEqual(
                    app.v2_table.item(f"v2-{row}", "values"),
                    (row, str(index + 1), str(index + 1)),
                )
                for architecture in ("NB", "BN"):
                    model = v2_models[f"{row}__{architecture}"]
                    self.assertEqual(model.calls, 1)
                    self.assertEqual(model.asserted_shape, (1, len(ui.v2_experiments.ROWS[row])))
            self.assertEqual(app.manual_label_var.get(), "")
        finally:
            app.close()

    def test_bn_explanation_failure_keeps_three_predictions(self):
        root = tk.Tk()
        root.withdraw()
        app = ui.DigitDrawingApp(root, models=self._models())
        try:
            app._on_press(SimpleNamespace(x=90, y=80))
            app._on_drag(SimpleNamespace(x=110, y=100))
            with mock.patch.object(
                app, "_render_bn_explanation", side_effect=ValueError("bad factor")
            ):
                app.recognize()
            self.assertEqual(app.model_prediction_vars["P-B"].get(), "3")
            self.assertEqual(app.model_prediction_vars["P-C"].get(), "8")
            self.assertTrue(app.model_prediction_vars["BN"].get().isdigit())
            self.assertIn("predictions are ready", app.status_var.get())
            self.assertIn("explanation unavailable", app.status_var.get())
        finally:
            app.close()

    def test_background_loading_error_disables_recognition(self):
        root = tk.Tk()
        root.withdraw()

        def fail_loader():
            raise FileNotFoundError("missing MNIST manifest")

        app = ui.DigitDrawingApp(
            root, model_loader=fail_loader, poll_interval_ms=10
        )
        try:
            deadline = time.monotonic() + 3.0
            while app._load_error is None and time.monotonic() < deadline:
                root.update()
                time.sleep(0.01)
            self.assertIn("missing MNIST manifest", app.status_var.get())
            self.assertEqual(str(app.recognize_button["state"]), "disabled")
            self.assertEqual(str(app.retrain_button["state"]), "normal")
        finally:
            app.close()

    def test_closing_cancels_pending_poll_without_waiting_for_loader(self):
        root = tk.Tk()
        root.withdraw()
        release_loader = threading.Event()
        app = ui.DigitDrawingApp(
            root,
            model_loader=lambda: (release_loader.wait(2.0), self._models())[1],
            poll_interval_ms=20,
        )
        pending = app._after_id
        self.assertIsNotNone(pending)
        app.close()
        release_loader.set()
        self.assertTrue(app._closing)
        self.assertIsNone(app._after_id)
        thread = app._training_thread
        if thread is not None:
            thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())

    def test_true_label_save_does_not_use_any_prediction_as_label(self):
        root = tk.Tk()
        root.withdraw()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = ui.DigitDrawingApp(root, models=self._models(), manual_dir=temp_dir)
            try:
                app._on_press(SimpleNamespace(x=90, y=80))
                app._on_drag(SimpleNamespace(x=110, y=100))
                app.manual_label_var.set("6")
                app.save_labeled_sample()
                X_saved, y_saved = manual_data.load_manual_data(temp_dir)
                self.assertEqual(X_saved.shape, (1, 784))
                self.assertEqual(X_saved.dtype, np.uint8)
                np.testing.assert_array_equal(X_saved[0], ui.prepare_model_input(app._drawing)[0])
                np.testing.assert_array_equal(y_saved, np.asarray([6], dtype=np.int64))
                self.assertIn("true label 6", app.status_var.get())
                self.assertIn("manual saved: 1", app.count_var.get())
                self.assertIn("trained manual: 0", app.count_var.get())
            finally:
                app.close()

    def test_batch_requires_queue_then_archive_then_user_score_and_locks_b4(self):
        root = tk.Tk()
        root.withdraw()

        class RollingRecorder:
            def __init__(self):
                self.prediction_call = None
                self.score_call = None
                self.promoted = []

            def predict_batch(self, *args, **kwargs):
                self.prediction_call = (args, kwargs)
                return {
                    "role": "validation",
                    "prediction_archive": "B1_predictions.npz",
                    "predicted_utc": "2026-10-13T00:01:00Z",
                }

            def score_batch(self, batch, labels, *, label_source):
                self.score_call = (batch, np.asarray(labels).copy(), label_source)
                return {"scored-model-count": 20}

            def promote_batch(self, batch):
                self.promoted.append(batch)
                return {
                    "promoted_utc": "2026-10-13T00:02:00Z",
                    "promoted_manifests": {
                        "teacher-only": "B1_teacher.json",
                        "teacher+history": "B1_history.json",
                    },
                }

        class RowModel:
            def predict(self, X):
                return np.asarray([1], dtype=np.int64)

        v2 = {key: RowModel() for key in ui.v2_experiments.MODEL_KEYS}
        rolling = RollingRecorder()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = ui.DigitDrawingApp(root, models=self._models(), v2_models=v2, manual_dir=temp_dir)
            try:
                for protocol in ui.PROTOCOLS:
                    app.protocol_models[protocol] = ui.UiModelBundle(
                        legacy=self._models(),
                        v2=v2,
                        protocol=protocol,
                        current_batch="B1",
                        metadata={
                            "model_version": f"{protocol}-B1-fixture",
                            "train_cutoff": "2026-10-12T00:00:00Z",
                        },
                        official_samples=60_000,
                        manual_samples=0,
                    )
                app._rolling = lambda: rolling
                app.batch_var.set("B1")
                app.session_var.set("session-B1-from-user")
                app._on_press(SimpleNamespace(x=92, y=82))
                app._on_drag(SimpleNamespace(x=113, y=103))
                app.manual_label_var.set("6")
                app.queue_current_for_batch()

                queued = json.loads(app._pending_batch_path("B1").read_text(encoding="utf-8"))
                self.assertEqual(queued["status"], "queued")
                self.assertEqual(queued["session_id"], "session-B1-from-user")
                self.assertEqual(queued["samples"][0]["role"], "queued-validation")
                self.assertEqual(queued["samples"][0]["true_label"], 6)
                self.assertFalse((Path(temp_dir) / "roles_v2.json").exists())
                self.assertEqual(str(app.archive_button.cget("state")), "normal")

                app.archive_queued_batch()
                archived = json.loads(app._pending_batch_path("B1").read_text(encoding="utf-8"))
                self.assertEqual(archived["status"], "predicted")
                args, kwargs = rolling.prediction_call
                self.assertEqual(len(args), 6)
                self.assertEqual(args[0], "B1")
                self.assertEqual(args[1].shape, (1, 784))
                self.assertEqual(set(args[3]), set(ui.PROTOCOLS))
                self.assertNotIn("labels", kwargs)
                self.assertNotIn("true_labels", kwargs)
                self.assertEqual(str(app.score_button.cget("state")), "normal")

                app.score_queued_batch()
                scored = json.loads(app._pending_batch_path("B1").read_text(encoding="utf-8"))
                self.assertEqual(scored["status"], "scored")
                self.assertEqual(rolling.score_call[0], "B1")
                np.testing.assert_array_equal(rolling.score_call[1], np.asarray([6]))
                self.assertEqual(rolling.score_call[2], "user")
                self.assertEqual(str(app.promote_button.cget("state")), "normal")

                app.promote_queued_batch()
                promoted = json.loads(app._pending_batch_path("B1").read_text(encoding="utf-8"))
                self.assertEqual(promoted["status"], "promoted")
                self.assertEqual(rolling.promoted, ["B1"])

                app.batch_var.set("B4")
                app.promote_queued_batch()
                self.assertIn("locked-final", app.status_var.get())
                self.assertEqual(rolling.promoted, ["B1"])
                self.assertEqual(str(app.promote_button.cget("state")), "disabled")
            finally:
                app.close()

    def test_invalid_label_and_blank_drawing_are_not_saved(self):
        root = tk.Tk()
        root.withdraw()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = ui.DigitDrawingApp(root, models=self._models(), manual_dir=temp_dir)
            try:
                app.manual_label_var.set("10")
                app.save_labeled_sample()
                self.assertIn("true digit label", app.status_var.get())
                app.manual_label_var.set("2")
                app.save_labeled_sample()
                self.assertIn("Blank drawing", app.status_var.get())
                self.assertEqual(manual_data.load_manual_data(temp_dir)[0].shape, (0, 784))
            finally:
                app.close()

    def test_retrain_uses_background_worker_and_updates_trained_count(self):
        root = tk.Tk()
        root.withdraw()
        calls = []
        fitted_models = self._models()

        def loader():
            calls.append(len(calls) + 1)
            return ui.FittedModelSet(
                fitted_models,
                official_samples=60000,
                manual_samples=0 if len(calls) == 1 else 1,
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            app = ui.DigitDrawingApp(
                root, model_loader=loader, manual_dir=temp_dir, poll_interval_ms=10
            )
            try:
                self._wait_for_training(root, app)
                self.assertEqual(app.official_sample_count, 60000)
                self.assertEqual(app.trained_manual_count, 0)
                app._on_press(SimpleNamespace(x=90, y=80))
                app.manual_label_var.set("4")
                app.save_labeled_sample()
                self.assertEqual(app.saved_manual_count, 1)
                previous_models = app.models
                app.retrain_button.invoke()
                self.assertTrue(app._busy)
                self.assertEqual(str(app.recognize_button["state"]), "disabled")
                self.assertEqual(str(app.save_button["state"]), "disabled")
                self._wait_for_training(root, app)
                self.assertEqual(len(calls), 2)
                self.assertIsNot(app.models, previous_models)
                self.assertEqual(app.trained_manual_count, 1)
                self.assertEqual(app.saved_manual_count, 1)
                self.assertIn("trained manual: 1", app.count_var.get())
            finally:
                app.close()

    def test_failed_retrain_keeps_the_previous_models_ready(self):
        root = tk.Tk()
        root.withdraw()
        calls = []

        def loader():
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                return ui.FittedModelSet(
                    self._models(), official_samples=60000, manual_samples=2
                )
            raise RuntimeError("manual retrain failed")

        app = ui.DigitDrawingApp(root, model_loader=loader, poll_interval_ms=10)
        try:
            self._wait_for_training(root, app)
            previous_models = app.models
            saved_count = app.saved_manual_count
            trained_count = app.trained_manual_count
            app.retrain_button.invoke()
            self._wait_for_training(root, app)
            self.assertIs(app.models, previous_models)
            self.assertTrue(app._ready)
            self.assertEqual(app.saved_manual_count, saved_count)
            self.assertEqual(app.trained_manual_count, trained_count)
            self.assertIn("no fallback prediction was substituted", app.status_var.get())
            self.assertEqual(str(app.recognize_button["state"]), "normal")
            app._on_press(SimpleNamespace(x=90, y=80))
            app._on_drag(SimpleNamespace(x=110, y=100))
            app.recognize()
            self.assertEqual(app.model_prediction_vars["P-B"].get(), "3")
            self.assertTrue(app.model_prediction_vars["BN"].get().isdigit())
        finally:
            app.close()


if __name__ == "__main__":
    unittest.main()
