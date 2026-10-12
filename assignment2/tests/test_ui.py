"""Tests for the optional Tkinter drawing UI and its image adapter."""

from __future__ import annotations

import os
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

    def test_training_helper_uses_only_reconstructed_train_and_alpha_one(self):
        X = np.arange(30 * 784, dtype=np.uint32).reshape(30, 784).astype(np.uint8)
        y = np.arange(30, dtype=np.int64) % 10
        validation_data = object()
        X_manual = np.full((1, 784), 19, dtype=np.uint8)
        y_manual = np.asarray([7], dtype=np.int64)

        class FitRecorder:
            def __init__(self):
                self.fit_args = None

            def fit(self, images, labels):
                self.fit_args = (images.copy(), labels.copy())
                return self

        models = {name: FitRecorder() for name in ui.MODEL_NAMES}
        factories = {name: (lambda model=models[name]: model) for name in ui.MODEL_NAMES}
        with (
            mock.patch.object(
                ui.data_pipeline, "load_validation_data", return_value=validation_data
            ) as load_validation,
            mock.patch.object(
                ui.experiments,
                "reconstruct_full_training_arrays",
                return_value=(X, y),
            ) as reconstruct,
            mock.patch.object(
                ui.data_pipeline,
                "load_official_test",
                side_effect=AssertionError("UI training must not open official test"),
            ) as load_test,
            mock.patch.object(
                manual_data,
                "load_manual_data",
                return_value=(X_manual, y_manual),
            ) as load_manual,
        ):
            loaded = ui.load_and_fit_models(
                Path("custom-data"),
                manual_dir=Path("manual-data"),
                model_factories=factories,
            )

        load_validation.assert_called_once_with(Path("custom-data"), seed=2026)
        reconstruct.assert_called_once_with(validation_data)
        load_test.assert_not_called()
        load_manual.assert_called_once_with(Path("manual-data"))
        self.assertEqual(set(loaded), set(ui.MODEL_NAMES))
        self.assertEqual(loaded.official_samples, X.shape[0])
        self.assertEqual(loaded.manual_samples, 1)
        for model in models.values():
            np.testing.assert_array_equal(model.fit_args[0], np.concatenate((X, X_manual)))
            np.testing.assert_array_equal(model.fit_args[1], np.concatenate((y, y_manual)))

    def test_default_training_factories_use_existing_public_models_at_alpha_one(self):
        X = np.zeros((10, 784), dtype=np.uint8)
        y = np.arange(10, dtype=np.int64)
        recorder = mock.Mock()
        recorder.fit.return_value = recorder
        with (
            mock.patch.object(ui.data_pipeline, "load_validation_data", return_value=object()),
            mock.patch.object(
                ui.experiments,
                "reconstruct_full_training_arrays",
                return_value=(X, y),
            ),
            mock.patch.object(
                manual_data,
                "load_manual_data",
                return_value=(
                    np.empty((0, 784), dtype=np.uint8),
                    np.empty((0,), dtype=np.int64),
                ),
            ),
            mock.patch.object(ui, "NaiveBayesClassifier", return_value=recorder) as pb,
            mock.patch.object(
                ui, "CategoricalNaiveBayesClassifier", return_value=recorder
            ) as pc,
            mock.patch.object(ui, "BayesNetClassifier", return_value=recorder) as bn,
        ):
            ui.load_and_fit_models()
        pb.assert_called_once_with(alpha=1.0)
        pc.assert_called_once_with(alpha=1.0)
        bn.assert_called_once_with(alpha=1.0)
        self.assertEqual(recorder.fit.call_count, 3)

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
        bn = bayes_net.BayesNetClassifier(alpha=1.0).fit(images, labels)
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
            self.assertEqual(len(app.posterior_table.get_children()), 10)
            self.assertEqual(len(app.feature_table.get_children()), 10)
            for table, prefix in (
                (app.posterior_table, "class"),
                (app.feature_table, "feature"),
            ):
                for index in range(10):
                    row = table.bbox(f"{prefix}-{index}")
                    self.assertTrue(row, f"row {index} is not visible in {table}")
                    self.assertLessEqual(row[1] + row[3], table.winfo_height())
        finally:
            app.close()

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
            self.assertIn("previous models remain active", app.status_var.get())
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
