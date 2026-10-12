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

from assignment2 import bayes_net, ui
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
        ):
            loaded = ui.load_and_fit_models(
                Path("custom-data"), model_factories=factories
            )

        load_validation.assert_called_once_with(Path("custom-data"), seed=2026)
        reconstruct.assert_called_once_with(validation_data)
        load_test.assert_not_called()
        self.assertEqual(set(loaded), set(ui.MODEL_NAMES))
        for model in models.values():
            np.testing.assert_array_equal(model.fit_args[0], X)
            np.testing.assert_array_equal(model.fit_args[1], y)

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

            def predict(self, X):
                self.last_input = np.asarray(X).copy()
                return np.asarray([self.label], dtype=np.int64)

            def predict_proba(self, X):
                row = np.zeros((1, 10), dtype=np.float64)
                row[0, self.label] = 1.0
                return row

        return {name: ToyModel(label) for label, name in enumerate(ui.MODEL_NAMES)}

    def test_hidden_window_draw_recognize_clear_and_destroy(self):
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
            self.assertIn("Prediction: 2", app.prediction_var.get())
            self.assertEqual(app.models["BN"].last_input.shape, (1, 784))
            self.assertEqual(app.preview_label.cget("image") != "", True)
            probability_text = app.probability_text.get("1.0", tk.END)
            for class_id in range(10):
                self.assertIn(f"{class_id:>5}  ", probability_text)
            self.assertGreater(app.probability_text.yview()[1], 0.0)
            feature_text = app.feature_text.get("1.0", tk.END)
            for feature in bayes_net.FEATURE_NAMES:
                self.assertIn(f"{feature}: state", feature_text)
            self.assertIn("H: state", feature_text)
            self.assertIn("hole count and", feature_text)
            app.feature_text.yview_moveto(1.0)
            root.update()
            self.assertGreaterEqual(app.feature_text.yview()[1], 0.99)
            self.assertEqual(app.feature_text.cget("yscrollcommand") != "", True)

            app.clear_button.invoke()
            root.update()
            self.assertIsNone(app._drawing.getbbox())
            self.assertEqual(app.prediction_var.get(), "Prediction: —")
            self.assertIn("Ready", app.status_var.get())
        finally:
            app.close()
        self.assertTrue(app._closing)
        self.assertIsNone(app._after_id)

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
            self.assertEqual(str(app.model_selector["state"]), "disabled")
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


if __name__ == "__main__":
    unittest.main()
