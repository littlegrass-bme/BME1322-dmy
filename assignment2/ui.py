"""Optional Tkinter drawing UI for the frozen Assignment 2 classifiers.

Importing this module does not create a window, load data, train models, or
write files. Launch it explicitly with ``python ui.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

if __package__:
    from . import bayes_net, data_pipeline, experiments
    from .bayes_net import BayesNetClassifier, FEATURE_NAMES, extract_features
    from .naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier
else:
    import bayes_net
    import data_pipeline
    import experiments
    from bayes_net import BayesNetClassifier, FEATURE_NAMES, extract_features
    from naive_bayes import CategoricalNaiveBayesClassifier, NaiveBayesClassifier


CANVAS_SIZE = 280
MODEL_SIZE = 28
MODEL_MAX_STROKE = 20
MODEL_NAMES = ("P-B", "P-C", "BN")
_MODEL_LABELS = {
    "P-B": "P-B — Bernoulli pixel NB",
    "P-C": "P-C — Categorical pixel NB",
    "BN": "BN — fixed-feature Bayesian network",
}
_POSTERIOR_WARNING = "Posterior probabilities are model outputs, not calibrated confidence."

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
    "bounding-box width / height",
    "upper-minus-lower ink-mass difference",
    "left-minus-right ink-mass difference",
    "middle-band ink-mass ratio",
    "upper scan-line crossings",
    "lower scan-line crossings",
    "hole count and, for one hole, vertical position",
    "8-connected component count",
    "skeleton endpoint count",
    "merged skeleton branch count",
)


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


def load_and_fit_models(
    data_dir: str | Path | None = None,
    *,
    model_factories: Mapping[str, Callable[[], Any]] | None = None,
) -> dict[str, Any]:
    """Load official training data only and fit the three frozen classifiers.

    ``model_factories`` is an injection point for small tests. The default
    factories always use the public course models with alpha=1.0.
    """

    validation_data = data_pipeline.load_validation_data(data_dir, seed=2026)
    X_train, y_train = experiments.reconstruct_full_training_arrays(validation_data)
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or X_train.shape[1] != 784 or X_train.dtype != np.uint8:
        raise ValueError("reconstructed training images must be raw uint8 (n, 784)")
    if y_train.shape != (X_train.shape[0],) or y_train.dtype.kind not in "iu":
        raise ValueError("reconstructed training labels must be an integer (n,) array")
    if X_train.shape[0] == 0 or np.any(y_train < 0) or np.any(y_train > 9):
        raise ValueError("reconstructed training data must contain labels 0..9")

    factories = model_factories or {
        "P-B": lambda: NaiveBayesClassifier(alpha=1.0),
        "P-C": lambda: CategoricalNaiveBayesClassifier(alpha=1.0),
        "BN": lambda: BayesNetClassifier(alpha=1.0),
    }
    if set(factories) != set(MODEL_NAMES):
        raise ValueError(f"model_factories must define exactly {MODEL_NAMES}")
    fitted: dict[str, Any] = {}
    for name in MODEL_NAMES:
        model = factories[name]()
        returned = model.fit(X_train, y_train)
        fitted[name] = model if returned is None else returned
    return fitted


class DigitDrawingApp:
    """Small drawing window that fits models off the Tk main thread."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        data_dir: str | Path | None = None,
        models: Mapping[str, Any] | None = None,
        model_loader: Callable[[], Mapping[str, Any]] | None = None,
        poll_interval_ms: int = 60,
    ) -> None:
        if models is not None and set(models) != set(MODEL_NAMES):
            raise ValueError(f"models must define exactly {MODEL_NAMES}")
        if models is not None and model_loader is not None:
            raise ValueError("provide ready models or model_loader, not both")
        self.root = root
        self.data_dir = data_dir
        self.poll_interval_ms = max(10, int(poll_interval_ms))
        self.models: dict[str, Any] = dict(models or {})
        self._ready = models is not None
        self._closing = False
        self._after_id: str | None = None
        self._results: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._last_point: tuple[int, int] | None = None
        self._load_error: str | None = None
        self._training_thread: threading.Thread | None = None
        self._drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self._drawing)

        root.title("MNIST Digit Classifier")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_widgets()
        if self._ready:
            self.status_var.set("Ready. Draw a digit and choose a model.")
            self.recognize_button.configure(state=tk.NORMAL)
        else:
            self.status_var.set("Loading MNIST training data and fitting three models…")
            self.recognize_button.configure(state=tk.DISABLED)
            loader = model_loader or (lambda: load_and_fit_models(data_dir))
            self._training_thread = threading.Thread(
                target=self._load_worker,
                args=(loader, self._results),
                name="assignment2-ui-model-loader",
                daemon=True,
            )
            self._training_thread.start()
            self._schedule_poll()

    def _build_widgets(self) -> None:
        self.status_var = tk.StringVar(value="")
        self.prediction_var = tk.StringVar(value="Prediction: —")
        self.probability_var = tk.StringVar(value=_POSTERIOR_WARNING)
        self.model_var = tk.StringVar(value="BN")

        outer = ttk.Frame(self.root, padding=10)
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            outer,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            background="black",
            highlightthickness=0,
            borderwidth=0,
            takefocus=True,
        )
        self.canvas.grid(row=0, column=0, rowspan=5, padx=(0, 12), sticky="n")
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        ttk.Label(outer, text="Model").grid(row=0, column=1, sticky="w")
        self.model_selector = ttk.Combobox(
            outer,
            textvariable=self.model_var,
            values=MODEL_NAMES,
            state="readonly",
            width=8,
        )
        self.model_selector.grid(row=1, column=1, sticky="ew", pady=(2, 8))
        self.model_selector.current(2)

        buttons = ttk.Frame(outer)
        buttons.grid(row=2, column=1, sticky="ew")
        self.recognize_button = ttk.Button(
            buttons, text="Recognize", command=self.recognize, state=tk.DISABLED
        )
        self.recognize_button.grid(row=0, column=0, padx=(0, 5))
        self.clear_button = ttk.Button(buttons, text="Clear", command=self.clear_drawing)
        self.clear_button.grid(row=0, column=1)

        self.prediction_label = ttk.Label(
            outer, textvariable=self.prediction_var, font=("Segoe UI", 16, "bold")
        )
        self.prediction_label.grid(row=3, column=1, sticky="w", pady=(9, 4))
        self.preview_label = ttk.Label(outer, text="28×28 input preview")
        self.preview_label.grid(row=4, column=1, sticky="w")

        probability_frame = ttk.Frame(outer)
        probability_frame.grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(10, 4)
        )
        self.probability_text = tk.Text(
            probability_frame, width=46, height=13, wrap="word", state=tk.DISABLED
        )
        self.probability_text.grid(row=0, column=0, sticky="ew")
        self.probability_scrollbar = ttk.Scrollbar(
            probability_frame, orient="vertical", command=self.probability_text.yview
        )
        self.probability_scrollbar.grid(row=0, column=1, sticky="ns")
        self.probability_text.configure(yscrollcommand=self.probability_scrollbar.set)
        probability_frame.columnconfigure(0, weight=1)

        feature_frame = ttk.Frame(outer)
        feature_frame.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(4, 6))
        self.feature_text = tk.Text(
            feature_frame, width=72, height=12, wrap="word", state=tk.DISABLED
        )
        self.feature_text.grid(row=0, column=0, sticky="ew")
        self.feature_scrollbar = ttk.Scrollbar(
            feature_frame, orient="vertical", command=self.feature_text.yview
        )
        self.feature_scrollbar.grid(row=0, column=1, sticky="ns")
        self.feature_text.configure(yscrollcommand=self.feature_scrollbar.set)
        feature_frame.columnconfigure(0, weight=1)
        ttk.Label(
            outer,
            textvariable=self.status_var,
            wraplength=590,
            justify="left",
        ).grid(row=7, column=0, columnspan=2, sticky="ew", pady=(3, 0))

    @staticmethod
    def _load_worker(loader: Callable[[], Mapping[str, Any]], result_queue: queue.Queue) -> None:
        try:
            result_queue.put(("ready", dict(loader())))
        except Exception as exc:  # Surface background errors on the Tk thread.
            result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _schedule_poll(self) -> None:
        if self._closing or self._ready:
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
            if set(payload) != set(MODEL_NAMES):
                self._set_load_error("model loader returned an incomplete model set")
                return
            self.models = payload
            self._ready = True
            self.model_selector.configure(state="readonly")
            self.recognize_button.configure(state=tk.NORMAL)
            self.status_var.set("Models ready. Draw a digit and choose a model.")
        else:
            self._set_load_error(str(payload))

    def _set_load_error(self, message: str) -> None:
        self._load_error = message
        self._ready = False
        self.model_selector.configure(state=tk.DISABLED)
        self.recognize_button.configure(state=tk.DISABLED)
        self.status_var.set(f"Could not load or fit MNIST training data: {message}")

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
        self.prediction_var.set("Prediction: —")
        self._set_text(self.probability_text, _POSTERIOR_WARNING)
        self._set_text(self.feature_text, "BN feature states are shown after a BN prediction.")
        self.preview_label.configure(image="", text="28×28 input preview")
        self._preview_photo = None
        if self._ready:
            self.status_var.set("Drawing changed. Press Recognize to classify it.")

    @staticmethod
    def _set_text(widget: tk.Text, value: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", value)
        widget.configure(state=tk.DISABLED)

    def _show_preview(self, X: np.ndarray) -> None:
        image = Image.fromarray(X.reshape(MODEL_SIZE, MODEL_SIZE))
        enlarged = image.resize((MODEL_SIZE * 6, MODEL_SIZE * 6), Image.Resampling.NEAREST)
        self._preview_photo = ImageTk.PhotoImage(enlarged, master=self.root)
        self.preview_label.configure(image=self._preview_photo, text="")

    def recognize(self) -> None:
        if not self._ready:
            return
        X = prepare_model_input(self._drawing)
        if X is None:
            self.status_var.set("Blank drawing. Draw a digit before recognizing.")
            return
        name = self.model_var.get()
        try:
            model = self.models[name]
            label, probabilities = predict_one(model, X)
            self._show_preview(X)
            self.prediction_var.set(f"Prediction: {label}  ({_MODEL_LABELS[name]})")
            probability_lines = [_POSTERIOR_WARNING, "", "Class  Posterior"]
            probability_lines.extend(
                f"{class_id:>5}  {probability:.6f}"
                for class_id, probability in enumerate(probabilities)
            )
            self._set_text(self.probability_text, "\n".join(probability_lines))
            if name == "BN":
                features = extract_features(X)[0]
                decoded = decode_feature_states(features)
                lines = ["BN fixed features (state codes and meanings):"]
                lines.extend(
                    f"{feature}: state {state} — {meaning}; {_FEATURE_MEANINGS[index]}"
                    for index, (feature, state, meaning) in enumerate(decoded)
                )
                self._set_text(self.feature_text, "\n".join(lines))
            else:
                self._set_text(
                    self.feature_text,
                    "BN feature states are displayed when the BN model is selected.",
                )
            self.status_var.set("Prediction complete.")
        except Exception as exc:
            self.status_var.set(f"Prediction failed: {type(exc).__name__}: {exc}")

    def clear_drawing(self) -> None:
        self.canvas.delete("all")
        self._drawing = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self._drawing)
        self._last_point = None
        self.prediction_var.set("Prediction: —")
        self._set_text(self.probability_text, _POSTERIOR_WARNING)
        self._set_text(self.feature_text, "BN feature states are shown after a BN prediction.")
        self.preview_label.configure(image="", text="28×28 input preview")
        self._preview_photo = None
        if self._load_error:
            self.status_var.set(
                f"Could not load or fit MNIST training data: {self._load_error}"
            )
        elif self._ready:
            self.status_var.set("Ready. Draw a digit and choose a model.")
        else:
            self.status_var.set("Loading MNIST training data and fitting three models…")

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
    args = parser.parse_args(argv)
    root = tk.Tk()
    DigitDrawingApp(root, data_dir=args.data_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
