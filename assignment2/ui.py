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
WINDOW_WIDTH = 1040
WINDOW_HEIGHT = 700
MODEL_NAMES = ("P-B", "P-C", "BN")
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


def load_and_fit_models(
    data_dir: str | Path | None = None,
    *,
    manual_dir: str | Path | None = None,
    model_factories: Mapping[str, Callable[[], Any]] | None = None,
) -> FittedModelSet:
    """Fit the frozen public models on official train plus saved manual samples.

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
    official_sample_count = int(X_train.shape[0])

    X_manual, y_manual = _manual_module().load_manual_data(manual_dir)
    X_manual = np.asarray(X_manual)
    y_manual = np.asarray(y_manual)
    if X_manual.ndim != 2 or X_manual.shape[1] != 784 or X_manual.dtype != np.uint8:
        raise ValueError("manual images must be uint8 with shape (n, 784)")
    if y_manual.shape != (X_manual.shape[0],) or y_manual.dtype != np.int64:
        raise ValueError("manual labels must be int64 with shape (n,)")
    if np.any(y_manual < 0) or np.any(y_manual > 9):
        raise ValueError("manual labels must be in the range 0..9")
    if X_manual.shape[0]:
        X_train = np.concatenate((X_train, X_manual), axis=0)
        y_train = np.concatenate((y_train, y_manual), axis=0)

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
    return FittedModelSet(
        fitted,
        official_samples=official_sample_count,
        manual_samples=X_manual.shape[0],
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
        model_loader: Callable[[], Mapping[str, Any]] | None = None,
        poll_interval_ms: int = 60,
    ) -> None:
        if models is not None and set(models) != set(MODEL_NAMES):
            raise ValueError(f"models must define exactly {MODEL_NAMES}")
        if models is not None and model_loader is not None:
            raise ValueError("provide ready models or model_loader, not both")
        self.root = root
        self.data_dir = data_dir
        self.manual_dir = manual_dir
        self.poll_interval_ms = max(10, int(poll_interval_ms))
        self.models: dict[str, Any] = dict(models or {})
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

        root.title("MNIST Digit Classifier")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.resizable(False, False)
        self._build_widgets()
        self._set_window_geometry()
        if self._ready:
            self.status_var.set("Ready. Draw a digit, then recognize or save its true label.")
            self.recognize_button.configure(state=tk.NORMAL)
            self.retrain_button.configure(state=tk.NORMAL)
        else:
            self.status_var.set("Loading MNIST train data and fitting three models…")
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
            buttons, text="Retrain with manual", command=self.retrain_with_manual,
            state=tk.DISABLED,
        )
        self.retrain_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        label_frame = ttk.LabelFrame(left, text="Save with the true label")
        label_frame.grid(row=2, column=0, sticky="ew", pady=(2, 5))
        ttk.Label(label_frame, text="Digit 0–9:").grid(
            row=0, column=0, padx=(5, 3), pady=4
        )
        self.manual_label_entry = ttk.Entry(
            label_frame, width=5, textvariable=self.manual_label_var, justify="center"
        )
        self.manual_label_entry.grid(row=0, column=1, padx=(0, 5), pady=4)
        self.save_button = ttk.Button(
            label_frame, text="Save labeled sample", command=self.save_labeled_sample
        )
        self.save_button.grid(row=0, column=2, padx=(0, 5), pady=4)

        preview = ttk.Frame(left)
        preview.grid(row=3, column=0, sticky="w", pady=(2, 4))
        ttk.Label(preview, text="28×28 model input").grid(
            row=0, column=0, sticky="nw", padx=(0, 8)
        )
        self.preview_label = ttk.Label(preview, text="(after recognition)")
        self.preview_label.grid(row=0, column=1, sticky="nw")
        ttk.Label(left, textvariable=self.count_var, wraplength=300, justify="left").grid(
            row=4, column=0, sticky="ew", pady=(4, 3)
        )
        ttk.Label(left, textvariable=self.status_var, wraplength=300, justify="left").grid(
            row=5, column=0, sticky="ew", pady=(2, 0)
        )

        right = ttk.Frame(outer)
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

    @staticmethod
    def _load_worker(loader: Callable[[], Mapping[str, Any]], result_queue: queue.Queue) -> None:
        try:
            result_queue.put(("ready", loader()))
        except Exception as exc:  # Surface background errors on the Tk thread.
            result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _start_training(self, *, initial: bool = False) -> None:
        if self._closing or self._busy:
            return
        self._busy = True
        self._load_error = None
        self.recognize_button.configure(state=tk.DISABLED)
        self.retrain_button.configure(state=tk.DISABLED)
        self.save_button.configure(state=tk.DISABLED)
        self.status_var.set(
            "Loading official train + saved manual samples; fitting three models…"
            if initial else
            "Retraining all three models with official train + saved manual samples…"
        )
        loader = self._model_loader or (
            lambda: load_and_fit_models(self.data_dir, manual_dir=self.manual_dir)
        )
        self._training_thread = threading.Thread(
            target=self._load_worker,
            args=(loader, self._results),
            name="assignment2-ui-model-loader",
            daemon=True,
        )
        self._training_thread.start()
        self._schedule_poll()

    def retrain_with_manual(self) -> None:
        self._start_training(initial=False)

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
            if not isinstance(payload, Mapping) or set(payload) != set(MODEL_NAMES):
                self._finish_training_error("model loader returned an incomplete model set")
                return
            self.models = dict(payload)
            if hasattr(payload, "official_samples"):
                self.official_sample_count = int(payload.official_samples)
            if hasattr(payload, "manual_samples"):
                self.trained_manual_count = int(payload.manual_samples)
                self.saved_manual_count = max(
                    self.saved_manual_count, self.trained_manual_count
                )
            self._ready = True
            self._busy = False
            self._load_error = None
            self.recognize_button.configure(state=tk.NORMAL)
            self.retrain_button.configure(state=tk.NORMAL)
            self.save_button.configure(state=tk.NORMAL)
            self._clear_result_views()
            self._update_count_text()
            self.status_var.set(
                "Models ready. Saved labels are included; new labels need retraining."
            )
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
        if self._ready:
            self.status_var.set(
                f"Retraining failed; previous models remain active: {message}"
            )
        else:
            self.status_var.set(
                f"Could not load or fit MNIST training data: {message}"
            )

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
                "Drawing changed. Recognize all models or save its true label."
            )

    def _clear_result_views(self) -> None:
        for variable in self.model_prediction_vars.values():
            variable.set("—")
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
        if X is None:
            self.status_var.set("Blank drawing. Draw a digit before recognizing.")
            return
        self._predicting = True
        self.recognize_button.configure(state=tk.DISABLED)
        self.save_button.configure(state=tk.DISABLED)
        self.status_var.set("Predicting with P-B, P-C, and BN…")
        self.root.update_idletasks()
        try:
            results = {
                name: predict_one(self.models[name], X) for name in MODEL_NAMES
            }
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
        except Exception as exc:
            self.status_var.set(f"Prediction failed: {type(exc).__name__}: {exc}")
        else:
            self._show_preview(X)
            try:
                self._render_bn_explanation(
                    self.models["BN"], extract_features(X)[0]
                )
            except Exception as exc:
                self.margin_var.set("BN factor explanation is unavailable.")
                self.status_var.set(
                    "All three predictions are ready; BN factor explanation "
                    f"unavailable: {type(exc).__name__}: {exc}"
                )
            else:
                self.status_var.set(
                    "All three predictions are ready. Probabilities are not calibrated confidence."
                )
        finally:
            self._predicting = False
            self.recognize_button.configure(
                state=tk.NORMAL if self._ready and not self._busy else tk.DISABLED
            )
            self.save_button.configure(state=tk.NORMAL if not self._busy else tk.DISABLED)

    def save_labeled_sample(self) -> None:
        if self._busy or self._closing:
            return
        raw_label = self.manual_label_var.get().strip()
        if len(raw_label) != 1 or raw_label not in "0123456789":
            self.status_var.set("Enter a true digit label from 0 to 9 before saving.")
            return
        X = prepare_model_input(self._drawing)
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
            if result.get("saved", True):
                self.status_var.set(
                    f"Saved true label {label}. Manual data waits for retraining and is included next start."
                )
            else:
                self.status_var.set(
                    f"This image with label {label} was already saved. Manual data still needs retraining."
                )
        except Exception as exc:
            self.status_var.set(
                f"Could not save manual sample: {type(exc).__name__}: {exc}"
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
