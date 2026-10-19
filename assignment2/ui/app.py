"""现代中文手写数字界面，调用最新十二特征联合门控模型。"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from tkinter import ttk
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image, ImageDraw

from assignment2.ui import sample_store as manual_data
from . import input as ui_backend
from . import model as ui_model
from . import samples as ui_samples
from .presentation import FEATURE_LABELS, explain_prediction


_LOGGER = logging.getLogger(__name__)
_BACKGROUND = "#07111f"
_PANEL = "#0c1a2a"
_PANEL_LIGHT = "#102238"
_EDGE = "#1c3449"
_TEXT = "#e5f2fb"
_MUTED = "#8da8bc"
_CYAN = "#3bd7cc"
_BLUE = "#66baff"
_NEGATIVE = "#ff9a7a"
_NEUTRAL = "#91a7b8"
_CANVAS_SIZE = 280
_POLL_INTERVAL_MS = 70


def _load_latest_model() -> Any:
    """Load the single current model exposed by the modern UI backend."""

    return ui_model.load_latest_model()


def _validate_model(model: Any) -> Any:
    names = tuple(getattr(model, "feature_names_", ()))
    cards = tuple(
        getattr(model, "feature_cardinalities_", getattr(model, "feature_cards_", ()))
    )
    if names != tuple(ui_model.FEATURE_NAMES) or cards != tuple(ui_model.FEATURE_CARDS):
        raise ValueError("固定模型结构不正确")
    # The explanation helper checks the exact reviewed feature order on every
    # prediction. Keep loading validation lightweight and data independent.
    parents = tuple(getattr(model, "feature_parent_map_", ()))
    priors = np.asarray(getattr(model, "class_log_prior_", ()), dtype=np.float64)
    cpts = tuple(getattr(model, "cpt_log_probabilities_", ()))
    cpt_arrays = tuple(np.asarray(value, dtype=np.float64) for value in cpts)
    if (
        len(parents) != 12
        or len(cpts) != 12
        or priors.shape != (10,)
        or not np.all(np.isfinite(priors))
        or any(not np.all(np.isfinite(value)) for value in cpt_arrays)
    ):
        raise ValueError("固定模型参数不完整")
    return model


def _format_probability(probability: float) -> str:
    value = float(probability)
    if 0.0 < value < 0.001:
        return "＜0.1%"
    return f"{value * 100:.1f}%"


class ModernDigitDrawingApp:
    """Dark Chinese drawing interface with retriable background model loading."""

    def __init__(
        self,
        root: tk.Misc,
        *,
        model: Any | None = None,
        model_loader: Callable[[], Any] | None = None,
        poll_interval_ms: int = _POLL_INTERVAL_MS,
        manual_dir: Any | None = None,
    ) -> None:
        self.root = root
        self.manual_dir = manual_dir
        self.root.title("手写数字识别")
        self.root.configure(background=_BACKGROUND)
        # Normalize point-based font sizing to 96 logical DPI. On high-DPI
        # Windows Tk may otherwise apply the display scale a second time.
        try:
            self.root.tk.call("tk", "scaling", 4.0 / 3.0)
        except tk.TclError:
            pass
        self.root.geometry("1200x790")
        self.root.minsize(1120, 740)
        self._model_loader = model_loader or _load_latest_model
        self._poll_interval_ms = int(poll_interval_ms)
        self._results: queue.Queue[tuple[bool, Any]] = queue.Queue()
        self._poll_id: str | None = None
        self._closing = False
        self._busy = False
        self._predicting = False
        self._load_error = False
        self._last_point: tuple[int, int] | None = None
        self._last_explanation: dict[str, Any] | None = None
        self._recognition_binding: dict[str, str] | None = None
        self._probability_bars: list[tuple[ttk.Progressbar, tk.StringVar]] = []
        self._feature_rows: list[dict[str, Any]] = []
        self.label_buttons: list[ttk.Radiobutton] = []
        self.drawing_image = Image.new("L", (_CANVAS_SIZE, _CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self.drawing_image)

        self.status_var = tk.StringVar(value="正在加载默认识别模型……")
        self.preferred_var = tk.StringVar(value="首选")
        self.runner_up_var = tk.StringVar(value="次选")
        self.preferred_digit_var = tk.StringVar(value="—")
        self.runner_up_digit_var = tk.StringVar(value="—")
        self.preferred_probability_var = tk.StringVar(value="—")
        self.runner_probability_var = tk.StringVar(value="—")
        self.margin_var = tk.StringVar(value="联合分差：—    先验差：—")
        self.label_var = tk.StringVar(value="")

        self._configure_style()
        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if model is not None:
            self.model = _validate_model(model)
            self._ready = True
            self._set_ready_state()
        else:
            self.model = None
            self._ready = False
            self._start_loading()

    @property
    def drawing(self) -> Image.Image:
        """Compatibility-friendly public view of the recognition image."""

        return self.drawing_image

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("App.TFrame", background=_BACKGROUND)
        style.configure("Panel.TFrame", background=_PANEL)
        style.configure("PanelLight.TFrame", background=_PANEL_LIGHT)
        style.configure("Panel.TLabel", background=_PANEL, foreground=_TEXT,
                        font=("Microsoft YaHei UI", 9))
        style.configure("Muted.TLabel", background=_PANEL, foreground=_MUTED,
                        font=("Microsoft YaHei UI", 9))
        style.configure("Title.TLabel", background=_BACKGROUND, foreground=_TEXT,
                        font=("Microsoft YaHei UI", 19, "bold"))
        style.configure("Section.TLabel", background=_PANEL, foreground=_TEXT,
                        font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("Hero.TLabel", background=_PANEL_LIGHT, foreground=_CYAN,
                        font=("Segoe UI", 34, "bold"))
        style.configure("HeroSmall.TLabel", background=_PANEL_LIGHT, foreground=_BLUE,
                        font=("Segoe UI", 29, "bold"))
        style.configure("Body.TLabel", background=_PANEL_LIGHT, foreground=_TEXT,
                        font=("Microsoft YaHei UI", 9))
        style.configure("Percent.TLabel", background=_PANEL_LIGHT, foreground=_MUTED,
                        font=("Segoe UI", 10))
        style.configure("Digit.TRadiobutton", background=_PANEL_LIGHT,
                        foreground=_TEXT, bordercolor=_EDGE, borderwidth=1,
                        relief="flat", padding=(8, 4),
                        font=("Segoe UI", 10, "bold"), anchor="center")
        style.layout("Digit.TRadiobutton", style.layout("Toolbutton"))
        style.map("Digit.TRadiobutton",
                  background=[("selected", _CYAN), ("active", "#1a3047")],
                  foreground=[("selected", "#041217"), ("!selected", _TEXT)],
                  bordercolor=[("selected", _CYAN), ("!selected", _EDGE)])
        style.configure("FeatureName.TLabel", background=_PANEL_LIGHT, foreground=_TEXT,
                        font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("FeatureState.TLabel", background=_PANEL_LIGHT, foreground=_MUTED,
                        font=("Microsoft YaHei UI", 8))
        style.configure("Enabled.TLabel", background="#12352f", foreground=_CYAN,
                        font=("Microsoft YaHei UI", 8, "bold"))
        style.configure("Inactive.TLabel", background="#33251e", foreground=_NEGATIVE,
                        font=("Microsoft YaHei UI", 8, "bold"))
        style.configure("Pending.TLabel", background="#17283a", foreground=_MUTED,
                        font=("Microsoft YaHei UI", 8, "bold"))
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 10, "bold"),
                        padding=(13, 7), foreground="#041217", background=_CYAN,
                        bordercolor=_EDGE, borderwidth=1, relief="flat")
        style.map("Primary.TButton", background=[("disabled", "#295c5c"),
                                                  ("active", "#7be9de")])
        style.configure("Secondary.TButton", font=("Microsoft YaHei UI", 10),
                        padding=(13, 7), foreground=_TEXT, background=_PANEL_LIGHT,
                        bordercolor=_EDGE, borderwidth=1, relief="flat")
        style.map("Secondary.TButton", background=[("active", "#1a3047")])
        style.configure("Probability.Horizontal.TProgressbar", troughcolor="#16283a",
                        background=_CYAN, bordercolor="#16283a", lightcolor=_CYAN,
                        darkcolor=_CYAN, thickness=7)

    def _build_widgets(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        outer = ttk.Frame(self.root, style="App.TFrame", padding=(14, 12))
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, minsize=326, weight=0)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(0, minsize=48, weight=0)
        outer.rowconfigure(1, minsize=365, weight=0)
        outer.rowconfigure(2, weight=1)
        outer.rowconfigure(3, minsize=30, weight=0)

        header = ttk.Frame(outer, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="手写数字识别", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, text="12 项联合特征", style="Muted.TLabel").grid(
            row=0, column=1, sticky="e", padx=(10, 3)
        )

        self._build_drawing_panel(outer)
        self._build_result_panel(outer)
        self.feature_panel = self._build_feature_panel(outer)

        footer = ttk.Frame(outer, style="App.TFrame")
        footer.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(
            footer,
            text="正值支持首选，负值支持次选；数值为本次比较的对数支持度。",
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.status_label = ttk.Label(footer, textvariable=self.status_var,
                                      style="Muted.TLabel", anchor="e")
        self.status_label.grid(row=0, column=1, sticky="e")

    def _build_drawing_panel(self, outer: ttk.Frame) -> None:
        panel = ttk.Frame(outer, style="Panel.TFrame", padding=(12, 8))
        panel.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="在此书写", style="Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        self.canvas = tk.Canvas(
            panel,
            width=_CANVAS_SIZE,
            height=_CANVAS_SIZE,
            background="#030a12",
            highlightthickness=1,
            highlightbackground=_EDGE,
            borderwidth=0,
            takefocus=True,
        )
        self.canvas.grid(row=1, column=0, sticky="n", pady=(0, 7))
        self._paint_canvas_grid()
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        buttons = ttk.Frame(panel, style="Panel.TFrame")
        buttons.grid(row=2, column=0, sticky="ew")
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.recognize_button = ttk.Button(
            buttons, text="开始识别", command=self.recognize,
            style="Primary.TButton", state=tk.DISABLED,
        )
        self.recognize_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.clear_button = ttk.Button(
            buttons, text="清空", command=self.clear_drawing,
            style="Secondary.TButton",
        )
        self.clear_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.retry_button = ttk.Button(
            buttons, text="重试加载模型", command=self.retry_loading,
            style="Secondary.TButton", state=tk.DISABLED,
        )
        self.retry_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.retry_button.grid_remove()

    def _build_result_panel(self, outer: ttk.Frame) -> None:
        panel = ttk.Frame(outer, style="Panel.TFrame", padding=(14, 10))
        panel.grid(row=1, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(3, weight=1)
        ttk.Label(panel, text="本次判断", style="Section.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )

        hero = ttk.Frame(panel, style="PanelLight.TFrame", padding=(12, 6))
        hero.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        hero.columnconfigure(0, weight=1)
        hero.columnconfigure(1, weight=1)
        first = ttk.Frame(hero, style="PanelLight.TFrame")
        first.grid(row=0, column=0, sticky="w")
        ttk.Label(first, textvariable=self.preferred_var, style="Body.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        first_result = ttk.Frame(first, style="PanelLight.TFrame")
        first_result.grid(row=1, column=0, sticky="w")
        ttk.Label(first_result, textvariable=self.preferred_digit_var,
                  style="Hero.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(first_result, textvariable=self.preferred_probability_var,
                  style="Percent.TLabel").grid(row=0, column=1, sticky="w", padx=(9, 0))
        second = ttk.Frame(hero, style="PanelLight.TFrame")
        second.grid(row=0, column=1, sticky="w")
        ttk.Label(second, textvariable=self.runner_up_var, style="Body.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        second_result = ttk.Frame(second, style="PanelLight.TFrame")
        second_result.grid(row=1, column=0, sticky="w")
        ttk.Label(second_result, textvariable=self.runner_up_digit_var,
                  style="HeroSmall.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(second_result, textvariable=self.runner_probability_var,
                  style="Percent.TLabel").grid(row=0, column=1, sticky="w", padx=(9, 0))

        ttk.Label(panel, text="0 至 9 概率", style="Muted.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="nw", pady=(2, 1)
        )
        self.probability_panel = ttk.Frame(panel, style="Panel.TFrame")
        self.probability_panel.grid(row=3, column=0, columnspan=2, sticky="nsew")
        self.probability_panel.columnconfigure(0, weight=1)
        self.probability_panel.columnconfigure(1, weight=1)
        self._probability_bars.clear()
        for digit in range(10):
            column, row = divmod(digit, 5)
            item = ttk.Frame(self.probability_panel, style="Panel.TFrame", padding=(2, 2))
            item.grid(row=row, column=column, sticky="ew", padx=(0, 12) if column == 0 else (12, 0))
            item.columnconfigure(1, weight=1)
            tk.Label(item, text=str(digit), background=_PANEL, foreground=_TEXT,
                     font=("Segoe UI", 10, "bold"), width=2).grid(row=0, column=0, sticky="w")
            bar = ttk.Progressbar(item, maximum=100.0,
                                  style="Probability.Horizontal.TProgressbar")
            bar.grid(row=0, column=1, sticky="ew", padx=(6, 9))
            probability_var = tk.StringVar(value="—")
            tk.Label(item, textvariable=probability_var, background=_PANEL,
                     foreground=_MUTED, font=("Segoe UI", 9), width=7,
                     anchor="e").grid(row=0, column=2, sticky="e")
            self._probability_bars.append((bar, probability_var))

        label_row = ttk.Frame(panel, style="Panel.TFrame")
        label_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        label_row.columnconfigure(1, weight=1)
        ttk.Label(label_row, text="真实数字", style="Muted.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        digit_selector = ttk.Frame(label_row, style="Panel.TFrame")
        digit_selector.grid(row=0, column=1, sticky="ew")
        for digit in range(10):
            digit_selector.columnconfigure(digit, weight=1, uniform="digits")
            button = ttk.Radiobutton(
                digit_selector,
                text=str(digit),
                value=str(digit),
                variable=self.label_var,
                style="Digit.TRadiobutton",
            )
            button.grid(row=0, column=digit, sticky="ew", padx=2)
            self.label_buttons.append(button)
        self.save_button = ttk.Button(
            label_row,
            text="保存样本",
            command=self.save_sample,
            style="Secondary.TButton",
        )
        self.save_button.grid(row=0, column=2, sticky="e", padx=(8, 0))

    def _build_feature_panel(self, outer: ttk.Frame) -> ttk.Frame:
        panel = ttk.Frame(outer, style="Panel.TFrame", padding=(12, 8))
        panel.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        for grid_row in range(1, 7):
            panel.rowconfigure(grid_row, weight=1)
        heading = ttk.Frame(panel, style="Panel.TFrame")
        heading.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, text="特征作用", style="Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(heading, text="12 项特征 · 状态与本次分差",
                  style="Muted.TLabel").grid(row=0, column=1, sticky="e")

        self._feature_rows.clear()
        for index, name in enumerate(FEATURE_LABELS):
            column, row = divmod(index, 6)
            card = ttk.Frame(panel, style="PanelLight.TFrame", padding=(8, 4))
            card.grid(row=row + 1, column=column, sticky="nsew",
                      padx=(0, 5) if column == 0 else (5, 0), pady=2)
            card.columnconfigure(0, minsize=86, weight=0)
            card.columnconfigure(1, weight=1)
            card.columnconfigure(2, weight=0)
            card.columnconfigure(3, weight=0)
            ttk.Label(card, text=name, style="FeatureName.TLabel").grid(
                row=0, column=0, sticky="w", padx=(0, 7)
            )
            state_var = tk.StringVar(value="状态 —")
            ttk.Label(card, textvariable=state_var, style="FeatureState.TLabel").grid(
                row=0, column=1, sticky="w", padx=(0, 6)
            )
            enabled_var = tk.StringVar(value="待识别")
            enabled = ttk.Label(card, textvariable=enabled_var, style="Pending.TLabel", padding=(5, 2))
            enabled.grid(row=0, column=2, sticky="e", padx=(0, 7))
            effect_var = tk.StringVar(value="本次作用 —")
            effect = ttk.Label(card, textvariable=effect_var, style="FeatureState.TLabel",
                               anchor="e")
            effect.grid(row=0, column=3, sticky="e")
            self._feature_rows.append(
                {
                    "state": state_var,
                    "effect": effect_var,
                    "effect_widget": effect,
                    "enabled_widget": enabled,
                    "enabled": enabled_var,
                    "card": card,
                }
            )
        return panel

    def _paint_canvas_grid(self) -> None:
        self.canvas.delete("all")
        for coordinate in range(28, _CANVAS_SIZE, 28):
            self.canvas.create_line(coordinate, 0, coordinate, _CANVAS_SIZE,
                                    fill="#142432", width=1)
            self.canvas.create_line(0, coordinate, _CANVAS_SIZE, coordinate,
                                    fill="#142432", width=1)

    @property
    def ready(self) -> bool:
        return self._ready

    def _start_loading(self) -> None:
        if self._closing or self._busy:
            return
        self._busy = True
        self._load_error = False
        self.status_var.set("正在加载默认识别模型……")
        self.retry_button.configure(state=tk.DISABLED)
        self.recognize_button.configure(state=tk.DISABLED)
        worker = threading.Thread(target=self._load_worker, daemon=True,
                                  name="locked-model-loader")
        worker.start()
        self._schedule_poll()

    def _load_worker(self) -> None:
        try:
            model = _validate_model(self._model_loader())
        except Exception as exc:
            self._results.put((False, exc))
        else:
            self._results.put((True, model))

    def _schedule_poll(self) -> None:
        if not self._closing and self._poll_id is None:
            self._poll_id = self.root.after(self._poll_interval_ms, self._poll_loading)

    def _poll_loading(self) -> None:
        self._poll_id = None
        if self._closing:
            return
        try:
            succeeded, payload = self._results.get_nowait()
        except queue.Empty:
            self._schedule_poll()
            return
        self._busy = False
        if succeeded:
            self.model = payload
            self._ready = True
            self._set_ready_state()
            self.status_var.set("默认识别模型已就绪，可以开始识别。")
        else:
            self._load_error = True
            self.model = None
            self._ready = False
            _LOGGER.error(
                "加载固定模型失败",
                exc_info=(type(payload), payload, payload.__traceback__),
            )
            self.status_var.set("默认识别模型加载失败，请点击“重试加载模型”。")
            self.retry_button.configure(state=tk.NORMAL)
            self.retry_button.grid()
            self.recognize_button.configure(state=tk.DISABLED)

    def _set_ready_state(self) -> None:
        self._busy = False
        self._load_error = False
        self.retry_button.configure(state=tk.DISABLED)
        self.retry_button.grid_remove()
        self.recognize_button.configure(state=tk.NORMAL)

    def retry_loading(self) -> None:
        if self._ready or self._busy:
            return
        self._start_loading()

    def _on_press(self, event: Any) -> None:
        point = self._canvas_point(event.x, event.y)
        self._last_point = point
        self._draw_dot(point)
        self._input_changed()

    def _on_drag(self, event: Any) -> None:
        point = self._canvas_point(event.x, event.y)
        if self._last_point is None:
            self._draw_dot(point)
        else:
            self.canvas.create_line(
                *self._last_point, *point, fill=_CYAN, width=18,
                capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True, splinesteps=12,
            )
            self._pillow_draw.line((self._last_point, point), fill=255, width=18)
            self._draw_dot(point)
        self._last_point = point
        self._input_changed()

    def _on_release(self, _event: Any) -> None:
        self._last_point = None

    @staticmethod
    def _canvas_point(x: int, y: int) -> tuple[int, int]:
        return max(0, min(_CANVAS_SIZE - 1, int(x))), max(0, min(_CANVAS_SIZE - 1, int(y)))

    def _draw_dot(self, point: tuple[int, int]) -> None:
        x, y = point
        radius = 9
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                fill=_CYAN, outline=_CYAN)
        self._pillow_draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                                  fill=255)

    def _input_changed(self) -> None:
        self._clear_result_views()
        if self._busy:
            self.status_var.set("模型正在加载，书写内容已保留。")
        elif self._ready:
            self.status_var.set("书写已更新，点击“开始识别”。")

    def recognize(self) -> None:
        if not self._ready or self.model is None:
            self.status_var.set("默认识别模型尚未就绪，请等待或重试加载。")
            return
        if self._predicting:
            return
        drawing = self.drawing_image.copy()
        raw = ui_backend.prepare_model_input(drawing)
        if raw is None:
            self.status_var.set("画板为空，请先写一个数字。")
            return
        self._predicting = True
        self.recognize_button.configure(state=tk.DISABLED)
        self.status_var.set("正在识别……")
        try:
            states = np.asarray(ui_model.extract_feature_states(raw))
            if states.shape != (1, 12) or states.dtype.kind not in "iu":
                raise ValueError("识别特征结构不正确")
            explanation = explain_prediction(self.model, states[0])
            self._render_explanation(explanation)
            self._last_explanation = explanation
            self._recognition_binding = {
                "raw280_pixel_sha256": ui_samples.pixel_sha256(
                    np.asarray(drawing), expected_shape=(280, 280)
                ),
                "prepared28_pixel_sha256": ui_samples.pixel_sha256(
                    raw.reshape(28, 28), expected_shape=(28, 28)
                ),
                "recognized_utc": datetime.now(timezone.utc).isoformat().replace(
                    "+00:00", "Z"
                ),
            }
        except Exception:
            _LOGGER.exception("数字识别失败")
            self.status_var.set("识别失败，请重试或重新书写。")
        else:
            self.status_var.set("识别完成。")
        finally:
            self._predicting = False
            self.recognize_button.configure(state=tk.NORMAL if self._ready else tk.DISABLED)

    def _render_explanation(self, explanation: Mapping[str, Any]) -> None:
        preferred = int(explanation["top1"])
        runner_up = int(explanation["top2"])
        probabilities = np.asarray(explanation["probabilities"], dtype=np.float64)
        self.preferred_var.set("首选")
        self.runner_up_var.set("次选")
        self.preferred_digit_var.set(str(preferred))
        self.runner_up_digit_var.set(str(runner_up))
        self.preferred_probability_var.set(_format_probability(probabilities[preferred]))
        self.runner_probability_var.set(_format_probability(probabilities[runner_up]))
        self.margin_var.set(
            f"联合分差 {float(explanation['margin']):+.3f}\n"
            f"先验差 {float(explanation['prior_difference']):+.3f}"
        )
        for digit, (bar, probability_var) in enumerate(self._probability_bars):
            probability = float(probabilities[digit])
            bar.configure(value=probability * 100.0)
            probability_var.set(_format_probability(probability))
        rows = tuple(explanation["features"])
        if len(rows) != 12:
            raise ValueError("识别解释必须包含 12 项特征")
        for index, item in enumerate(rows):
            value = float(item["log_difference"])
            direction = item["direction"]
            is_enabled = bool(item["enabled"])
            if not is_enabled:
                label, color, enabled_label = "本次停用", _NEUTRAL, "本次停用"
            elif direction == "preferred":
                label, color = "支持首选", _CYAN
                enabled_label = "已启用"
            elif direction == "runner_up":
                label, color = "支持次选", _NEGATIVE
                enabled_label = "已启用"
            else:
                label, color = "两者持平", _NEUTRAL
                enabled_label = "已启用"
            row = self._feature_rows[index]
            row["state"].set(f"状态：{item['state_label']}")
            row["enabled"].set(enabled_label)
            row["enabled_widget"].configure(
                style="Enabled.TLabel" if is_enabled else "Inactive.TLabel"
            )
            row["effect"].set(
                label if not is_enabled else f"{label}  {value:+.3f}"
            )
            row["effect_widget"].configure(foreground=color)

    def _clear_result_views(self) -> None:
        self._last_explanation = None
        self._recognition_binding = None
        self.label_var.set("")
        self.preferred_var.set("首选")
        self.runner_up_var.set("次选")
        self.preferred_digit_var.set("—")
        self.runner_up_digit_var.set("—")
        self.preferred_probability_var.set("—")
        self.runner_probability_var.set("—")
        self.margin_var.set("联合分差：—\n先验差：—")
        for bar, probability_var in self._probability_bars:
            bar.configure(value=0.0)
            probability_var.set("—")
        for row in self._feature_rows:
            row["state"].set("状态 —")
            row["enabled"].set("待识别")
            row["enabled_widget"].configure(style="Pending.TLabel")
            row["effect"].set("本次作用 —")
            row["effect_widget"].configure(foreground=_NEUTRAL)

    def _recognition_record(
        self, raw_sha256: str, prepared_sha256: str
    ) -> dict[str, Any] | None:
        binding = self._recognition_binding
        explanation = self._last_explanation
        if (
            binding is None
            or explanation is None
            or binding.get("raw280_pixel_sha256") != raw_sha256
            or binding.get("prepared28_pixel_sha256") != prepared_sha256
        ):
            return None
        return {
            "recognized_utc": binding["recognized_utc"],
            "bound_raw280_pixel_sha256": raw_sha256,
            "bound_prepared28_pixel_sha256": prepared_sha256,
            "top1": int(explanation["top1"]),
            "top2": int(explanation["top2"]),
            "probabilities": [float(value) for value in explanation["probabilities"]],
            "margin": float(explanation["margin"]),
            "prior_difference": float(explanation["prior_difference"]),
            "feature_difference_sum": float(explanation["feature_difference_sum"]),
            "features": [
                {
                    "code": str(item["code"]),
                    "name": str(item["name"]),
                    "state": int(item["state"]),
                    "state_label": str(item["state_label"]),
                    "enabled": bool(item["enabled"]),
                    "log_difference": float(item["log_difference"]),
                    "direction": str(item["direction"]),
                }
                for item in explanation["features"]
            ],
        }

    def save_sample(self) -> None:
        """Save the current pixels with an explicit user-entered true label."""

        raw_label = self.label_var.get().strip()
        if len(raw_label) != 1 or raw_label not in "0123456789":
            self.status_var.set("请选择真实数字（0–9）。")
            return
        drawing = self.drawing_image.copy()
        prepared = ui_backend.prepare_model_input(drawing)
        if prepared is None:
            self.status_var.set("画板为空，先写一个数字再保存。")
            return
        try:
            from assignment2.research_v2 import preprocessing
            normalized, _diagnostics = preprocessing.transform_images(prepared)
            raw_sha = ui_samples.pixel_sha256(
                np.asarray(drawing), expected_shape=(280, 280)
            )
            prepared_pixels = prepared.reshape(28, 28)
            prepared_sha = ui_samples.pixel_sha256(
                prepared_pixels, expected_shape=(28, 28)
            )
            measured_states = np.asarray(ui_model.extract_feature_states(prepared))
            if (
                measured_states.shape != (1, len(ui_model.FEATURE_NAMES))
                or measured_states.dtype.kind not in "iu"
            ):
                raise ValueError("特征测量结果结构无效")
            measured = measured_states[0].astype(np.int64, copy=False)
            if any(
                int(value) < 0 or int(value) >= ui_model.FEATURE_CARDS[index]
                for index, value in enumerate(measured)
            ):
                raise ValueError("特征测量状态超出模型定义范围")
            enabled = np.asarray(ui_model.gate_enabled(measured), dtype=bool)
            if enabled.shape != (len(ui_model.FEATURE_NAMES),):
                raise ValueError("门控状态结构无效")
            measurements = {
                "feature_codes": list(ui_model.FEATURE_NAMES),
                "feature_names_zh": list(ui_model.FEATURE_LABELS),
                "states": [int(value) for value in measured],
                "state_labels_zh": [
                    str(ui_model.FEATURE_STATES[index][int(value)])
                    for index, value in enumerate(measured)
                ],
                "enabled": [bool(value) for value in enabled],
            }
            recognition = self._recognition_record(raw_sha, prepared_sha)
            model_metadata = getattr(self.model, "metadata", None)
            if not isinstance(model_metadata, Mapping):
                model_metadata = ui_model.get_model_metadata()
            metadata = {
                "transform_version": ui_backend.TRANSFORM_VERSION,
                "model": dict(model_metadata),
                "measurements": measurements,
                "recognition": recognition,
                "recognition_binding_matches_current_image": recognition is not None,
            }
            result = ui_samples.save_ui_capture(
                drawing,
                prepared,
                normalized[0],
                int(raw_label),
                metadata,
                manual_dir=self.manual_dir,
            )
        except ui_samples.CaptureConflictError as exc:
            _LOGGER.exception("手写样本与已有记录冲突")
            if "其他标签" in str(exc):
                self.status_var.set(str(exc))
            else:
                self.status_var.set("保存冲突：已有不同诊断记录，原文件未改动。")
        except manual_data.ManualDataError as exc:
            _LOGGER.exception("手写样本与已有真实标签冲突或保存失败")
            if "different label" in str(exc):
                self.status_var.set("这幅图已有其他真实数字标签，原标注未改动。")
            else:
                self.status_var.set("保存未完成，请重试。")
        except Exception:
            _LOGGER.exception("手写样本保存失败")
            self.status_var.set("保存未完成，请重试。")
        else:
            if result.get("idempotent"):
                self.status_var.set("该图像与标签已保存，没有覆盖或重复添加。")
            else:
                self.status_var.set(f"已保存图像及真实数字 {raw_label}。")

    def clear_drawing(self) -> None:
        self._paint_canvas_grid()
        self.drawing_image = Image.new("L", (_CANVAS_SIZE, _CANVAS_SIZE), color=0)
        self._pillow_draw = ImageDraw.Draw(self.drawing_image)
        self._last_point = None
        self._clear_result_views()
        if self._busy:
            self.status_var.set("画板已清空，模型正在加载。")
        elif self._ready:
            self.status_var.set("画板已清空，可以继续书写。")
        elif self._load_error:
            self.status_var.set("模型加载失败，请点击“重试加载模型”。")

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


__all__ = ("ModernDigitDrawingApp",)
