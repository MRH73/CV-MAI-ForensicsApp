"""Structured Model Passport viewer widget and non-blocking darkroom window."""

from __future__ import annotations

import json
import math
import tkinter as tk
from tkinter import ttk
from typing import Any

from .theme import COLORS, apply_theme, get_fonts, style_matplotlib_figure


def _as_float_list(raw: Any) -> list[float]:
    """Convert a sequence of numeric values to finite floats, ignoring invalid items."""
    if not isinstance(raw, (list, tuple)):
        return []
    result: list[float] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        try:
            value = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            result.append(value)
    return result


def extract_training_curves(passport: dict[str, Any]) -> dict[str, list[float]]:
    """Extract numeric training curves from standard or two-phase model passports.

    Supports single-phase Keras histories (e.g. VGG) as well as two-phase
    transfer-learning histories (e.g. InceptionV3 ``head_*`` + ``fine_tuning_*``).
    Returns an empty dict when no training history is present (e.g. YOLO, U-Net).
    """
    if not isinstance(passport, dict):
        return {}

    history = passport.get("training_history")
    if not isinstance(history, dict):
        history = passport.get("history")
    if not isinstance(history, dict):
        return {}

    curves: dict[str, list[float]] = {}
    consumed_keys: set[str] = set()

    # Combine two-phase transfer learning curves (head + fine-tuning) into unified series.
    phase_metrics = ("accuracy", "val_accuracy", "loss", "val_loss", "learning_rate")
    for metric in phase_metrics:
        head_key = f"head_{metric}"
        ft_keys = (f"fine_tuning_{metric}", f"fine_tune_{metric}")
        combined: list[float] = []
        if head_key in history:
            combined.extend(_as_float_list(history[head_key]))
            consumed_keys.add(head_key)
        for ft_key in ft_keys:
            if ft_key in history:
                combined.extend(_as_float_list(history[ft_key]))
                consumed_keys.add(ft_key)
        if combined:
            curves[metric] = combined

    # Include direct series (preferring explicit direct keys when present).
    for key, raw_values in history.items():
        if key in consumed_keys:
            continue
        series = _as_float_list(raw_values)
        if series:
            curves[str(key)] = series

    return curves


def _format_percent(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    if 0.0 <= numeric <= 1.0:
        return f"{numeric * 100:.2f}%"
    return f"{numeric:.2f}%"


def _format_float(value: Any, decimals: int = 4) -> str | None:
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return f"{numeric:.{decimals}f}"


def extract_passport_summary(passport: dict[str, Any]) -> dict[str, str]:
    """Extract clean, human-readable metadata key/value strings from a model passport.

    Handles VGG, InceptionV3, YOLO, and U-Net passport schemas gracefully.
    """
    if not isinstance(passport, dict):
        return {}

    summary: dict[str, str] = {}

    if passport.get("model_name"):
        summary["Model"] = str(passport["model_name"])
    if passport.get("architecture"):
        summary["Architecture"] = str(passport["architecture"])
    if passport.get("task"):
        summary["Task"] = str(passport["task"])
    if passport.get("framework"):
        summary["Framework"] = str(passport["framework"])
    if passport.get("backbone"):
        summary["Backbone"] = str(passport["backbone"])
    if passport.get("initial_weights"):
        summary["Initial weights"] = str(passport["initial_weights"])
    if passport.get("dataset"):
        summary["Dataset"] = str(passport["dataset"])

    # Input dimensions + color mode
    input_size = passport.get("input_size")
    color_mode = passport.get("color_mode")
    input_parts: list[str] = []
    if isinstance(input_size, (list, tuple)) and len(input_size) >= 2:
        input_parts.append(f"{input_size[0]} × {input_size[1]}")
    elif input_size is not None:
        input_parts.append(str(input_size))
    if color_mode:
        input_parts.append(str(color_mode))
    if input_parts:
        summary["Input"] = " ".join(input_parts)

    # Classes
    class_names = passport.get("class_names")
    if isinstance(class_names, (list, tuple)) and class_names:
        preview_items = [str(name) for name in class_names[:5]]
        preview = ", ".join(preview_items)
        if len(class_names) > 5:
            preview += ", …"
        summary["Classes"] = f"{len(class_names)} ({preview})"

    # Preprocessing / normalization
    preprocessing = passport.get("preprocessing")
    if isinstance(preprocessing, dict) and preprocessing.get("mode"):
        summary["Preprocessing"] = str(preprocessing["mode"])
    elif isinstance(preprocessing, str) and preprocessing:
        summary["Preprocessing"] = preprocessing
    elif passport.get("normalization"):
        summary["Preprocessing"] = str(passport["normalization"])

    # Sample size breakdown
    sample_size = passport.get("sample_size")
    if isinstance(sample_size, dict):
        parts: list[str] = []
        for label, key in (("Train", "training"), ("Val", "validation"), ("Test", "test")):
            val = sample_size.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                parts.append(f"{label} {val:,}")
        if parts:
            summary["Sample size"] = " / ".join(parts)

    # Training metadata
    training = passport.get("training")
    if isinstance(training, dict):
        if "epochs_completed" in training and "epochs_requested" in training:
            summary["Epochs"] = f"{training['epochs_completed']} / {training['epochs_requested']}"
        elif "head_epochs_requested" in training or "fine_tune_epochs_requested" in training:
            head_ep = training.get("head_epochs_requested")
            ft_ep = training.get("fine_tune_epochs_requested")
            ep_parts: list[str] = []
            if head_ep is not None:
                ep_parts.append(f"{head_ep} head")
            if ft_ep is not None:
                ep_parts.append(f"{ft_ep} fine-tune")
            if ep_parts:
                summary["Epochs"] = " + ".join(ep_parts)
        elif "epochs" in training:
            summary["Epochs"] = str(training["epochs"])

        if training.get("batch_size") is not None:
            summary["Batch size"] = str(training["batch_size"])

        optimizer = training.get("optimizer") or training.get("head_optimizer")
        if optimizer:
            summary["Optimizer"] = str(optimizer)

        if training.get("loss"):
            summary["Loss"] = str(training["loss"])

        best_val = _format_percent(training.get("best_validation_accuracy"))
        if best_val is not None:
            summary["Best val accuracy"] = best_val

        test_acc = _format_percent(training.get("test_accuracy"))
        if test_acc is not None:
            summary["Test accuracy"] = test_acc

        test_loss = _format_float(training.get("test_loss"), decimals=4)
        if test_loss is not None:
            summary["Test loss"] = test_loss

    # Derive best validation accuracy from curves if not already present.
    if "Best val accuracy" not in summary:
        curves = extract_training_curves(passport)
        val_acc_curve = curves.get("val_accuracy")
        if val_acc_curve:
            best_curve_val = _format_percent(max(val_acc_curve))
            if best_curve_val is not None:
                summary["Best val accuracy"] = best_curve_val

    # Segmentation metrics (U-Net)
    val_dice = _format_float(passport.get("val_dice"), decimals=3)
    if val_dice is not None:
        summary["Val Dice"] = val_dice

    test_metrics = passport.get("test_metrics")
    if isinstance(test_metrics, dict):
        dice_mean = _format_float(test_metrics.get("dice_mean"), decimals=3)
        dice_std = _format_float(test_metrics.get("dice_std"), decimals=3)
        if dice_mean is not None and dice_std is not None:
            summary["Test Dice"] = f"{dice_mean} ± {dice_std}"
        elif dice_mean is not None:
            summary["Test Dice"] = dice_mean

    if passport.get("threshold") is not None:
        summary["Threshold"] = str(passport["threshold"])

    return summary


def _select_kpis(summary: dict[str, str]) -> list[tuple[str, str]]:
    """Select up to four concise headline KPIs for the Overview banner."""
    preferred_keys = (
        "Test accuracy",
        "Best val accuracy",
        "Test Dice",
        "Val Dice",
        "Input",
        "Epochs",
        "Batch size",
    )
    kpis: list[tuple[str, str]] = []
    for key in preferred_keys:
        if key in summary:
            kpis.append((key, summary[key]))
        if len(kpis) >= 4:
            break
    return kpis


class PassportViewer(ttk.Frame):
    """Structured darkroom widget for inspecting a model passport."""

    def __init__(
        self,
        parent: tk.Misc,
        passport: dict[str, Any],
        passport_name: str = "",
    ) -> None:
        super().__init__(parent, style="App.TFrame")
        self.passport = passport
        self.passport_name = passport_name
        self.summary = extract_passport_summary(passport)
        self.curves = extract_training_curves(passport)
        self.figure: Any = None
        self._fonts = get_fonts(self)

        self._build_ui()

    def _build_ui(self) -> None:
        # Top header bar
        header = ttk.Frame(self, style="Surface.TFrame", padding=(16, 12))
        header.pack(fill="x")

        title_text = self.summary.get("Model") or self.passport_name or "Model Passport"
        ttk.Label(header, text=title_text, style="Title.TLabel", wraplength=680).pack(anchor="w")
        if self.passport_name:
            ttk.Label(header, text=self.passport_name, style="Caption.TLabel").pack(
                anchor="w", pady=(2, 0)
            )

        ttk.Separator(self, orient="horizontal", style="Dark.TSeparator").pack(fill="x")

        # Main notebook
        self.notebook = ttk.Notebook(self, style="Dark.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=12, pady=12)

        overview_tab = ttk.Frame(self.notebook, style="Surface.TFrame")
        self.notebook.add(overview_tab, text="Overview")
        self._build_overview_tab(overview_tab)

        if self._has_plottable_curves():
            curves_tab = ttk.Frame(self.notebook, style="Surface.TFrame")
            self.notebook.add(curves_tab, text="Training Curves")
            self._build_curves_tab(curves_tab)

        raw_tab = ttk.Frame(self.notebook, style="Surface.TFrame")
        self.notebook.add(raw_tab, text="Raw JSON")
        self._build_raw_json_tab(raw_tab)

    def _has_plottable_curves(self) -> bool:
        return any(
            key != "learning_rate" and len(values) > 0
            for key, values in self.curves.items()
        ) or ("learning_rate" in self.curves and len(self.curves["learning_rate"]) > 0)

    def _build_overview_tab(self, parent: ttk.Frame) -> None:
        canvas = tk.Canvas(
            parent,
            background=COLORS["bg_surface"],
            borderwidth=0,
            highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            parent,
            orient="vertical",
            command=canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        content = ttk.Frame(canvas, style="Surface.TFrame", padding=14)
        content.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        win_id = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        # Headline KPI cards
        kpis = _select_kpis(self.summary)
        if kpis:
            kpi_row = ttk.Frame(content, style="Surface.TFrame")
            kpi_row.pack(fill="x", pady=(0, 12))
            for idx, (label, value) in enumerate(kpis):
                kpi_row.columnconfigure(idx, weight=1, uniform="kpi")
                card = ttk.Frame(kpi_row, style="Card.TFrame", padding=(12, 10))
                card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 8, 0))
                ttk.Label(card, text=label.upper(), style="CardCaption.TLabel").pack(anchor="w")
                ttk.Label(card, text=value, style="Kpi.TLabel").pack(anchor="w", pady=(4, 0))

        # Structured metadata card
        meta_card = ttk.Frame(content, style="Card.TFrame", padding=(14, 12))
        meta_card.pack(fill="x", pady=(0, 10))
        meta_card.columnconfigure(1, weight=1)

        ttk.Label(meta_card, text="Model Metadata", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        if not self.summary:
            ttk.Label(
                meta_card,
                text="No structured metadata fields found in this passport.",
                style="CardCaption.TLabel",
            ).grid(row=1, column=0, columnspan=2, sticky="w")
        else:
            for row_idx, (key, value) in enumerate(self.summary.items(), start=1):
                ttk.Label(meta_card, text=key, style="CardCaption.TLabel").grid(
                    row=row_idx, column=0, sticky="nw", padx=(0, 16), pady=3
                )
                ttk.Label(
                    meta_card,
                    text=value,
                    style="CardBody.TLabel",
                    wraplength=480,
                    justify="left",
                ).grid(row=row_idx, column=1, sticky="w", pady=3)

        # Optional preprocessing instructions note
        preprocessing = self.passport.get("preprocessing")
        if isinstance(preprocessing, dict) and preprocessing.get("instructions"):
            prep_card = ttk.Frame(content, style="Card.TFrame", padding=(14, 10))
            prep_card.pack(fill="x", pady=(0, 10))
            ttk.Label(prep_card, text="Preprocessing Instructions", style="CardTitle.TLabel").pack(
                anchor="w", pady=(0, 4)
            )
            ttk.Label(
                prep_card,
                text=str(preprocessing["instructions"]),
                style="CardBody.TLabel",
                wraplength=620,
                justify="left",
            ).pack(anchor="w")

    def _build_curves_tab(self, parent: ttk.Frame) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        has_acc = "accuracy" in self.curves or "val_accuracy" in self.curves
        has_loss = "loss" in self.curves or "val_loss" in self.curves

        panels: list[tuple[str, str, list[tuple[str, list[float], str]]]] = []
        if has_acc:
            acc_series: list[tuple[str, list[float], str]] = []
            if "accuracy" in self.curves:
                acc_series.append(("Train Accuracy", self.curves["accuracy"], COLORS["accent_primary"]))
            if "val_accuracy" in self.curves:
                acc_series.append(("Val Accuracy", self.curves["val_accuracy"], COLORS["success"]))
            panels.append(("Accuracy", "Accuracy", acc_series))

        if has_loss:
            loss_series: list[tuple[str, list[float], str]] = []
            if "loss" in self.curves:
                loss_series.append(("Train Loss", self.curves["loss"], COLORS["warning"]))
            if "val_loss" in self.curves:
                loss_series.append(("Val Loss", self.curves["val_loss"], COLORS["danger"]))
            panels.append(("Loss", "Loss", loss_series))

        if not panels:
            palette = (COLORS["accent_primary"], COLORS["success"], COLORS["warning"], COLORS["info"])
            other_series = [
                (name, values, palette[idx % len(palette)])
                for idx, (name, values) in enumerate(self.curves.items())
            ]
            panels.append(("Training Metrics", "Value", other_series))

        fig = Figure(figsize=(7.2, 3.8), dpi=100)
        axes_list = []
        for idx, (title, ylabel, series_list) in enumerate(panels, start=1):
            ax = fig.add_subplot(1, len(panels), idx)
            axes_list.append(ax)
            for label, values, color in series_list:
                epochs = list(range(1, len(values) + 1))
                marker = "o" if len(values) <= 12 else None
                ax.plot(epochs, values, label=label, color=color, linewidth=1.8, marker=marker, markersize=5)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.5)
            if len(series_list) > 1:
                ax.legend(loc="best", fontsize=8)

        style_matplotlib_figure(fig, axes_list)
        fig.tight_layout(pad=1.6)
        self.figure = fig

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def _build_raw_json_tab(self, parent: ttk.Frame) -> None:
        formatted = json.dumps(self.passport, indent=2, ensure_ascii=False)

        top_bar = ttk.Frame(parent, style="Surface.TFrame", padding=(10, 8, 10, 4))
        top_bar.pack(fill="x")
        ttk.Label(top_bar, text="Raw Passport JSON", style="Muted.TLabel").pack(side="left")

        copy_status = tk.StringVar(self, value="")
        ttk.Label(top_bar, textvariable=copy_status, style="Caption.TLabel").pack(
            side="right", padx=(8, 0)
        )

        def copy_json() -> None:
            try:
                self.clipboard_clear()
                self.clipboard_append(formatted)
                copy_status.set("Copied")
            except tk.TclError:
                copy_status.set("Clipboard unavailable")

        ttk.Button(
            top_bar,
            text="Copy JSON",
            style="Secondary.TButton",
            command=copy_json,
        ).pack(side="right")

        text_frame = ttk.Frame(parent, style="Surface.TFrame", padding=(10, 4, 10, 10))
        text_frame.pack(fill="both", expand=True)
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.raw_text = tk.Text(
            text_frame,
            wrap="none",
            background=COLORS["bg_canvas"],
            foreground=COLORS["text_primary"],
            insertbackground=COLORS["text_primary"],
            selectbackground=COLORS["accent_primary"],
            selectforeground="#FFFFFF",
            font=self._fonts["mono"],
            relief="flat",
            borderwidth=6,
            highlightthickness=1,
            highlightbackground=COLORS["border_subtle"],
        )
        v_scroll = ttk.Scrollbar(
            text_frame,
            orient="vertical",
            command=self.raw_text.yview,
            style="Dark.Vertical.TScrollbar",
        )
        h_scroll = ttk.Scrollbar(
            text_frame,
            orient="horizontal",
            command=self.raw_text.xview,
            style="Dark.Horizontal.TScrollbar",
        )
        self.raw_text.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        self.raw_text.insert("1.0", formatted)
        self.raw_text.configure(state="disabled")

        self.raw_text.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")


def show_passport_window(
    parent: tk.Misc,
    passport_name: str,
    passport: dict[str, Any],
) -> tk.Toplevel:
    """Open a non-blocking darkroom window displaying *passport*."""
    window = tk.Toplevel(parent)
    window.title(f"Model Passport — {passport_name}" if passport_name else "Model Passport")
    window.geometry("760x560")
    window.minsize(560, 400)
    window.resizable(True, True)

    apply_theme(window)

    viewer = PassportViewer(window, passport, passport_name=passport_name)
    viewer.pack(fill="both", expand=True)

    ttk.Separator(window, orient="horizontal", style="Dark.TSeparator").pack(fill="x")
    footer = ttk.Frame(window, style="Surface.TFrame", padding=(14, 10))
    footer.pack(fill="x")
    ttk.Button(
        footer,
        text="Close",
        style="Secondary.TButton",
        command=window.destroy,
    ).pack(side="right")

    window.bind("<Escape>", lambda _e: window.destroy())
    window.transient(parent.winfo_toplevel())
    return window
