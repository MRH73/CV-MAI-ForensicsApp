"""Centralized Precision Forensic Darkroom design system theme and styling helpers."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
from typing import Any

COLORS: dict[str, str] = {
    "bg_canvas": "#171717",
    "bg_surface": "#202020",
    "bg_elevated": "#2A2A2A",
    "bg_hover": "#383838",
    "border_subtle": "#414141",
    "text_primary": "#E7E7E7",
    "text_secondary": "#B0B0B0",
    "text_muted": "#777777",
    # Keep white text readable on primary controls (WCAG AA contrast).
    "accent_primary": "#6F6F6F",
    "accent_hover": "#5A5A5A",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "info": "#B8B8B8",
}

_FONT_SPEC = tuple[str, int] | tuple[str, int, str]


def _pick_family(candidates: tuple[str, ...], root: tk.Misc | None) -> str:
    """Return the first available font family on this system, or the primary candidate."""
    if root is not None:
        try:
            installed = set(tkfont.families(root))
            for family in candidates:
                if family in installed:
                    return family
        except tk.TclError:
            pass
    return candidates[0]


def get_fonts(root: tk.Misc | None = None) -> dict[str, _FONT_SPEC]:
    """Return platform-aware semantic font tuples for the darkroom UI."""
    platform = sys.platform
    if platform == "darwin":
        sans_candidates = ("SF Pro Text", "Helvetica Neue", "Helvetica")
        mono_candidates = ("SF Mono", "Menlo", "Monaco")
    elif platform.startswith("win"):
        sans_candidates = ("Segoe UI", "Calibri", "Arial")
        mono_candidates = ("Consolas", "Courier New")
    else:
        sans_candidates = ("DejaVu Sans", "Liberation Sans", "Helvetica")
        mono_candidates = ("DejaVu Sans Mono", "Liberation Mono", "Courier")

    sans = _pick_family(sans_candidates, root)
    mono = _pick_family(mono_candidates, root)

    return {
        "title": (sans, 14, "bold"),
        "section": (sans, 11, "bold"),
        "body": (sans, 10),
        "body_bold": (sans, 10, "bold"),
        "caption": (sans, 9),
        "mono": (mono, 10),
        "kpi": (sans, 18, "bold"),
    }


def apply_theme(root: tk.Tk | tk.Toplevel) -> dict[str, Any]:
    """Configure the clam-based Precision Forensic Darkroom ttk theme on *root*."""
    fonts = get_fonts(root)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    root.configure(background=COLORS["bg_canvas"])

    # Style Tk combobox popdown listbox and standard Tk popup menus.
    root.option_add("*TCombobox*Listbox.background", COLORS["bg_elevated"])
    root.option_add("*TCombobox*Listbox.foreground", COLORS["text_primary"])
    root.option_add("*TCombobox*Listbox.selectBackground", COLORS["accent_primary"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
    root.option_add("*TCombobox*Listbox.font", fonts["body"])

    # Global ttk defaults
    style.configure(
        ".",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
        bordercolor=COLORS["border_subtle"],
        darkcolor=COLORS["bg_canvas"],
        lightcolor=COLORS["bg_elevated"],
        troughcolor=COLORS["bg_canvas"],
        focuscolor=COLORS["accent_primary"],
        selectbackground=COLORS["accent_primary"],
        selectforeground="#FFFFFF",
    )

    # Surfaces and frames
    style.configure("App.TFrame", background=COLORS["bg_canvas"])
    style.configure("Surface.TFrame", background=COLORS["bg_surface"])
    style.configure("Elevated.TFrame", background=COLORS["bg_elevated"])
    style.configure(
        "Card.TFrame",
        background=COLORS["bg_elevated"],
        bordercolor=COLORS["border_subtle"],
        borderwidth=1,
        relief="solid",
    )
    style.configure("Toolbar.TFrame", background=COLORS["bg_surface"])

    # Buttons
    style.configure(
        "TButton",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["bg_elevated"],
        darkcolor=COLORS["bg_elevated"],
        focuscolor=COLORS["accent_primary"],
        relief="solid",
        borderwidth=1,
        padding=(10, 6),
    )
    style.map(
        "TButton",
        background=[
            ("disabled", COLORS["bg_surface"]),
            ("pressed", COLORS["bg_hover"]),
            ("active", COLORS["bg_hover"]),
        ],
        foreground=[
            ("disabled", COLORS["text_muted"]),
            ("active", COLORS["text_primary"]),
        ],
        bordercolor=[
            ("disabled", COLORS["border_subtle"]),
            ("active", COLORS["accent_primary"]),
        ],
    )

    style.configure(
        "Primary.TButton",
        background=COLORS["accent_primary"],
        foreground="#FFFFFF",
        font=fonts["body_bold"],
        bordercolor=COLORS["accent_primary"],
        lightcolor=COLORS["accent_primary"],
        darkcolor=COLORS["accent_hover"],
        focuscolor=COLORS["text_primary"],
        relief="flat",
        borderwidth=1,
        padding=(14, 7),
    )
    style.map(
        "Primary.TButton",
        background=[
            ("disabled", COLORS["bg_elevated"]),
            ("pressed", COLORS["accent_hover"]),
            ("active", COLORS["accent_hover"]),
        ],
        foreground=[("disabled", COLORS["text_muted"]), ("active", "#FFFFFF")],
        bordercolor=[
            ("disabled", COLORS["border_subtle"]),
            ("active", COLORS["accent_hover"]),
        ],
    )

    style.configure(
        "Secondary.TButton",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["bg_elevated"],
        darkcolor=COLORS["bg_elevated"],
        focuscolor=COLORS["accent_primary"],
        relief="solid",
        borderwidth=1,
        padding=(12, 6),
    )
    style.map(
        "Secondary.TButton",
        background=[
            ("disabled", COLORS["bg_surface"]),
            ("pressed", COLORS["bg_hover"]),
            ("active", COLORS["bg_hover"]),
        ],
        foreground=[("disabled", COLORS["text_muted"])],
        bordercolor=[
            ("disabled", COLORS["border_subtle"]),
            ("active", COLORS["accent_primary"]),
        ],
    )

    style.configure(
        "Ghost.TButton",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_secondary"],
        font=fonts["body"],
        borderwidth=0,
        relief="flat",
        padding=(8, 5),
    )
    style.map(
        "Ghost.TButton",
        background=[
            ("disabled", COLORS["bg_surface"]),
            ("pressed", COLORS["bg_hover"]),
            ("active", COLORS["bg_hover"]),
        ],
        foreground=[
            ("disabled", COLORS["text_muted"]),
            ("active", COLORS["text_primary"]),
        ],
    )

    style.configure(
        "Tool.TButton",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
        anchor="w",
        borderwidth=0,
        relief="flat",
        padding=(10, 6),
    )
    style.map(
        "Tool.TButton",
        background=[
            ("disabled", COLORS["bg_surface"]),
            ("pressed", COLORS["bg_elevated"]),
            ("active", COLORS["bg_hover"]),
        ],
        foreground=[
            ("disabled", COLORS["text_muted"]),
            ("active", COLORS["text_primary"]),
        ],
    )

    style.configure(
        "Category.TButton",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_secondary"],
        font=fonts["section"],
        anchor="w",
        borderwidth=0,
        relief="flat",
        padding=(6, 5),
    )
    style.map(
        "Category.TButton",
        background=[
            ("pressed", COLORS["bg_elevated"]),
            ("active", COLORS["bg_elevated"]),
        ],
        foreground=[("active", COLORS["text_primary"])],
    )

    # Labels
    style.configure(
        "Title.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["title"],
    )
    style.configure(
        "Section.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["section"],
    )
    style.configure(
        "Body.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
    )
    style.configure(
        "Muted.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_secondary"],
        font=fonts["body"],
    )
    style.configure(
        "Caption.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_muted"],
        font=fonts["caption"],
    )
    style.configure(
        "Mono.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        font=fonts["mono"],
    )
    style.configure(
        "Kpi.TLabel",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        font=fonts["kpi"],
    )
    style.configure(
        "Error.TLabel",
        background=COLORS["bg_surface"],
        foreground=COLORS["danger"],
        font=fonts["body_bold"],
    )
    # Companion elevated-surface label styles for cards.
    style.configure(
        "CardTitle.TLabel",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        font=fonts["body_bold"],
    )
    style.configure(
        "CardBody.TLabel",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        font=fonts["body"],
    )
    style.configure(
        "CardCaption.TLabel",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_secondary"],
        font=fonts["caption"],
    )

    # Form inputs
    style.configure(
        "Dark.TEntry",
        fieldbackground=COLORS["bg_elevated"],
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        insertcolor=COLORS["text_primary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["border_subtle"],
        darkcolor=COLORS["border_subtle"],
        padding=(6, 5),
    )
    style.map(
        "Dark.TEntry",
        fieldbackground=[("disabled", COLORS["bg_surface"])],
        foreground=[("disabled", COLORS["text_muted"])],
        bordercolor=[("focus", COLORS["accent_primary"])],
        lightcolor=[("focus", COLORS["accent_primary"])],
        darkcolor=[("focus", COLORS["accent_primary"])],
    )

    style.configure(
        "Dark.TCombobox",
        fieldbackground=COLORS["bg_elevated"],
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        arrowcolor=COLORS["text_secondary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["border_subtle"],
        darkcolor=COLORS["border_subtle"],
        selectbackground=COLORS["accent_primary"],
        selectforeground="#FFFFFF",
        padding=(6, 5),
    )
    style.map(
        "Dark.TCombobox",
        fieldbackground=[
            ("disabled", COLORS["bg_surface"]),
            ("readonly", COLORS["bg_elevated"]),
        ],
        background=[
            ("disabled", COLORS["bg_surface"]),
            ("active", COLORS["bg_hover"]),
            ("readonly", COLORS["bg_elevated"]),
        ],
        foreground=[
            ("disabled", COLORS["text_muted"]),
            ("readonly", COLORS["text_primary"]),
        ],
        arrowcolor=[
            ("disabled", COLORS["text_muted"]),
            ("active", COLORS["text_primary"]),
        ],
        selectbackground=[
            ("disabled", COLORS["bg_surface"]),
            ("readonly", COLORS["accent_primary"]),
            ("focus", COLORS["accent_primary"]),
        ],
        selectforeground=[
            ("disabled", COLORS["text_muted"]),
            ("readonly", "#FFFFFF"),
            ("focus", "#FFFFFF"),
        ],
        bordercolor=[("focus", COLORS["accent_primary"])],
    )

    style.configure(
        "Dark.TSpinbox",
        fieldbackground=COLORS["bg_elevated"],
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_primary"],
        arrowcolor=COLORS["text_secondary"],
        insertcolor=COLORS["text_primary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["border_subtle"],
        darkcolor=COLORS["border_subtle"],
        padding=(6, 4),
    )
    style.map(
        "Dark.TSpinbox",
        fieldbackground=[("disabled", COLORS["bg_surface"])],
        foreground=[("disabled", COLORS["text_muted"])],
        arrowcolor=[("disabled", COLORS["text_muted"])],
        bordercolor=[("focus", COLORS["accent_primary"])],
    )

    style.configure(
        "Dark.TCheckbutton",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        indicatorbackground=COLORS["bg_elevated"],
        indicatorforeground="#FFFFFF",
        upperbordercolor=COLORS["border_subtle"],
        lowerbordercolor=COLORS["border_subtle"],
        font=fonts["body"],
        padding=(2, 4),
    )
    style.map(
        "Dark.TCheckbutton",
        background=[("active", COLORS["bg_surface"])],
        foreground=[("disabled", COLORS["text_muted"])],
        indicatorbackground=[
            ("disabled", COLORS["bg_surface"]),
            ("selected", COLORS["accent_primary"]),
            ("active", COLORS["bg_hover"]),
        ],
    )

    style.configure(
        "Dark.TRadiobutton",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        indicatorbackground=COLORS["bg_elevated"],
        indicatorforeground="#FFFFFF",
        upperbordercolor=COLORS["border_subtle"],
        lowerbordercolor=COLORS["border_subtle"],
        font=fonts["body"],
        padding=(2, 4),
    )
    style.map(
        "Dark.TRadiobutton",
        background=[("active", COLORS["bg_surface"])],
        foreground=[("disabled", COLORS["text_muted"])],
        indicatorbackground=[
            ("disabled", COLORS["bg_surface"]),
            ("selected", COLORS["accent_primary"]),
            ("active", COLORS["bg_hover"]),
        ],
    )

    # Data views and navigation
    style.configure(
        "Dark.Treeview",
        background=COLORS["bg_surface"],
        fieldbackground=COLORS["bg_surface"],
        foreground=COLORS["text_primary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["border_subtle"],
        darkcolor=COLORS["border_subtle"],
        font=fonts["body"],
        rowheight=26,
    )
    style.map(
        "Dark.Treeview",
        background=[("selected", COLORS["accent_primary"])],
        foreground=[("selected", "#FFFFFF")],
    )
    style.configure(
        "Dark.Treeview.Heading",
        background=COLORS["bg_elevated"],
        foreground=COLORS["text_secondary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["bg_elevated"],
        darkcolor=COLORS["border_subtle"],
        font=fonts["body_bold"],
        relief="flat",
        padding=(8, 6),
    )
    style.map(
        "Dark.Treeview.Heading",
        background=[("active", COLORS["bg_hover"])],
        foreground=[("active", COLORS["text_primary"])],
    )

    style.configure(
        "Dark.TNotebook",
        background=COLORS["bg_canvas"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["border_subtle"],
        darkcolor=COLORS["bg_canvas"],
        tabmargins=(2, 4, 2, 0),
    )
    style.configure(
        "Dark.TNotebook.Tab",
        background=COLORS["bg_surface"],
        foreground=COLORS["text_secondary"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["bg_surface"],
        darkcolor=COLORS["bg_canvas"],
        font=fonts["body_bold"],
        padding=(14, 7),
    )
    style.map(
        "Dark.TNotebook.Tab",
        background=[
            ("selected", COLORS["bg_elevated"]),
            ("active", COLORS["bg_hover"]),
        ],
        foreground=[
            ("selected", COLORS["text_primary"]),
            ("active", COLORS["text_primary"]),
        ],
    )

    style.configure(
        "Dark.TPanedwindow",
        background=COLORS["bg_canvas"],
        sashrelief="flat",
    )

    for orientation in ("Vertical", "Horizontal"):
        style_name = f"Dark.{orientation}.TScrollbar"
        style.configure(
            style_name,
            background=COLORS["bg_elevated"],
            troughcolor=COLORS["bg_canvas"],
            bordercolor=COLORS["bg_canvas"],
            lightcolor=COLORS["bg_elevated"],
            darkcolor=COLORS["bg_elevated"],
            arrowcolor=COLORS["text_secondary"],
            gripcount=0,
        )
        style.map(
            style_name,
            background=[
                ("pressed", COLORS["accent_primary"]),
                ("active", COLORS["bg_hover"]),
            ],
            arrowcolor=[("active", COLORS["text_primary"])],
        )

    style.configure(
        "Dark.Horizontal.TProgressbar",
        background=COLORS["accent_primary"],
        troughcolor=COLORS["bg_elevated"],
        bordercolor=COLORS["border_subtle"],
        lightcolor=COLORS["accent_primary"],
        darkcolor=COLORS["accent_primary"],
        thickness=6,
    )

    style.configure("Dark.TSeparator", background=COLORS["border_subtle"])

    return {"colors": dict(COLORS), "fonts": fonts, "style": style}


def _iter_axes(figure: Any, axes: Any) -> list[Any]:
    """Flatten a single Axes, sequence/ndarray of Axes, or figure.get_axes()."""
    if axes is None:
        return list(figure.get_axes())
    if hasattr(axes, "set_facecolor"):
        return [axes]

    flattened: list[Any] = []

    def _collect(item: Any) -> None:
        if hasattr(item, "set_facecolor"):
            flattened.append(item)
            return
        if hasattr(item, "flat"):
            for sub in item.flat:
                _collect(sub)
            return
        try:
            iterator = iter(item)
        except TypeError:
            return
        for sub in iterator:
            _collect(sub)

    _collect(axes)
    return flattened


def style_matplotlib_figure(figure: Any, axes: Any = None) -> None:
    """Apply Precision Forensic Darkroom colors to a Matplotlib Figure and Axes."""
    figure.patch.set_facecolor(COLORS["bg_canvas"])
    figure.patch.set_edgecolor(COLORS["bg_canvas"])

    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        suptitle.set_color(COLORS["text_primary"])

    for ax in _iter_axes(figure, axes):
        ax.set_facecolor(COLORS["bg_surface"])
        ax.title.set_color(COLORS["text_primary"])
        ax.xaxis.label.set_color(COLORS["text_primary"])
        ax.yaxis.label.set_color(COLORS["text_primary"])
        ax.tick_params(
            axis="both",
            which="both",
            colors=COLORS["text_primary"],
            grid_color=COLORS["border_subtle"],
            grid_alpha=0.6,
        )
        for spine in ax.spines.values():
            spine.set_color(COLORS["border_subtle"])
        for gridline in ax.get_xgridlines() + ax.get_ygridlines():
            gridline.set_color(COLORS["border_subtle"])

        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor(COLORS["bg_elevated"])
            frame.set_edgecolor(COLORS["border_subtle"])
            for text in legend.get_texts():
                text.set_color(COLORS["text_primary"])
