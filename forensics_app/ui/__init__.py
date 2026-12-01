"""Tkinter user-interface components for the Precision Forensic Darkroom."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AnalysisView": (".analysis_view", "AnalysisView"),
    "COLORS": (".theme", "COLORS"),
    "FieldSpec": (".dialogs", "FieldSpec"),
    "HoverTooltip": (".tooltips", "HoverTooltip"),
    "ImageView": (".image_view", "ImageView"),
    "Inspector": (".inspector", "Inspector"),
    "MainWindow": (".main_window", "MainWindow"),
    "PassportViewer": (".passport_viewer", "PassportViewer"),
    "TaskRunner": (".task_runner", "TaskRunner"),
    "ToolFormDialog": (".dialogs", "ToolFormDialog"),
    "ToolSidebar": (".tool_sidebar", "ToolSidebar"),
    "apply_theme": (".theme", "apply_theme"),
    "attach_tooltip": (".tooltips", "attach_tooltip"),
    "get_fonts": (".theme", "get_fonts"),
    "scroll_units_from_delta": (".tool_sidebar", "scroll_units_from_delta"),
    "shortcut_spec": (".main_window", "shortcut_spec"),
    "show_passport_window": (".passport_viewer", "show_passport_window"),
    "sort_scores": (".inspector", "sort_scores"),
    "style_matplotlib_figure": (".theme", "style_matplotlib_figure"),
    "validate_field_values": (".dialogs", "validate_field_values"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
