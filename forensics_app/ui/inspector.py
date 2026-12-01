"""Tabbed forensic inspector panel: Results, History, and Evidence Info."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ToolResult
from .passport_viewer import show_passport_window
from .theme import COLORS, get_fonts
from .tool_sidebar import scroll_units_from_delta


def sort_scores(scores: dict[str, float] | None) -> list[tuple[str, float, float, str]]:
    """Return finite ``scores`` sorted descending as ``(label, raw, fraction, display)``.

    Values in ``[0, 1]`` are formatted as percentages (``0.85 -> 85.0%``).
    Values in ``(1, 100]`` with non-negative minimum are formatted as percentages
    out of 100; otherwise bar widths are normalized against the maximum value.
    """
    if not scores:
        return []

    cleaned: list[tuple[str, float]] = []
    for label, raw in scores.items():
        if isinstance(raw, bool):
            continue
        try:
            numeric = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            cleaned.append((str(label), numeric))

    if not cleaned:
        return []

    cleaned.sort(key=lambda item: (-item[1], item[0]))
    values = [val for _label, val in cleaned]
    min_val = min(values)
    max_val = max(values)

    result: list[tuple[str, float, float, str]] = []
    if min_val >= 0.0 and max_val <= 1.0:
        for label, val in cleaned:
            frac = min(1.0, max(0.0, val))
            result.append((label, val, frac, f"{val * 100.0:.1f}%"))
    elif min_val >= 0.0 and max_val <= 100.0:
        for label, val in cleaned:
            frac = min(1.0, max(0.0, val / 100.0))
            result.append((label, val, frac, f"{val:.1f}%"))
    else:
        denom = max_val if max_val > 0.0 else 1.0
        for label, val in cleaned:
            frac = min(1.0, max(0.0, val / denom))
            result.append((label, val, frac, f"{val:.3f}"))
    return result


def _format_file_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


class Inspector(ttk.Frame):
    """Right-hand tabbed inspector displaying Results, History, and Evidence Info."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_history_jump: Callable[[int], None] | None = None,
        on_view_passport: Callable[[str, dict[str, Any]], None] | None = None,
        width: int = 320,
    ) -> None:
        super().__init__(parent, style="Surface.TFrame", width=width)
        self.pack_propagate(False)

        self._on_history_jump = on_history_jump
        self._on_view_passport = on_view_passport
        self._fonts = get_fonts(self)

        self._current_result: ToolResult | None = None
        self._current_tool_title: str = ""
        self._current_details: dict[str, Any] = {}
        self._history_entries: tuple[tuple[int, str, bool], ...] = ()
        self._history_widgets: list[tk.Widget] = []

        self.evidence_vars: dict[str, tk.StringVar] = {
            "filename": tk.StringVar(self, value="—"),
            "full_path": tk.StringVar(self, value="—"),
            "original_size": tk.StringVar(self, value="—"),
            "current_size": tk.StringVar(self, value="—"),
            "color_mode": tk.StringVar(self, value="—"),
            "modified": tk.StringVar(self, value="No image loaded"),
            "active_state": tk.StringVar(self, value="—"),
            "file_size": tk.StringVar(self, value="—"),
        }

        self._build_ui()

    @property
    def current_result(self) -> ToolResult | None:
        return self._current_result

    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self, style="Dark.TNotebook")
        self.notebook.pack(fill="both", expand=True)

        self.results_tab = ttk.Frame(self.notebook, style="Surface.TFrame")
        self.history_tab = ttk.Frame(self.notebook, style="Surface.TFrame")
        self.evidence_tab = ttk.Frame(self.notebook, style="Surface.TFrame")

        self.notebook.add(self.results_tab, text="Results")
        self.notebook.add(self.history_tab, text="History")
        self.notebook.add(self.evidence_tab, text="Evidence Info")

        self._build_results_tab()
        self._build_history_tab()
        self._build_evidence_tab()

    # ------------------------------------------------------------------
    # Results tab
    # ------------------------------------------------------------------
    def _build_results_tab(self) -> None:
        header = ttk.Frame(self.results_tab, style="Surface.TFrame", padding=(10, 10, 10, 6))
        header.pack(fill="x")

        self._result_title_var = tk.StringVar(self, value="Inspection Results")
        ttk.Label(header, textvariable=self._result_title_var, style="Section.TLabel").pack(
            side="left", anchor="w"
        )

        self.passport_button = ttk.Button(
            self.results_tab,
            text="View Model Passport",
            style="Secondary.TButton",
            command=self._open_passport,
        )
        # Packed dynamically only when result.passport is present.

        # Highlights KPI cards container (packed dynamically when highlights exist)
        self.highlights_frame = ttk.Frame(
            self.results_tab, style="Surface.TFrame", padding=(10, 4, 10, 6)
        )

        # Probability bars container (packed dynamically when scores exist)
        self.scores_frame = ttk.Frame(
            self.results_tab, style="Surface.TFrame", padding=(10, 2, 10, 8)
        )

        # Details key/value table
        self._table_frame = ttk.Frame(
            self.results_tab, style="Surface.TFrame", padding=(10, 4, 10, 10)
        )
        self._table_frame.pack(fill="both", expand=True)
        self._table_frame.columnconfigure(0, weight=1)
        self._table_frame.rowconfigure(0, weight=1)

        self.results_tree = ttk.Treeview(
            self._table_frame,
            columns=("value",),
            show="tree headings",
            style="Dark.Treeview",
            selectmode="browse",
        )
        self.results_tree.heading("#0", text="Property", anchor="w")
        self.results_tree.heading("value", text="Value", anchor="w")
        self.results_tree.column("#0", width=115, minwidth=70, stretch=True)
        self.results_tree.column("value", width=155, minwidth=80, stretch=True)

        tree_scroll = ttk.Scrollbar(
            self._table_frame,
            orient="vertical",
            command=self.results_tree.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.results_tree.configure(yscrollcommand=tree_scroll.set)
        self.results_tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll.grid(row=0, column=1, sticky="ns")

        # Context menu for the Treeview
        self.context_menu = tk.Menu(
            self.results_tree,
            tearoff=False,
            background=COLORS["bg_elevated"],
            foreground=COLORS["text_primary"],
            activebackground=COLORS["accent_primary"],
            activeforeground="#FFFFFF",
            borderwidth=1,
        )
        self.context_menu.add_command(label="Copy Value", command=self.copy_selected_value)
        self.context_menu.add_command(label="Copy Key: Value", command=self.copy_selected_pair)
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Export JSON…", command=self.export_results_json)

        self.results_tree.bind("<Button-3>", self._show_context_menu)
        self.results_tree.bind("<Button-2>", self._show_context_menu)
        self.results_tree.bind("<Control-Button-1>", self._show_context_menu)

    def _show_context_menu(self, event: tk.Event) -> None:
        row_id = self.results_tree.identify_row(event.y)
        if row_id:
            self.results_tree.selection_set(row_id)
            self.results_tree.focus(row_id)
        has_selection = bool(self.results_tree.selection())
        has_data = bool(
            self._current_details
            or (self._current_result and (self._current_result.highlights or self._current_result.scores))
        )
        self.context_menu.entryconfigure("Copy Value", state="normal" if has_selection else "disabled")
        self.context_menu.entryconfigure(
            "Copy Key: Value", state="normal" if has_selection else "disabled"
        )
        self.context_menu.entryconfigure("Export JSON…", state="normal" if has_data else "disabled")
        try:
            self.context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()

    def _selected_key_value(self) -> tuple[str, str] | None:
        selection = self.results_tree.selection()
        if not selection:
            return None
        item_id = selection[0]
        key = str(self.results_tree.item(item_id, "text"))
        values = self.results_tree.item(item_id, "values")
        val = str(values[0]) if values else ""
        return key, val

    def _copy_to_clipboard(self, text: str) -> bool:
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
            return True
        except tk.TclError:
            return False

    def copy_selected_value(self) -> str | None:
        """Copy the selected Treeview row's value to the clipboard."""
        pair = self._selected_key_value()
        if pair is None:
            return None
        _, val = pair
        self._copy_to_clipboard(val)
        return val

    def copy_selected_pair(self) -> str | None:
        """Copy the selected Treeview row as ``Key: Value`` to the clipboard."""
        pair = self._selected_key_value()
        if pair is None:
            return None
        key, val = pair
        formatted = f"{key}: {val}"
        self._copy_to_clipboard(formatted)
        return formatted

    def export_payload(self) -> dict[str, Any]:
        """Build a JSON-serializable dict for the currently displayed results."""
        payload: dict[str, Any] = {
            "tool": self._current_tool_title or "Inspection Results",
            "details": {str(k): str(v) for k, v in self._current_details.items()},
        }
        if self._current_result is not None:
            payload["message"] = self._current_result.message
            if self._current_result.highlights:
                payload["highlights"] = dict(self._current_result.highlights)
            if self._current_result.scores:
                payload["scores"] = {
                    label: raw for label, raw, _frac, _disp in sort_scores(self._current_result.scores)
                }
        return payload

    def export_results_json(self, path: str | Path | None = None) -> Path | None:
        """Export current results to a JSON file, prompting if *path* is omitted."""
        if path is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Export Results as JSON",
                defaultextension=".json",
                initialfile="forensics_results.json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = Path(chosen)
        else:
            target = Path(path)

        try:
            target.write_text(
                json.dumps(self.export_payload(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self)
            return None
        return target

    def _open_passport(self) -> None:
        if self._current_result is None or not self._current_result.passport:
            return
        passport = self._current_result.passport
        name = self._current_result.passport_name or self._current_tool_title or "Model Passport"
        if self._on_view_passport is not None:
            self._on_view_passport(name, passport)
            return
        show_passport_window(self.winfo_toplevel(), name, passport)

    def _render_highlights(self, highlights: dict[str, str]) -> None:
        for child in self.highlights_frame.winfo_children():
            child.destroy()

        if not highlights:
            if self.highlights_frame.winfo_manager():
                self.highlights_frame.pack_forget()
            return

        if not self.highlights_frame.winfo_manager():
            self.highlights_frame.pack(fill="x", before=self._table_frame)

        items = list(highlights.items())
        cols = 2 if len(items) > 1 else 1
        for col in range(cols):
            self.highlights_frame.columnconfigure(col, weight=1, uniform="kpi")

        for idx, (label, value) in enumerate(items):
            row_i, col_i = divmod(idx, cols)
            card = ttk.Frame(self.highlights_frame, style="Card.TFrame", padding=(10, 8))
            card.grid(
                row=row_i,
                column=col_i,
                sticky="nsew",
                padx=(0 if col_i == 0 else 6, 0),
                pady=(0 if row_i == 0 else 6, 0),
            )
            ttk.Label(card, text=str(label).upper(), style="CardCaption.TLabel").pack(anchor="w")
            val_text = str(value)
            val_style = "Kpi.TLabel" if len(val_text) <= 10 else "CardTitle.TLabel"
            ttk.Label(
                card,
                text=val_text,
                style=val_style,
                wraplength=120 if cols == 2 else 250,
                justify="left",
            ).pack(anchor="w", pady=(3, 0))

    def _render_scores(self, scores: dict[str, float] | None) -> None:
        for child in self.scores_frame.winfo_children():
            child.destroy()

        sorted_items = sort_scores(scores)
        if not sorted_items:
            if self.scores_frame.winfo_manager():
                self.scores_frame.pack_forget()
            return

        if not self.scores_frame.winfo_manager():
            self.scores_frame.pack(fill="x", before=self._table_frame)

        card = ttk.Frame(self.scores_frame, style="Card.TFrame", padding=(10, 8))
        card.pack(fill="x")
        ttk.Label(card, text="SCORES", style="CardCaption.TLabel").pack(anchor="w", pady=(0, 6))

        for idx, (label, _raw, frac, formatted) in enumerate(sorted_items):
            item_frame = tk.Frame(card, background=COLORS["bg_elevated"])
            item_frame.pack(fill="x", pady=(0 if idx == 0 else 5, 0))

            top_row = tk.Frame(item_frame, background=COLORS["bg_elevated"])
            top_row.pack(fill="x")

            tk.Label(
                top_row,
                text=label,
                background=COLORS["bg_elevated"],
                foreground=COLORS["text_primary"] if idx == 0 else COLORS["text_secondary"],
                font=self._fonts["body_bold"] if idx == 0 else self._fonts["caption"],
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

            tk.Label(
                top_row,
                text=formatted,
                background=COLORS["bg_elevated"],
                foreground=COLORS["text_primary"] if idx == 0 else COLORS["text_secondary"],
                font=self._fonts["mono"],
                anchor="e",
            ).pack(side="right", padx=(6, 0))

            bar_canvas = tk.Canvas(
                item_frame,
                height=6,
                background=COLORS["bg_canvas"],
                borderwidth=0,
                highlightthickness=0,
            )
            bar_canvas.pack(fill="x", pady=(2, 0))
            fill_color = COLORS["accent_primary"] if idx == 0 else COLORS["info"]
            rect_id = bar_canvas.create_rectangle(0, 0, 0, 6, fill=fill_color, outline="")

            def _resize_bar(
                event: tk.Event,
                c: tk.Canvas = bar_canvas,
                rid: int = rect_id,
                fraction: float = frac,
            ) -> None:
                bar_w = max(0.0, float(event.width) * fraction)
                c.coords(rid, 0, 0, bar_w, 6)

            bar_canvas.bind("<Configure>", _resize_bar)

    def _populate_tree(self, details: dict[str, Any]) -> None:
        self._current_details = dict(details)
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        for key, value in details.items():
            self.results_tree.insert("", "end", text=str(key), values=(str(value),))

    def show_result(self, result: ToolResult | None, *, tool_title: str = "") -> None:
        """Display a rich :class:`ToolResult` (highlights, scores, details, passport)."""
        self._current_result = result
        self._current_tool_title = tool_title

        if result is None:
            self.clear_results()
            return

        self._result_title_var.set(tool_title or "Tool Result")

        # Unpack dynamic result sections first so vertical order is always deterministic.
        for widget in (self.highlights_frame, self.scores_frame, self.passport_button):
            if widget.winfo_manager():
                widget.pack_forget()

        self._render_highlights(result.highlights)
        self._render_scores(result.scores)

        if result.passport:
            self.passport_button.pack(
                fill="x", padx=10, pady=(0, 6), before=self._table_frame
            )

        self._populate_tree(result.details)

    def show_details(self, details: dict[str, Any], *, heading: str = "Inspection Results") -> None:
        """Display simple key/value details without highlights, scores, or passport."""
        self._current_result = None
        self._current_tool_title = heading
        self._result_title_var.set(heading)
        if self.passport_button.winfo_manager():
            self.passport_button.pack_forget()
        self._render_highlights({})
        self._render_scores(None)
        self._populate_tree(details)

    def clear_results(self) -> None:
        """Reset the Results tab to an empty state."""
        self.show_details({}, heading="Inspection Results")

    # ------------------------------------------------------------------
    # History tab
    # ------------------------------------------------------------------
    def _build_history_tab(self) -> None:
        header = ttk.Frame(self.history_tab, style="Surface.TFrame", padding=(10, 10, 10, 6))
        header.pack(fill="x")
        ttk.Label(header, text="Edit History", style="Section.TLabel").pack(side="left")
        self._history_count_var = tk.StringVar(self, value="0 states")
        ttk.Label(header, textvariable=self._history_count_var, style="Caption.TLabel").pack(
            side="right"
        )

        ttk.Separator(self.history_tab, orient="horizontal", style="Dark.TSeparator").pack(fill="x")

        body = ttk.Frame(self.history_tab, style="Surface.TFrame")
        body.pack(fill="both", expand=True)

        self._history_canvas = tk.Canvas(
            body,
            background=COLORS["bg_surface"],
            borderwidth=0,
            highlightthickness=0,
        )
        hist_scroll = ttk.Scrollbar(
            body,
            orient="vertical",
            command=self._history_canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self._history_content = tk.Frame(self._history_canvas, background=COLORS["bg_surface"])
        self._history_window = self._history_canvas.create_window(
            (0, 0), window=self._history_content, anchor="nw"
        )
        self._history_content.bind(
            "<Configure>",
            lambda _e: self._history_canvas.configure(
                scrollregion=self._history_canvas.bbox("all")
            ),
        )
        self._history_canvas.bind(
            "<Configure>",
            lambda e: self._history_canvas.itemconfigure(self._history_window, width=e.width),
        )
        self._history_canvas.configure(yscrollcommand=hist_scroll.set)

        hist_scroll.pack(side="right", fill="y")
        self._history_canvas.pack(side="left", fill="both", expand=True)
        self._bind_history_scroll(self._history_canvas)
        self._bind_history_scroll(self._history_content)

    def _bind_history_scroll(self, widget: tk.Misc) -> None:
        def _can_scroll() -> bool:
            try:
                first, last = self._history_canvas.yview()
                return not (first <= 0.0 and last >= 1.0)
            except tk.TclError:
                return False

        def _wheel(event: tk.Event) -> str | None:
            if not _can_scroll():
                return None
            units = scroll_units_from_delta(int(getattr(event, "delta", 0)))
            if units != 0:
                self._history_canvas.yview_scroll(units, "units")
            return "break"

        def _up(_event: tk.Event) -> str | None:
            if _can_scroll():
                self._history_canvas.yview_scroll(-1, "units")
            return "break"

        def _down(_event: tk.Event) -> str | None:
            if _can_scroll():
                self._history_canvas.yview_scroll(1, "units")
            return "break"

        widget.bind("<MouseWheel>", _wheel, add="+")
        widget.bind("<Button-4>", _up, add="+")
        widget.bind("<Button-5>", _down, add="+")

    def _render_history(self, document: ImageDocument) -> None:
        for child in self._history_content.winfo_children():
            child.destroy()
        self._history_widgets.clear()

        entries = document.history_entries()
        self._history_entries = entries
        count = len(entries)
        self._history_count_var.set(f"{count} state" if count == 1 else f"{count} states")

        if not entries:
            tk.Label(
                self._history_content,
                text="No edit history yet.\nOpen an image to track operations.",
                background=COLORS["bg_surface"],
                foreground=COLORS["text_muted"],
                font=self._fonts["body"],
                justify="center",
                pady=24,
            ).pack(fill="x", padx=12)
            return

        current_pos = next((idx for idx, _lbl, active in entries if active), len(entries) - 1)

        for idx, label, is_current in entries:
            is_future = idx > current_pos
            bg = COLORS["bg_elevated"] if is_current else COLORS["bg_surface"]
            fg = (
                COLORS["text_primary"]
                if not is_future
                else COLORS["text_muted"]
            )

            row = tk.Frame(
                self._history_content,
                background=bg,
                cursor="hand2",
                highlightthickness=1 if is_current else 0,
                highlightbackground=COLORS["accent_primary"] if is_current else COLORS["bg_surface"],
            )
            row.pack(fill="x", padx=8, pady=2)

            accent_bar = tk.Frame(
                row,
                width=3,
                background=COLORS["accent_primary"] if is_current else bg,
            )
            accent_bar.pack(side="left", fill="y")

            inner = tk.Frame(row, background=bg, padx=8, pady=6)
            inner.pack(side="left", fill="x", expand=True)

            marker = "●" if is_current else ("◌" if is_future else "○")
            marker_lbl = tk.Label(
                inner,
                text=marker,
                background=bg,
                foreground=COLORS["accent_primary"] if is_current else fg,
                font=self._fonts["body_bold"] if is_current else self._fonts["body"],
                cursor="hand2",
            )
            marker_lbl.pack(side="left", padx=(0, 6))

            text_lbl = tk.Label(
                inner,
                text=f"{idx}. {label}",
                background=bg,
                foreground=fg,
                font=self._fonts["body_bold"] if is_current else self._fonts["body"],
                anchor="w",
                cursor="hand2",
            )
            text_lbl.pack(side="left", fill="x", expand=True)

            if is_current:
                tag_lbl = tk.Label(
                    inner,
                    text="active",
                    background=COLORS["accent_primary"],
                    foreground="#FFFFFF",
                    font=self._fonts["caption"],
                    padx=5,
                    pady=1,
                )
                tag_lbl.pack(side="right", padx=(6, 0))
            else:
                tag_lbl = None

            def _jump(_event: tk.Event | None = None, target_idx: int = idx) -> None:
                if self._on_history_jump is not None:
                    self._on_history_jump(target_idx)

            def _enter(
                _event: tk.Event | None = None,
                r: tk.Frame = row,
                inn: tk.Frame = inner,
                m: tk.Label = marker_lbl,
                t: tk.Label = text_lbl,
                active: bool = is_current,
            ) -> None:
                if active:
                    return
                for w in (r, inn, m, t):
                    w.configure(background=COLORS["bg_hover"])

            def _leave(
                _event: tk.Event | None = None,
                r: tk.Frame = row,
                inn: tk.Frame = inner,
                m: tk.Label = marker_lbl,
                t: tk.Label = text_lbl,
                active: bool = is_current,
            ) -> None:
                if active:
                    return
                for w in (r, inn, m, t):
                    w.configure(background=COLORS["bg_surface"])

            clickable = [w for w in (row, accent_bar, inner, marker_lbl, text_lbl, tag_lbl) if w is not None]
            for w in clickable:
                w.bind("<Button-1>", _jump, add="+")
                w.bind("<Enter>", _enter, add="+")
                w.bind("<Leave>", _leave, add="+")
                self._bind_history_scroll(w)

            self._history_widgets.append(row)

    # ------------------------------------------------------------------
    # Evidence Info tab
    # ------------------------------------------------------------------
    def _build_evidence_tab(self) -> None:
        outer = ttk.Frame(self.evidence_tab, style="Surface.TFrame", padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Evidence Metadata", style="Section.TLabel").pack(
            anchor="w", pady=(0, 8)
        )

        # Modified status banner card
        status_card = ttk.Frame(outer, style="Card.TFrame", padding=(10, 8))
        status_card.pack(fill="x", pady=(0, 10))
        ttk.Label(status_card, text="DOCUMENT STATUS", style="CardCaption.TLabel").pack(anchor="w")
        self._modified_label = tk.Label(
            status_card,
            textvariable=self.evidence_vars["modified"],
            background=COLORS["bg_elevated"],
            foreground=COLORS["text_muted"],
            font=self._fonts["body_bold"],
            anchor="w",
        )
        self._modified_label.pack(anchor="w", pady=(3, 0))

        # Key metadata card
        meta_card = ttk.Frame(outer, style="Card.TFrame", padding=(10, 10))
        meta_card.pack(fill="x")
        meta_card.columnconfigure(1, weight=1)

        fields = (
            ("Filename", "filename", False),
            ("Full Path", "full_path", True),
            ("Original Size", "original_size", False),
            ("Current Size", "current_size", False),
            ("Color Mode", "color_mode", False),
            ("Active State", "active_state", False),
            ("File Size", "file_size", False),
        )
        for row_idx, (label, key, is_mono) in enumerate(fields):
            ttk.Label(meta_card, text=label, style="CardCaption.TLabel").grid(
                row=row_idx, column=0, sticky="nw", padx=(0, 10), pady=4
            )
            value_widget = tk.Label(
                meta_card,
                textvariable=self.evidence_vars[key],
                background=COLORS["bg_elevated"],
                foreground=COLORS["text_primary"],
                font=self._fonts["mono"] if is_mono else self._fonts["body"],
                justify="left",
                anchor="w",
                wraplength=175,
            )
            value_widget.grid(row=row_idx, column=1, sticky="ew", pady=4)

    def _update_evidence_info(self, document: ImageDocument) -> None:
        if not document.is_loaded or document.current is None:
            self.evidence_vars["filename"].set("—")
            self.evidence_vars["full_path"].set("—")
            self.evidence_vars["original_size"].set("—")
            self.evidence_vars["current_size"].set("—")
            self.evidence_vars["color_mode"].set("—")
            self.evidence_vars["active_state"].set("—")
            self.evidence_vars["file_size"].set("—")
            self.evidence_vars["modified"].set("No image loaded")
            self._modified_label.configure(foreground=COLORS["text_muted"])
            return

        path = document.path
        orig = document.original
        curr = document.current

        self.evidence_vars["filename"].set(path.name if path else "Unsaved image")
        self.evidence_vars["full_path"].set(str(path) if path else "—")
        self.evidence_vars["original_size"].set(
            f"{orig.width} × {orig.height} px" if orig is not None else "—"
        )
        self.evidence_vars["current_size"].set(f"{curr.width} × {curr.height} px")

        if orig is not None and orig.mode != curr.mode:
            mode_text = f"{curr.mode} (original: {orig.mode})"
        else:
            mode_text = curr.mode
        self.evidence_vars["color_mode"].set(mode_text)
        self.evidence_vars["active_state"].set(document.current_label)

        if path is not None and path.is_file():
            try:
                self.evidence_vars["file_size"].set(_format_file_size(path.stat().st_size))
            except OSError:
                self.evidence_vars["file_size"].set("—")
        else:
            self.evidence_vars["file_size"].set("—")

        if document.is_modified:
            self.evidence_vars["modified"].set("Modified (unsaved changes)")
            self._modified_label.configure(foreground=COLORS["warning"])
        else:
            self.evidence_vars["modified"].set("Unmodified")
            self._modified_label.configure(foreground=COLORS["success"])

    def update_document(self, document: ImageDocument) -> None:
        """Synchronize the History and Evidence Info tabs with *document*."""
        self._render_history(document)
        self._update_evidence_info(document)

    def select_tab(self, name: str) -> None:
        """Select a tab by name: ``'results'``, ``'history'``, or ``'evidence'``."""
        normalized = name.strip().casefold()
        mapping = {
            "results": self.results_tab,
            "history": self.history_tab,
            "evidence": self.evidence_tab,
            "evidence info": self.evidence_tab,
        }
        target = mapping.get(normalized)
        if target is not None:
            self.notebook.select(target)
