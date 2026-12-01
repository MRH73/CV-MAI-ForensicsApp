"""Collapsible, searchable darkroom tool sidebar organized by forensic domain."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import sys
import tkinter as tk
from tkinter import ttk
from typing import Callable

from forensics_app.tools import resolve_tool_domain
from forensics_app.tools.base import ForensicsTool
from forensics_app.tools.registry import ToolRegistry
from .theme import COLORS, get_fonts
from .tooltips import HoverTooltip, attach_tooltip

CAPABILITY_BADGE_COLORS: dict[str, str] = {
    "transform": COLORS["accent_primary"],
    "overlay": COLORS["info"],
    "artifact": COLORS["warning"],
    "analysis": COLORS["success"],
}


def scroll_units_from_delta(delta: int, platform: str | None = None) -> int:
    """Convert a Tk ``<MouseWheel>`` *delta* into vertical ``yview_scroll`` units."""
    if delta == 0:
        return 0
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        if abs(delta) < 120:
            return -int(delta)
        units = -int(delta / 120)
        return units if units != 0 else (-1 if delta > 0 else 1)
    units = -int(delta / 120)
    if units == 0:
        return -1 if delta > 0 else 1
    return units


@dataclass
class _ToolRowWidgets:
    tool: ForensicsTool
    row: tk.Frame
    title_label: tk.Label
    badge_label: tk.Label
    tooltips: list[HoverTooltip]
    enabled: bool = True


@dataclass
class _CategorySection:
    name: str
    container: tk.Frame
    header: tk.Frame
    chevron_label: tk.Label
    body: tk.Frame
    tools: tuple[ForensicsTool, ...]


class ToolSidebar(ttk.Frame):
    """Darkroom sidebar with live search, collapsible domain accordions, and capability badges."""

    def __init__(
        self,
        parent: tk.Misc,
        registry: ToolRegistry,
        *,
        on_select: Callable[[ForensicsTool], None],
        has_image: bool = False,
        width: int = 285,
    ) -> None:
        super().__init__(parent, style="Surface.TFrame", width=width)
        self.pack_propagate(False)

        self.registry = registry
        self._on_select = on_select
        self._has_image = bool(has_image)
        self._busy = False
        self._fonts = get_fonts(self)

        self._expanded: dict[str, bool] = {}
        self._sections: dict[str, _CategorySection] = {}
        self._tool_rows: dict[str, _ToolRowWidgets] = {}
        self._displayed_groups: tuple[tuple[str, tuple[ForensicsTool, ...]], ...] = ()

        self.search_var = tk.StringVar(self, value="")
        self._count_var = tk.StringVar(self, value="")

        self._build_ui()
        self.search_var.trace_add("write", self._on_search_changed)
        self._rebuild_list()

    def _build_ui(self) -> None:
        # Header bar
        header = ttk.Frame(self, style="Surface.TFrame", padding=(12, 10, 12, 6))
        header.pack(fill="x")

        ttk.Label(header, text="Forensic Tools", style="Section.TLabel").pack(side="left")

        shortcut_hint = "⌘K" if sys.platform == "darwin" else "Ctrl+K"
        ttk.Label(header, textvariable=self._count_var, style="Caption.TLabel").pack(side="right")
        ttk.Label(header, text=f"{shortcut_hint}  •  ", style="Caption.TLabel").pack(side="right")

        # Search row
        search_row = ttk.Frame(self, style="Surface.TFrame", padding=(12, 0, 12, 8))
        search_row.pack(fill="x")
        search_row.columnconfigure(0, weight=1)

        self.search_entry = ttk.Entry(
            search_row,
            textvariable=self.search_var,
            style="Dark.TEntry",
        )
        self.search_entry.grid(row=0, column=0, sticky="ew")
        self.search_entry.bind("<Escape>", self._on_search_escape)
        attach_tooltip(
            self.search_entry,
            f"Filter tools by name, category, or keyword ({shortcut_hint})",
            delay_ms=450,
        )

        self.clear_button = ttk.Button(
            search_row,
            text="✕",
            width=3,
            style="Ghost.TButton",
            command=self.clear_search,
            state="disabled",
        )
        self.clear_button.grid(row=0, column=1, padx=(6, 0))
        attach_tooltip(self.clear_button, "Clear search filter", delay_ms=300)

        ttk.Separator(self, orient="horizontal", style="Dark.TSeparator").pack(fill="x")

        # Scrollable list body
        body_frame = ttk.Frame(self, style="Surface.TFrame")
        body_frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            body_frame,
            background=COLORS["bg_surface"],
            borderwidth=0,
            highlightthickness=0,
        )
        self.scrollbar = ttk.Scrollbar(
            body_frame,
            orient="vertical",
            command=self.canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self._content = tk.Frame(self.canvas, background=COLORS["bg_surface"])
        self._content_window = self.canvas.create_window((0, 0), window=self._content, anchor="nw")

        self._content.bind("<Configure>", self._on_content_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self._bind_scroll_events(self.canvas)
        self._bind_scroll_events(self._content)

    def _on_content_configure(self, _event: tk.Event | None = None) -> None:
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except tk.TclError:
            pass

    def _on_canvas_configure(self, event: tk.Event) -> None:
        try:
            self.canvas.itemconfigure(self._content_window, width=event.width)
        except tk.TclError:
            pass

    def _bind_scroll_events(self, widget: tk.Misc) -> None:
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")
        widget.bind("<Button-4>", self._on_scroll_up, add="+")
        widget.bind("<Button-5>", self._on_scroll_down, add="+")

    def _can_scroll(self) -> bool:
        try:
            first, last = self.canvas.yview()
            return not (first <= 0.0 and last >= 1.0)
        except tk.TclError:
            return False

    def _on_mousewheel(self, event: tk.Event) -> str | None:
        if not self._can_scroll():
            return None
        units = scroll_units_from_delta(int(getattr(event, "delta", 0)))
        if units != 0:
            self.canvas.yview_scroll(units, "units")
        return "break"

    def _on_scroll_up(self, _event: tk.Event) -> str | None:
        if self._can_scroll():
            self.canvas.yview_scroll(-1, "units")
        return "break"

    def _on_scroll_down(self, _event: tk.Event) -> str | None:
        if self._can_scroll():
            self.canvas.yview_scroll(1, "units")
        return "break"

    def _on_search_escape(self, _event: tk.Event) -> str | None:
        if self.search_var.get():
            self.clear_search()
            return "break"
        return None

    def _on_search_changed(self, *_args: object) -> None:
        has_text = bool(self.search_var.get().strip())
        self.clear_button.configure(state="normal" if has_text else "disabled")
        self._rebuild_list()

    def focus_search(self) -> None:
        """Focus the search box and select any existing query text."""
        try:
            self.search_entry.focus_set()
            self.search_entry.select_range(0, "end")
            self.search_entry.icursor("end")
        except tk.TclError:
            pass

    def clear_search(self) -> None:
        """Clear the live search query and restore all domains."""
        if self.search_var.get():
            self.search_var.set("")
        try:
            self.search_entry.focus_set()
        except tk.TclError:
            pass

    def set_search_query(self, query: str) -> None:
        """Programmatically set the sidebar search query."""
        self.search_var.set(query)

    def set_has_image(self, has_image: bool) -> None:
        """Update enabled/disabled visual states based on whether an image is loaded."""
        self._has_image = bool(has_image)
        self._refresh_row_states()

    def set_busy(self, busy: bool) -> None:
        """Enable or disable tool selection while a background task is running."""
        self._busy = bool(busy)
        self._refresh_row_states()

    def is_category_expanded(self, category: str) -> bool:
        """Return whether *category* is currently expanded."""
        if self.search_var.get().strip():
            return True
        return self._expanded.get(category, True)

    def set_category_expanded(self, category: str, expanded: bool) -> None:
        """Expand or collapse a domain accordion section."""
        self._expanded[category] = bool(expanded)
        section = self._sections.get(category)
        if section is None:
            return
        if expanded:
            section.chevron_label.configure(text="▾")
            if not section.body.winfo_manager():
                section.body.pack(fill="x", padx=4, pady=(2, 4))
        else:
            section.chevron_label.configure(text="▸")
            if section.body.winfo_manager():
                section.body.pack_forget()
        self._on_content_configure()

    def toggle_category(self, category: str) -> None:
        """Toggle the expanded/collapsed state of *category*."""
        current = self._expanded.get(category, True)
        self.set_category_expanded(category, not current)

    def displayed_categories(self) -> tuple[tuple[str, tuple[ForensicsTool, ...]], ...]:
        """Return the currently displayed ``(domain, tools)`` groups."""
        return self._displayed_groups

    def visible_tool_ids(self) -> tuple[str, ...]:
        """Return tool IDs currently matching the active search filter."""
        return tuple(
            tool.tool_id
            for _domain, tools in self._displayed_groups
            for tool in tools
        )

    def _filtered_groups(self, query: str) -> tuple[tuple[str, tuple[ForensicsTool, ...]], ...]:
        needle = query.strip().casefold()
        if not needle:
            matched: tuple[ForensicsTool, ...] = self.registry.all()
        else:
            registry_matches = {tool.tool_id for tool in self.registry.search(query)}
            matched = tuple(
                tool
                for tool in self.registry.all()
                if tool.tool_id in registry_matches
                or needle in resolve_tool_domain(tool.category).casefold()
            )

        grouped: OrderedDict[str, list[ForensicsTool]] = OrderedDict()
        for tool in matched:
            domain = resolve_tool_domain(tool.category)
            grouped.setdefault(domain, []).append(tool)
        return tuple((domain, tuple(tools)) for domain, tools in grouped.items())

    def _tooltip_text_for(self, tool: ForensicsTool, *, disabled_no_image: bool) -> str:
        base = tool.description.strip() or tool.title
        parts = [base]
        meta = f"Type: {tool.tool_kind}"
        if tool.is_heavy:
            meta += "  •  Background"
        parts.append(meta)
        if disabled_no_image:
            parts.append("Open an image to enable this tool.")
        return "\n".join(parts)

    def _rebuild_list(self) -> None:
        # Clean up existing tooltips before destroying children
        for row_state in self._tool_rows.values():
            for tip in row_state.tooltips:
                tip.hide()
        self._tool_rows.clear()
        self._sections.clear()

        for child in self._content.winfo_children():
            child.destroy()

        query = self.search_var.get()
        is_filtering = bool(query.strip())
        groups = self._filtered_groups(query)
        self._displayed_groups = groups

        total_tools = len(self.registry.all())
        visible_count = sum(len(tools) for _domain, tools in groups)
        if is_filtering:
            self._count_var.set(f"{visible_count}/{total_tools}")
        else:
            self._count_var.set(f"{total_tools} tools")

        if not groups:
            empty_frame = tk.Frame(self._content, background=COLORS["bg_surface"], padx=14, pady=24)
            empty_frame.pack(fill="x")
            tk.Label(
                empty_frame,
                text=f'No tools match "{query.strip()}".',
                background=COLORS["bg_surface"],
                foreground=COLORS["text_secondary"],
                font=self._fonts["body"],
                wraplength=230,
                justify="center",
            ).pack(pady=(0, 10))
            ttk.Button(
                empty_frame,
                text="Clear Search",
                style="Secondary.TButton",
                command=self.clear_search,
            ).pack()
            self._bind_scroll_events(empty_frame)
            self._on_content_configure()
            return

        for domain, tools in groups:
            self._expanded.setdefault(domain, True)
            expanded = True if is_filtering else self._expanded[domain]
            self._build_category_section(domain, tools, expanded=expanded)

        self._refresh_row_states()
        try:
            self.canvas.yview_moveto(0.0)
        except tk.TclError:
            pass
        self._on_content_configure()

    def _build_category_section(
        self,
        domain: str,
        tools: tuple[ForensicsTool, ...],
        *,
        expanded: bool,
    ) -> None:
        container = tk.Frame(self._content, background=COLORS["bg_surface"])
        container.pack(fill="x", padx=6, pady=(6, 0))
        self._bind_scroll_events(container)

        header = tk.Frame(
            container,
            background=COLORS["bg_elevated"],
            padx=8,
            pady=6,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=COLORS["border_subtle"],
        )
        header.pack(fill="x")

        chevron_label = tk.Label(
            header,
            text="▾" if expanded else "▸",
            background=COLORS["bg_elevated"],
            foreground=COLORS["text_secondary"],
            font=self._fonts["body_bold"],
            width=2,
            anchor="w",
            cursor="hand2",
        )
        chevron_label.pack(side="left")

        name_label = tk.Label(
            header,
            text=domain,
            background=COLORS["bg_elevated"],
            foreground=COLORS["text_primary"],
            font=self._fonts["body_bold"],
            anchor="w",
            cursor="hand2",
        )
        name_label.pack(side="left", fill="x", expand=True)

        count_badge = tk.Label(
            header,
            text=str(len(tools)),
            background=COLORS["bg_canvas"],
            foreground=COLORS["text_secondary"],
            font=self._fonts["caption"],
            padx=6,
            pady=1,
            cursor="hand2",
        )
        count_badge.pack(side="right", padx=(6, 0))

        def _toggle(_event: tk.Event | None = None, cat: str = domain) -> None:
            self.toggle_category(cat)

        def _header_enter(_event: tk.Event | None = None) -> None:
            for w in (header, chevron_label, name_label):
                w.configure(background=COLORS["bg_hover"])

        def _header_leave(_event: tk.Event | None = None) -> None:
            for w in (header, chevron_label, name_label):
                w.configure(background=COLORS["bg_elevated"])

        for w in (header, chevron_label, name_label, count_badge):
            w.bind("<Button-1>", _toggle, add="+")
            w.bind("<Enter>", _header_enter, add="+")
            w.bind("<Leave>", _header_leave, add="+")
            self._bind_scroll_events(w)

        body = tk.Frame(container, background=COLORS["bg_surface"])
        self._bind_scroll_events(body)
        if expanded:
            body.pack(fill="x", padx=4, pady=(2, 4))

        for tool in tools:
            self._build_tool_row(body, tool)

        self._sections[domain] = _CategorySection(
            name=domain,
            container=container,
            header=header,
            chevron_label=chevron_label,
            body=body,
            tools=tools,
        )

    def _build_tool_row(self, parent: tk.Frame, tool: ForensicsTool) -> None:
        row = tk.Frame(
            parent,
            background=COLORS["bg_surface"],
            padx=8,
            pady=5,
        )
        row.pack(fill="x", pady=1)

        title_label = tk.Label(
            row,
            text=tool.title,
            background=COLORS["bg_surface"],
            foreground=COLORS["text_primary"],
            font=self._fonts["body"],
            anchor="w",
            justify="left",
        )
        title_label.pack(side="left", fill="x", expand=True)

        kind = str(getattr(tool, "tool_kind", "transform"))
        badge_color = CAPABILITY_BADGE_COLORS.get(kind, COLORS["text_secondary"])
        badge_label = tk.Label(
            row,
            text=kind,
            background=COLORS["bg_elevated"],
            foreground=badge_color,
            font=self._fonts["caption"],
            padx=5,
            pady=1,
        )
        badge_label.pack(side="right", padx=(6, 0))

        disabled_no_image = bool(tool.requires_image and not self._has_image)
        tip_text = self._tooltip_text_for(tool, disabled_no_image=disabled_no_image)
        tooltips = [
            attach_tooltip(title_label, tip_text, delay_ms=350),
            attach_tooltip(badge_label, tip_text, delay_ms=350),
        ]

        row_state = _ToolRowWidgets(
            tool=tool,
            row=row,
            title_label=title_label,
            badge_label=badge_label,
            tooltips=tooltips,
        )
        self._tool_rows[tool.tool_id] = row_state

        def _on_click(_event: tk.Event | None = None, state: _ToolRowWidgets = row_state) -> None:
            if not state.enabled:
                return
            self._on_select(state.tool)

        def _on_enter(_event: tk.Event | None = None, state: _ToolRowWidgets = row_state) -> None:
            if not state.enabled:
                return
            state.row.configure(background=COLORS["bg_hover"])
            state.title_label.configure(background=COLORS["bg_hover"])

        def _on_leave(_event: tk.Event | None = None, state: _ToolRowWidgets = row_state) -> None:
            state.row.configure(background=COLORS["bg_surface"])
            state.title_label.configure(background=COLORS["bg_surface"])

        for widget in (row, title_label, badge_label):
            widget.bind("<Button-1>", _on_click, add="+")
            widget.bind("<Enter>", _on_enter, add="+")
            widget.bind("<Leave>", _on_leave, add="+")
            self._bind_scroll_events(widget)

    def _refresh_row_states(self) -> None:
        for row_state in self._tool_rows.values():
            tool = row_state.tool
            disabled_no_image = bool(tool.requires_image and not self._has_image)
            enabled = not self._busy and not disabled_no_image
            row_state.enabled = enabled

            kind = str(getattr(tool, "tool_kind", "transform"))
            badge_fg = (
                CAPABILITY_BADGE_COLORS.get(kind, COLORS["text_secondary"])
                if enabled
                else COLORS["text_muted"]
            )
            cursor = "hand2" if enabled else ""

            row_state.row.configure(background=COLORS["bg_surface"], cursor=cursor)
            row_state.title_label.configure(
                background=COLORS["bg_surface"],
                foreground=COLORS["text_primary"] if enabled else COLORS["text_muted"],
                cursor=cursor,
            )
            row_state.badge_label.configure(
                background=COLORS["bg_elevated"] if enabled else COLORS["bg_surface"],
                foreground=badge_fg,
                cursor=cursor,
            )

            tip_text = self._tooltip_text_for(tool, disabled_no_image=disabled_no_image)
            for tip in row_state.tooltips:
                tip.update_text(tip_text)
