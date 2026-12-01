"""Darkroom hover tooltip widget and helper."""

from __future__ import annotations

import tkinter as tk

from .theme import COLORS, get_fonts


class HoverTooltip:
    """Delayed darkroom tooltip attached to a Tk widget.

    Safely cancels pending timers and ignores events if the target widget
    is destroyed while a tooltip timer is pending or visible.
    """

    def __init__(self, widget: tk.Misc, text: str, delay_ms: int = 350) -> None:
        self._widget = widget
        self._text = text
        self._delay_ms = max(0, int(delay_ms))
        self._after_id: str | None = None
        self._tip_window: tk.Toplevel | None = None

        self._widget.bind("<Enter>", self._on_enter, add="+")
        self._widget.bind("<Leave>", self._on_leave, add="+")
        self._widget.bind("<ButtonPress>", self._on_leave, add="+")
        self._widget.bind("<Destroy>", self._on_destroy, add="+")

    @property
    def text(self) -> str:
        return self._text

    def update_text(self, text: str) -> None:
        """Update the tooltip text; refreshes immediately if currently visible."""
        self._text = text
        if self._tip_window is not None:
            self.hide()

    def _widget_alive(self) -> bool:
        try:
            return bool(self._widget.winfo_exists())
        except tk.TclError:
            return False

    def _on_enter(self, _event: tk.Event | None = None) -> None:
        if not self._text or not self._widget_alive():
            return
        self._cancel_timer()
        try:
            self._after_id = self._widget.after(self._delay_ms, self.show)
        except tk.TclError:
            self._after_id = None

    def _on_leave(self, _event: tk.Event | None = None) -> None:
        self._cancel_timer()
        self.hide()

    def _on_destroy(self, _event: tk.Event | None = None) -> None:
        self._cancel_timer()
        self.hide()

    def _cancel_timer(self) -> None:
        if self._after_id is None:
            return
        after_id = self._after_id
        self._after_id = None
        if not self._widget_alive():
            return
        try:
            self._widget.after_cancel(after_id)
        except tk.TclError:
            pass

    def show(self) -> None:
        """Display the tooltip near the widget if it is still alive."""
        self._after_id = None
        if not self._text or not self._widget_alive():
            return
        self.hide()

        try:
            fonts = get_fonts(self._widget)
            tip = tk.Toplevel(self._widget)
            tip.wm_overrideredirect(True)
            try:
                tip.wm_attributes("-topmost", True)
            except tk.TclError:
                pass
            tip.configure(background=COLORS["border_subtle"])

            container = tk.Frame(
                tip,
                background=COLORS["bg_elevated"],
                padx=8,
                pady=5,
            )
            container.pack(padx=1, pady=1)

            label = tk.Label(
                container,
                text=self._text,
                background=COLORS["bg_elevated"],
                foreground=COLORS["text_primary"],
                font=fonts["caption"],
                justify="left",
                wraplength=280,
            )
            label.pack()

            tip.update_idletasks()
            tip_w = tip.winfo_reqwidth()
            tip_h = tip.winfo_reqheight()
            screen_w = self._widget.winfo_screenwidth()
            screen_h = self._widget.winfo_screenheight()

            x = self._widget.winfo_rootx() + 12
            y = self._widget.winfo_rooty() + self._widget.winfo_height() + 6

            if x + tip_w > screen_w - 8:
                x = max(8, screen_w - tip_w - 8)
            if y + tip_h > screen_h - 8:
                y = max(8, self._widget.winfo_rooty() - tip_h - 6)

            tip.wm_geometry(f"+{x}+{y}")
            self._tip_window = tip
        except tk.TclError:
            self.hide()

    def hide(self) -> None:
        """Destroy the visible tooltip window if present."""
        tip = self._tip_window
        self._tip_window = None
        if tip is None:
            return
        try:
            if tip.winfo_exists():
                tip.destroy()
        except tk.TclError:
            pass


def attach_tooltip(widget: tk.Misc, text: str, delay_ms: int = 350) -> HoverTooltip:
    """Attach a darkroom hover tooltip to *widget* and return the HoverTooltip instance."""
    return HoverTooltip(widget, text, delay_ms=delay_ms)
