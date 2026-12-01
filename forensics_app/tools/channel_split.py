"""Tool that displays a selected red, green, or blue image channel."""

from __future__ import annotations

import tkinter as tk
from tkinter import simpledialog, ttk

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ChannelSplitDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.channel: tk.StringVar  # ChannelSelection Variable
        self.result: str | None = None

        super().__init__(parent, title="Channel split")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.channel = tk.StringVar(value="Red") # Red is default
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # The dropdown keeps the three channel choices together in one menu.
        ttk.Label(frame, text="Channel:").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Combobox( #Dropdown
            frame,
            textvariable=self.channel,
            values=("Red", "Green", "Blue"), #Options
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="ew")

        return frame

    def apply(self) -> None:
        # result remains None when the user closes the dialog instead of pressing OK.
        self.result = self.channel.get()


class ChannelSplitTool(ForensicsTool):
    """Display one selected color channel as a grayscale image."""

    tool_id = "channel_split"
    title = "Channel split"
    category = "Color channels" #this determines the heading under which button appears
    description = "Choose and display the red, green, or blue channel as a grayscale image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ChannelSplitDialog(parent)

        if dialog.result is None:
            return None

        # Use current so channel split can be combined with other operations.
        rgb_image = document.current.convert("RGB")

        # split() returns red, green, blue in that order. The selected channel
        # tells us which position to display as a grayscale image.
        channels = rgb_image.split()
        channel_index = {"Red": 0, "Green": 1, "Blue": 2}
        output = channels[channel_index[dialog.result]]

        return ToolResult(
            image=output,
            message=f"Displayed the {dialog.result.lower()} channel.",
            details={"Channel": dialog.result, "Output mode": output.mode},
        )
