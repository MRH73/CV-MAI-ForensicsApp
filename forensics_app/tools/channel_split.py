"""Tool that displays a selected red, green, or blue image channel."""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ChannelSplitDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Channel split", [FieldSpec("channel", "Channel", "choice", default="Red", choices=("Red", "Green", "Blue"))])
        self.result = dialog.result.get("channel") if dialog.result else None

class ChannelSplitTool(ForensicsTool):
    """Display one selected color channel as a grayscale image."""

    tool_id = "channel_split"
    title = "Channel split"
    category = "Inspection & Color"
    tool_kind = "transform"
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
