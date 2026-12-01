"""Tool that reorders the RGB channels of an image."""

from __future__ import annotations

import tkinter as tk
from tkinter import simpledialog, ttk

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ChannelSwapDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.order: tk.StringVar  # Permutation
        self.result: str | None = None

        super().__init__(parent, title="Channel swap")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.order = tk.StringVar(value="RGB")  # RGB is default
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Every possible RGB channel order is available from one dropdown menu.
        ttk.Label(frame, text="Channel order:").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Combobox(
            frame,
            textvariable=self.order,
            values=("RGB", "RBG", "GRB", "GBR", "BRG", "BGR"),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="ew")

        return frame

    def apply(self) -> None:
        # result remains None when the user closes the dialog instead of pressing OK.
        self.result = self.order.get()


class ChannelSwapTool(ForensicsTool):
    """Display the image with channels arranged in a selected order."""

    tool_id = "channel_swap"
    title = "Channel swap"
    category = "Color channels"
    description = "Choose an RGB channel permutation to apply to the image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ChannelSwapDialog(parent)

        if dialog.result is None:
            return None

        # channel_index translates each channel letter to its position in the RGB array.
        channel_index = {"R": 0, "G": 1, "B": 2}

        # indices stores the source array positions in the selected output order.
        indices = [channel_index[channel] for channel in dialog.result]  # dialog.result is the output from the dialog

        # Determine whether to preserve transparency based on the current image mode
        mode = "RGBA" if document.current.mode == "RGBA" else "RGB"

        # Work from current so channel swap can be combined with other operations.
        img_array = np.array(document.current.convert(mode))

        # Reorder only the RGB channels
        output_array = img_array[:, :, :3][:, :, indices]

        # Reattach the original alpha channel if the image includes transparency
        if mode == "RGBA":
            output_array = np.concatenate([output_array, img_array[:, :, 3:]], axis=2)

        output = Image.fromarray(output_array, mode=mode)

        return ToolResult(
            image=output,
            message=f"Swapped image channels to {dialog.result}.",
            details={"Channel order": dialog.result, "Output mode": output.mode},
        )
