"""Tool that reorders the RGB channels of an image."""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ChannelSwapDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Channel swap", [FieldSpec("order", "Channel order", "choice", default="RGB", choices=("RGB", "RBG", "GRB", "GBR", "BRG", "BGR"))])
        self.result = dialog.result.get("order") if dialog.result else None

class ChannelSwapTool(ForensicsTool):
    """Display the image with channels arranged in a selected order."""

    tool_id = "channel_swap"
    title = "Channel swap"
    category = "Inspection & Color"
    tool_kind = "transform"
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
