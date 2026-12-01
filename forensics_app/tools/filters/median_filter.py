"""Tool that smooths an image with a configurable median filter.

The filter replaces each pixel with the median value of its nearby pixels. A
larger kernel removes more isolated noise but can remove small image details.
"""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




import numpy as np
from PIL import Image
from skimage.filters import median

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _MedianFilterDialog:
    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        def fits(values):
            return None if int(values["kernel_size"]) <= min(image_size) else f"Kernel size cannot exceed image dimensions {image_size}."
        dialog = ToolFormDialog(parent, "Median filter", [FieldSpec("kernel_size", "Kernel size", "choice", default="3", choices=("3", "5", "7", "9"), validator=fits)])
        self.result = int(dialog.result["kernel_size"]) if dialog.result else None

class MedianFilterTool(ForensicsTool):
    tool_id = "median_filter"
    title = "Median filter"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Reduce isolated noise with a configurable median filter size."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _MedianFilterDialog(parent, document.current.size)

        if dialog.result is None:
            return None

        # Work from current
        rgb_image = np.asarray(document.current.convert("RGB"))

        # footprint defines the square neighbourhood used to find each channel median. Kernel * Kernel
        footprint = np.ones((dialog.result, dialog.result), dtype=bool)
        output_array = np.stack(
            [median(rgb_image[:, :, channel], footprint=footprint) for channel in range(3)], # 3 channels
            axis=-1,
        )
        output = Image.fromarray(output_array, mode="RGB")

        return ToolResult(
            image=output,
            message="Applied median filter successfully.",
            details={
                "Operation": "Median filter",
                "Kernel size": f"{dialog.result} x {dialog.result}",
                "Output mode": output.mode,
            },
        )
