"""Tool that highlights image edges with the Sobel filter.

The filter measures changes in grayscale intensity along both image axes.
Bright pixels in the result indicate strong edges, while dark pixels indicate
areas with little or no intensity change.
"""

from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image
from skimage.filters import sobel

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class SobelFilterTool(ForensicsTool):
    tool_id = "sobel_filter"
    title = "Sobel gradient"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Highlight image edges using the Sobel gradient magnitude."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        # Work from current and convert to grayscale so Sobel measures intensity
        # changes across the image, without treating color channels as an axis.
        # Dividing by 255 normalizes pixel values from 0-255 to 0-1.
        grayscale = np.asarray(document.current.convert("L"), dtype=np.float32) / 255.0

        # With no axis specified, Sobel combines both directional responses into
        # an edge magnitude. The default reflect mode handles the image borders.
        output_array = sobel(grayscale)

        # Convert the floating-point edge map to an 8-bit grayscale image for display.
        output = Image.fromarray(
            (np.clip(output_array, 0, 1) * 255).astype(np.uint8)
        )

        return ToolResult(
            image=output,
            message="Applied Sobel filter successfully.",
            details={
                "Operation": "Sobel filter",
                "Output mode": output.mode,
            },
        )
