"""
Tool that finds image edges with the Canny edge detection algorithm
and overlays them in red on the original image.
"""

from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image
from skimage.feature import canny

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, LegendItem, ToolResult

from .canny_ui import CannyDialog


class CannyEdgeVisualizationTool(ForensicsTool):
    tool_id = "canny_edge_visualization"
    title = "Canny edge overlay"
    category = "Filtering & Edges"
    tool_kind = "overlay"
    description = ("Find image edges with configurable thresholds and smoothing, and"
                   " overlay them in red on the original image.")

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = CannyDialog(parent, title="Canny edge visualization")

        if dialog.result is None:
            return None

        low_threshold, high_threshold, sigma = dialog.result  # Save input from Dialog

        # Canny needs one grayscale image. Dividing by 255 changes pixel values
        # from 0-255 to 0-1, which is the threshold range used by skimage.
        grayscale = np.asarray(document.current.convert("L"), dtype=float) / 255

        # The dialog uses the more familiar 0-255 range
        edges = canny(
            grayscale,
            sigma=sigma,
            low_threshold=low_threshold / 255,
            high_threshold=high_threshold / 255,
        )

        # Start with the working image and replace every detected edge with red.
        # To do this we need to convert to RGB.
        output_array = np.asarray(document.current.convert("RGB")).copy()
        output_array[edges] = [255, 0, 0]
        output = Image.fromarray(output_array, mode="RGB")

        return ToolResult(
            image=output,
            message="Detected edges successfully.",
            output_kind="overlay",
            legend=(LegendItem("Detected edges", "#EF4444"),),
            details={
                "Operation": "Canny edge visualization",
                "Low threshold": low_threshold,
                "High threshold": high_threshold,
                "Sigma": sigma,
                "Edge color": "Red [1, 0, 0]",
                "Output mode": output.mode,
            },
        )
