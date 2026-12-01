"""Tool that finds image edges with the Canny edge detection algorithm."""

from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image
from skimage.feature import canny

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult

from .canny_ui import CannyDialog


class CannyEdgeDetectionTool(ForensicsTool):
    tool_id = "canny_edge_detection"
    title = "Canny edges"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Find image edges with configurable thresholds and smoothing."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = CannyDialog(parent, title="Canny edge detection")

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

        output = Image.fromarray(edges)

        return ToolResult(
            image=output,
            message="Detected edges successfully.",
            details={
                "Operation": "Canny edge detection",
                "Low threshold": low_threshold,
                "High threshold": high_threshold,
                "Sigma": sigma,
                "Output mode": output.mode,
            },
        )
