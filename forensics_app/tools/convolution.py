"""Tool that applies convolution to an image."""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog


import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ConvolutionDialog:
    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        width, height = image_size
        def valid(values):
            mode = values["mode"]
            if mode == "basic":
                n = int(values["length"])
                direction = values["direction"]
                h, w = (1, n) if direction == "horizontal" else ((n, 1) if direction == "vertical" else (n, n))
            else:
                h, w = int(values["height"]), int(values["width"])
            if h <= 0 or w <= 0 or h % 2 == 0 or w % 2 == 0:
                return "Kernel dimensions must be positive odd integers."
            if h > height or w > width:
                return "Kernel dimensions cannot exceed the image dimensions."
            return None
        fields = [FieldSpec("mode", "Mode", "choice", default="basic", choices=("basic", "custom")), FieldSpec("direction", "Direction", "choice", default="horizontal", choices=("horizontal", "vertical", "2d"), enabled_when=lambda v: v.get("mode") == "basic"), FieldSpec("length", "Kernel length", "int", default="3", min_val=1, enabled_when=lambda v: v.get("mode") == "basic", validator=valid), FieldSpec("height", "Kernel height / rows", "int", default="3", min_val=1, enabled_when=lambda v: v.get("mode") == "custom", validator=valid), FieldSpec("width", "Kernel width / columns", "int", default="3", min_val=1, enabled_when=lambda v: v.get("mode") == "custom", validator=valid)]
        dialog = ToolFormDialog(parent, "Box blur (Convolution)", fields)
        if not dialog.result:
            self.result = None
        elif dialog.result["mode"] == "basic":
            n, direction = dialog.result["length"], dialog.result["direction"]
            self.result = (1, n) if direction == "horizontal" else ((n, 1) if direction == "vertical" else (n, n))
        else:
            self.result = (dialog.result["height"], dialog.result["width"])

class ConvolutionTool(ForensicsTool):
    tool_id = "convolution"
    title = "Box blur (Convolution)"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Apply convolution kernel to the image"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ConvolutionDialog(parent, document.current.size)

        if dialog.result is None:
            return None

        height, width = dialog.result

        mask = np.ones((height, width)) / (height * width)
        output = convolve(np.asarray(document.current), mask, axes=(0, 1))
        output = Image.fromarray(np.clip(np.rint(output), 0, 255).astype(np.uint8))

        return ToolResult(
            image=output,
            message="Applied convolution kernel",
            details={"kernel": dialog.result}
        )
