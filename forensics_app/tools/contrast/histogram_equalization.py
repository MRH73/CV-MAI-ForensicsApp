"""Tool that performs histogram equalization.."""

from __future__ import annotations

import tkinter as tk

from PIL import Image
from skimage.exposure import equalize_hist
import numpy as np

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class HistogramEqualizationTool(ForensicsTool):
    """Tool that performs histogram equalization."""

    tool_id = "histogram_equalization"
    title = "Histogram equalization"
    category = "Tone & Contrast"
    tool_kind = "transform"
    description = "Enhances image contrast using histogram equalization."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        image = document.current
        img_array = np.array(image)

        # Apply histogram equalization (returns a float64 array in the range [0.0, 1.0]
        output = equalize_hist(img_array)

        # Scale back to 0-255, cast to uint8, and convert back to Pillow Image
        output = Image.fromarray((output * 255).astype(np.uint8), mode=image.mode)

        return ToolResult(
            image=output,
            message="Equalized the image histogram successfully.",
            details={"Output mode": output.mode},
        )
