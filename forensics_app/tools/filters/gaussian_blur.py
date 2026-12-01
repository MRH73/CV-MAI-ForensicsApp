"""Tool that smooths an image with a configurable Gaussian blur.

The filter averages nearby pixels using a Gaussian distribution. A larger sigma
uses a wider area, which removes more noise but also softens more image detail.
"""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




import numpy as np
from PIL import Image
from skimage.filters import gaussian

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _GaussianBlurDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Gaussian blur", [FieldSpec("sigma", "Sigma", "float", default="1.0", min_val=0.1, max_val=5.0)])
        self.result = dialog.result.get("sigma") if dialog.result else None

class GaussianBlurTool(ForensicsTool):
    tool_id = "gaussian_blur"
    title = "Gaussian blur"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Smooth the working image with a configurable Gaussian sigma."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _GaussianBlurDialog(parent)

        if dialog.result is None:
            return None

        # Work from current
        rgb_image = np.asarray(document.current.convert("RGB"))

        # channel_axis keeps red, green, and blue separate while each one is blurred.
        output_array = gaussian(rgb_image, sigma=dialog.result, channel_axis=-1)
        output = Image.fromarray(
            (np.clip(output_array, 0, 1) * 255).astype(np.uint8), mode="RGB"
        )

        return ToolResult(
            image=output,
            message="Applied Gaussian blur successfully.",
            details={"Operation": "Gaussian blur", "Sigma": dialog.result, "Output mode": output.mode},
        )
