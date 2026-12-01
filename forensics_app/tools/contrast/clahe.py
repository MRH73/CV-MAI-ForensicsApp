"""Tool that performs adaptive histogram equalization (CLAHE) on the image."""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




from PIL import Image
from skimage.exposure import equalize_adapthist
import numpy as np

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _CLAHEDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Adaptive contrast (CLAHE)", [FieldSpec("clip_limit", "Clip limit", "float", default="0.01", exclusive_min=True, min_val=0.0, max_val=1.0)])
        self.result = dialog.result.get("clip_limit") if dialog.result else None

class CLAHETool(ForensicsTool):
    """Tool that enhances local contrast using Adaptive Histogram Equalization (CLAHE)."""

    tool_id = "clahe"
    title = "Adaptive contrast (CLAHE)"
    category = "Tone & Contrast"
    tool_kind = "transform"
    description = "Enhances local image contrast using CLAHE with a configurable clip limit."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        dialog = _CLAHEDialog(parent)

        if dialog.result is None:
            return None

        clip_limit = dialog.result
        image = document.current
        img_array = np.array(image)
        alpha = image.getchannel("A") if image.mode == "RGBA" else None
        if alpha is not None:
            img_array = img_array[:, :, :3]

        # Apply adaptive histogram equalization (returns a float64 array in [0.0, 1.0])
        output = equalize_adapthist(img_array, clip_limit=clip_limit)

        # Scale back to 0-255, cast to uint8, and preserve the original image mode
        output = Image.fromarray((output * 255).astype(np.uint8), mode="RGB" if alpha is not None else image.mode)
        if alpha is not None:
            output.putalpha(alpha)

        return ToolResult(
            image=output,
            message="Applied adaptive histogram equalization successfully.",
            details={
                "Output mode": output.mode,
                "Clip limit": f"{clip_limit:.3f}",
            },
        )
