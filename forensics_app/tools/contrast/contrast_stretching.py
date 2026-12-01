"""Tool that stretches the image histogram between specified percentiles."""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




from PIL import Image
from skimage.exposure import rescale_intensity
import numpy as np

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _ContrastStretchingDialog:
    def __init__(self, parent: tk.Misc) -> None:
        def validate(values):
            return None if 0 <= values["lower"] < values["upper"] <= 100 else "Require 0 ≤ lower percentile < upper percentile ≤ 100."
        dialog = ToolFormDialog(parent, "Contrast stretching", [FieldSpec("lower", "Lower percentile (%)", "float", default="5"), FieldSpec("upper", "Upper percentile (%)", "float", default="95")], validator=validate)
        self.result = (dialog.result["lower"], dialog.result["upper"]) if dialog.result else None

class ContrastStretchingTool(ForensicsTool):
    """Tool that stretches image contrast based on calculated intensity percentiles."""

    tool_id = "contrast_stretching"
    title = "Contrast stretching"
    category = "Tone & Contrast"
    tool_kind = "transform"
    description = "Stretches the image histogram between specified percentiles."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        dialog = _ContrastStretchingDialog(parent)

        if dialog.result is None:
            return None

        lower_percentile, upper_percentile = dialog.result
        image = document.current
        img_array = np.array(image)

        # Compute threshold pixel values corresponding to the chosen percentiles
        lp_value, up_value = np.percentile(img_array, (lower_percentile, upper_percentile))

        # Rescale image intensities to span the full 0-255 range based on percentiles
        output = rescale_intensity(img_array, in_range=(lp_value, up_value), out_range=(0, 255))
        output = Image.fromarray(output.astype(np.uint8), mode=image.mode)

        return ToolResult(
            image=output,
            message="Stretched the image contrast successfully.",
            details={"Output mode": output.mode,
                     "Lower percentile": f"{lower_percentile:.2f}",
                     "Upper percentile": f"{upper_percentile:.2f}"
                     },
        )
