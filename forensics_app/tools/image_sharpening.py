"""Tool that sharpens an image with a configurable unsharp mask.

The filter adds fine details back after blurring the image. Radius controls the
detail size to sharpen, while amount controls how strongly those details show.
"""

from __future__ import annotations

import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




import numpy as np
from PIL import Image
from skimage.filters import unsharp_mask

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult


class _ImageSharpeningDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Unsharp mask (Sharpen)", [FieldSpec("radius", "Radius", "float", default="1.0", min_val=0.1, max_val=5.0), FieldSpec("amount", "Amount", "float", default="1.0", min_val=0.0, max_val=5.0)])
        self.result = (dialog.result["radius"], dialog.result["amount"]) if dialog.result else None

class ImageSharpeningTool(ForensicsTool):
    tool_id = "image_sharpening"
    title = "Unsharp mask (Sharpen)"
    category = "Filtering & Edges"
    tool_kind = "transform"
    description = "Sharpen the working image with configurable radius and amount."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ImageSharpeningDialog(parent)

        if dialog.result is None:
            return None

        radius, amount = dialog.result

        # Work from current and normalize RGB values from 0-255 to 0-1.
        rgb_image = np.asarray(document.current.convert("RGB"), dtype=np.float32) / 255.0

        # Apply skimage unsharp_mask to each channel so red, green, and blue
        # are sharpened separately without mixing their color values.
        output_array = np.stack(
            [
                unsharp_mask(
                    rgb_image[:, :, channel],
                    radius=radius,
                    amount=amount,
                    preserve_range=True,
                )
                for channel in range(3)
            ],
            axis=-1,
        )
        output = Image.fromarray(
            (np.clip(output_array, 0, 1) * 255).astype(np.uint8), mode="RGB"
        )

        return ToolResult(
            image=output,
            message="Applied image sharpening successfully.",
            details={
                "Operation": "Image sharpening",
                "Radius": radius,
                "Amount": amount,
                "Output mode": output.mode,
            },
        )
