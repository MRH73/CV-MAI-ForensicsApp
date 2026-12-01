"""
Tool that generates a mask from the current image and applies it over
a target image using an optional texture foreground.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk

from forensics_app.core.formats import OPEN_TYPES
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog



from PIL import Image, ImageChops

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _MaskingDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Threshold masking", [FieldSpec("threshold", "Threshold", "int", default="0", min_val=0, max_val=255), FieldSpec("target", "Target image", "file", required=True, must_exist=True, filetypes=OPEN_TYPES), FieldSpec("texture", "Texture image (optional)", "file", default="", required=False, must_exist=True, filetypes=OPEN_TYPES)])
        self.result = (dialog.result["threshold"], dialog.result["target"], dialog.result["texture"] or None) if dialog.result else None

class MaskingTool(ForensicsTool):
    """
    Generates a mask from the current image and applies it over
    a target image using an optional texture foreground.
    """

    tool_id = "masking"
    title = "Threshold masking"
    category = "Inspection & Color"
    tool_kind = "transform"
    description = ("Create a mask from the working image "
                   "and apply it to a target image with an optional texture.")

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:

        assert document.current is not None
        source = document.current

        dialog = _MaskingDialog(parent)

        if dialog.result is None:
            return None

        threshold, target_path, texture_path = dialog.result

        # Convert target and foreground to RGBA to match color modes for Image.composite
        try:
            with Image.open(target_path) as target_image:
                target = target_image.convert("RGBA")

            if texture_path:
                with Image.open(texture_path) as texture_image:
                    foreground = texture_image.convert("RGBA")
            else:
                foreground = source.convert("RGBA")
        except Exception as e:
            raise ValueError(f"Failed to load masking image: {e}") from e

        # Verify all images match dimensions
        if target.size != source.size or foreground.size != source.size:
            raise ValueError(f"All images must have the same size {source.size}.")

        # Construct binary mask based on threshold
        # Pixels > threshold become 255 (white/foreground), others become 0 (black/target)
        source_gray = source.convert("L")
        mask = source_gray.point(lambda p: 255 if p > threshold else 0)

        # Preserve source alpha channel if original image contained transparency
        if "A" in source.getbands():
            alpha = source.getchannel("A")
            mask = ImageChops.multiply(mask, alpha)

        # Composite foreground over target using the generated binary mask
        # White -> foreground, Black -> target
        output = Image.composite(foreground, target, mask)

        return ToolResult(
            image=output,
            message="Applied threshold masking successfully",
            details={
                "Operation": "Masking",
                "Threshold": threshold,
                "Source": Path(document.path).name if document.path else "None",
                "Target": Path(target_path).name,
                "Texture": Path(texture_path).name if texture_path else "None",
                "Output mode": output.mode
            }
        )
