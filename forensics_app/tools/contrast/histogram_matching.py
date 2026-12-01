"""Tool that matches the histogram of the current image to a reference image."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog




from PIL import Image
from skimage.exposure import match_histograms
import numpy as np

from forensics_app.core import ImageDocument
from forensics_app.core.formats import OPEN_TYPES
from ..base import ForensicsTool, ToolResult


class _HistogramMatchingDialog:
    def __init__(self, parent: tk.Misc) -> None:
        dialog = ToolFormDialog(parent, "Histogram matching", [FieldSpec("reference", "Reference image", "file", required=True, must_exist=True, filetypes=OPEN_TYPES)])
        self.result = dialog.result.get("reference") if dialog.result else None

class HistogramMatchingTool(ForensicsTool):
    """Tool that matches the histogram of the current image to a reference image."""

    tool_id = "histogram_matching"
    title = "Histogram matching"
    category = "Tone & Contrast"
    tool_kind = "transform"
    description = "Modifies the current image so its histogram matches a reference image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        source = document.current

        dialog = _HistogramMatchingDialog(parent)

        if dialog.result is None:
            return None

        reference_path = dialog.result

        # Load reference image
        try:
            with Image.open(reference_path) as ref_img:
                # Force both source and reference to share the exact same base color mode
                if source.mode in ("RGBA", "RGB"):
                    source_work = source.convert("RGB")
                    reference = ref_img.convert("RGB")
                else:
                    source_work = source.convert("L")
                    reference = ref_img.convert("L")
        except Exception as e:
            raise ValueError(f"Failed to load reference image: {e}") from e

        # Convert to numpy arrays
        source_array = np.array(source_work)
        reference_array = np.array(reference)

        # Apply histogram matching
        matched_array = match_histograms(source_array, reference_array)

        # Convert back to Pillow Image
        output = Image.fromarray(matched_array.astype(np.uint8), mode=source_work.mode)

        return ToolResult(
            image=output,
            message="Matched image histogram successfully.",
            details={
                "Output mode": output.mode,
                "Source": Path(document.path).name if document.path else "None",
                "Reference": Path(reference_path).name
            },
        )
