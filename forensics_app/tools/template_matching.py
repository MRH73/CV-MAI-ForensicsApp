"""
Tool that performs template matching using normalized cross-correlation,
allowing template rotation and threshold-based visual highlight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import tkinter as tk

from PIL import Image
from skimage.feature import match_template
from skimage import transform
import numpy as np

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.core.formats import OPEN_TYPES
from forensics_app.tools.base import ForensicsTool, LegendItem, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog


class TemplateMatchingTool(ForensicsTool):
    """
    Locates a template pattern inside the current working image using
    normalized cross-correlation and highlights matches above a given threshold.
    """

    tool_id = "template_matching"
    title = "Template matching"
    category = "Features & Matching"
    description = ("Finds a (rotated) template's pattern inside the current working image "
                   "using normalized cross-correlation and highlights matches above a given threshold.")
    keywords = (
        "template matching",
        "normalized cross-correlation",
        "rotation",
        "threshold",
        "pattern matching",
        "highlight",
    )
    tool_kind = "overlay"

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the template-matching dialog on the UI thread; ``None`` on cancel."""
        assert document.current is not None

        fields: list[FieldSpec] = [
            FieldSpec(
                name="angle",
                label="Rotation angle (0-360)",
                kind="int",
                default=0,
                min_val=0,
                max_val=360,
            ),
            FieldSpec(
                name="threshold",
                label="Threshold (0-255)",
                kind="int",
                default=130,
                min_val=0,
                max_val=255,
                hint="Only matches above this threshold are highlighted.",
            ),
            FieldSpec(
                name="template_path",
                label="template image",
                kind="file",
                required=False,
                must_exist=True,
                filetypes=OPEN_TYPES,
                hint="Select template image",
            ),
        ]

        def validate(values: dict[str, Any]) -> str | None:
            # Fix copy-paste wording: this field selects a TEMPLATE image.
            if not str(values.get("template_path") or "").strip():
                return "Missing template"
            return None

        # Select template image (browse title) + Missing template wording.
        dialog = ToolFormDialog(
            parent,
            title="Template matching",
            fields=fields,
            validator=validate,
        )

        if dialog.result is None:
            return None

        values = dialog.result
        return {
            "angle": int(values["angle"]),
            "threshold": int(values["threshold"]),
            "template_path": str(values["template_path"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        """Worker-thread entry point; performs no UI interaction."""
        current = document.current
        if current is None:
            raise ValueError("No image loaded.")

        angle = int(params["angle"])
        threshold = int(params["threshold"])
        template_path = str(params["template_path"])

        if progress:
            progress("Loading template…", None)

        # Convert target and foreground to RGBA to match color modes for Image.composite
        try:
            with Image.open(template_path) as template_image:
                template = template_image.convert("L")
        except Exception as e:
            return ToolResult(
                message=f"Failed to load image: {e}",
                output_kind="analysis",
                details={"Operation": "Template Matching", "Template": Path(template_path).name},
            )

        source_array = np.asarray(current.convert("L"))
        template_array = np.asarray(template)

        template_r = transform.rotate(template_array, angle, preserve_range=True)

        if progress:
            progress("Matching template…", None)

        correlation = match_template(source_array, template_r, pad_input=True)

        mask = correlation > (threshold / 255.0)

        source_rgb = np.asarray(current.convert("RGB"))
        output_array = (source_rgb * 0.4).astype(np.uint8)
        output_array[mask] = [255, 0, 0]

        output = Image.fromarray(output_array, mode="RGB")

        if progress:
            progress("Template matching complete.", 1.0)

        return ToolResult(
            image=output,
            message="Applied template matching",
            output_kind="overlay",
            legend=(LegendItem("Template match (> threshold)", "#EF4444"),),
            details={
                "Operation": "Template Matching",
                "Rotation angle": angle,
                "Threshold": threshold,
                "Source": Path(document.path).name if document.path else "None",
                "Template": Path(template_path).name,
                "Output mode": output.mode,
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
