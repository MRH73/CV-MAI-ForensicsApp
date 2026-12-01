"""
Tool that computes normalized cross-correlation between the current image
and a selected template image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import tkinter as tk

from PIL import Image
from skimage.feature import match_template
import numpy as np

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.core.formats import OPEN_TYPES
from forensics_app.tools.base import ForensicsTool, ResultArtifact, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog


class NormCrossCorrelationTool(ForensicsTool):
    """
    Computes normalized cross-correlation between the current image
    and a selected template image.
    """

    tool_id = "normalized_cross_correlation"
    title = "Normalized cross-correlation"
    category = "Features & Matching"
    description = ("Compute normalized cross-correlation between the current "
                   "working image and a selected template image.")
    keywords = (
        "ncc",
        "normalized cross-correlation",
        "cross-correlation",
        "template matching",
        "match template",
        "similarity map",
    )
    tool_kind = "artifact"

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the template-picker dialog on the UI thread; ``None`` on cancel."""
        assert document.current is not None

        fields: list[FieldSpec] = [
            FieldSpec(
                name="template_path",
                label="Template image",
                kind="file",
                required=True,
                must_exist=True,
                filetypes=OPEN_TYPES,
                hint="Select a template image to correlate against.",
            ),
        ]

        dialog = ToolFormDialog(
            parent,
            title="Normalized cross-correlation",
            fields=fields,
        )

        if dialog.result is None:
            return None

        return {"template_path": str(dialog.result["template_path"])}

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

        template_path = str(params["template_path"])

        if progress:
            progress("Loading template…", None)

        try:
            with Image.open(template_path) as template_image:
                template = template_image.convert("L")
        except Exception as e:
            return ToolResult(
                message=f"Failed to load image: {e}",
                output_kind="analysis",
                details={"Operation": "Normalized Cross-Correlation", "Template": Path(template_path).name},
            )

        source_array = np.asarray(current.convert("L"))
        template_array = np.asarray(template)

        if progress:
            progress("Computing normalized cross-correlation…", None)

        # match_template returns a matrix with values in [-1,1]
        correlation = match_template(source_array, template_array, pad_input=True)

        # Convert range [-1,1] to [0, 255] uint8
        normalized = ((correlation + 1.0) / 2.0 * 255.0).astype("uint8")

        output = Image.fromarray(normalized, mode="L")

        source_name = Path(document.path).name if document.path else "None"

        if progress:
            progress("Normalized cross-correlation complete.", 1.0)

        return ToolResult(
            image=output,
            message="Applied normalized cross-correlation",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title="Normalized Cross-Correlation Map",
                    image=output,
                    kind="figure",
                    subtitle=f"Template: {Path(template_path).name}",
                    promotable=True,
                ),
            ),
            details={
                "Operation": "Normalized Cross-Correlation",
                "Source": source_name,
                "Template": Path(template_path).name,
                "Output mode": output.mode,
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
