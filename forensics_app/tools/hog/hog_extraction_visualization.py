"""Tool that extracts HOG features and displays their gradient visualization."""

from __future__ import annotations

from typing import Any, Callable

import tkinter as tk

import numpy as np
from PIL import Image
from skimage import exposure, feature

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.tools.base import ForensicsTool, ResultArtifact, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog

ORIENTATIONS = (2, 4, 6, 8, 9, 12, 16)



class HOGExtractionVisualizationTool(ForensicsTool):
    tool_id = "hog_extraction_visualization"
    title = "HOG descriptor visualization"
    category = "Features & Matching"
    description = "Extract HOG features with configurable orientations, cells, and blocks."
    keywords = (
        "hog",
        "histogram of oriented gradients",
        "descriptor",
        "feature extraction",
        "gradient visualization",
        "cells per block",
        "orientations",
    )
    tool_kind = "artifact"

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the HOG settings dialog on the UI thread; ``None`` on cancel."""
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        # PIL reports (width, height); HOG parameters use (rows, columns).
        image_width, image_height = document.current.size

        fields: list[FieldSpec] = [
            FieldSpec(
                name="orientations",
                label="Orientations",
                kind="choice",
                default="9",
                choices=tuple(str(value) for value in ORIENTATIONS),
                hint="Number of direction bins describing each cell.",
            ),
            FieldSpec(
                name="cell_rows",
                label="Pixels per cell (rows)",
                kind="int",
                default=6,
                min_val=1,
                hint="Smaller cells keep finer details; larger cells summarize more pixels.",
            ),
            FieldSpec(
                name="cell_columns",
                label="Pixels per cell (columns)",
                kind="int",
                default=6,
                min_val=1,
            ),
            FieldSpec(
                name="block_rows",
                label="Cells per block (rows)",
                kind="int",
                default=3,
                min_val=1,
                hint="Blocks group nearby cells to normalize local contrast and lighting.",
            ),
            FieldSpec(
                name="block_columns",
                label="Cells per block (columns)",
                kind="int",
                default=3,
                min_val=1,
            ),
        ]

        def validate(values: dict[str, Any]) -> str | None:
            # Validate that the block size fits the image dimensions.
            min_height = int(values["cell_rows"]) * int(values["block_rows"])
            min_width = int(values["cell_columns"]) * int(values["block_columns"])
            if image_width < min_width or image_height < min_height:
                return (
                    f"The image must be at least {min_width} x {min_height} pixels "
                    "to contain one HOG block with these settings."
                )
            return None

        dialog = ToolFormDialog(
            parent,
            title="HOG descriptor visualization",
            fields=fields,
            validator=validate,
        )

        if dialog.result is None:
            return None

        values = dialog.result
        return {
            "orientations": int(values["orientations"]),
            "pixels_per_cell": (int(values["cell_rows"]), int(values["cell_columns"])),
            "cells_per_block": (int(values["block_rows"]), int(values["block_columns"])),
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

        orientations = int(params["orientations"])
        pixels_per_cell = tuple(params["pixels_per_cell"])
        cells_per_block = tuple(params["cells_per_block"])

        if progress:
            progress("Extracting HOG features…", None)

        # Work from current and use RGB so channel_axis=2 always refers to color channels.
        image = np.asarray(current.convert("RGB"))

        # Use the slide's HOG extraction with configurable direction bins, cell size,
        # and block size. L2-Hys normalizes, clips dominant values, and normalizes again.
        # Keep square-root lighting correction off, and flatten the descriptor for comparison.
        # visualize=True also returns the gradient drawing used by this tool.
        fd, hog_image = feature.hog(
            image,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            visualize=True,
            transform_sqrt=False,
            feature_vector=True,
            channel_axis=2,
        )

        # Rescale the drawing for display without changing the extracted descriptor.
        # A constant image has no gradients and should remain completely black.
        if hog_image.max() > 0:
            hog_image = exposure.rescale_intensity(hog_image, out_range=(0, 1))
        output = Image.fromarray((np.clip(hog_image, 0, 1) * 255).astype(np.uint8))

        if progress:
            progress("HOG extraction complete.", 1.0)

        return ToolResult(
            message="Extracted and visualized HOG features successfully.",
            image=None,
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title="HOG Gradient Visualization",
                    image=output,
                    kind="figure",
                    subtitle=f"{orientations} orientations · descriptor len {fd.size}",
                    promotable=True,
                ),
            ),
            details={
                "Operation": "HOG extraction and visualization",
                "Orientations": orientations,
                "Pixels per cell": pixels_per_cell,
                "Cells per block": cells_per_block,
                "Descriptor length": fd.size,
                "Output mode": output.mode,
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
