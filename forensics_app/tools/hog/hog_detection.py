"""Tool that locates a reference in a target image by comparing HOG features."""

from __future__ import annotations  # noqa: I001

from pathlib import Path
from typing import Any, Callable
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw
from skimage import feature

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.core.formats import OPEN_TYPES
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog

ORIENTATIONS = (2, 4, 6, 8, 9, 12, 16)
METHODS = ("Euclidean distance", "Dot product")



class HOGDetectionTool(ForensicsTool):
    tool_id = "hog_detection"
    title = "HOG sliding-window search"
    category = "Features & Matching"
    description = "Use the current image and find it in a target image."
    keywords = (
        "hog",
        "histogram of oriented gradients",
        "sliding window",
        "object detection",
        "template search",
        "reference matching",
    )
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the HOG sliding-window dialog on the UI thread; ``None`` on cancel."""
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None
        reference = document.current

        # PIL reports (width, height); HOG parameters use (rows, columns).
        ref_width, ref_height = reference.size

        fields: list[FieldSpec] = [
            FieldSpec(
                name="orientations",
                label="Orientations",
                kind="choice",
                default="16",
                choices=tuple(str(value) for value in ORIENTATIONS),
                hint="Number of direction bins describing each cell.",
            ),
            FieldSpec(
                name="cell_rows",
                label="Pixels per cell (rows)",
                kind="int",
                default=8,
                min_val=1,
            ),
            FieldSpec(
                name="cell_columns",
                label="Pixels per cell (columns)",
                kind="int",
                default=8,
                min_val=1,
            ),
            FieldSpec(
                name="block_rows",
                label="Cells per block (rows)",
                kind="int",
                default=2,
                min_val=1,
            ),
            FieldSpec(
                name="block_columns",
                label="Cells per block (columns)",
                kind="int",
                default=2,
                min_val=1,
            ),
            FieldSpec(
                name="target_path",
                label="Target image",
                kind="file",
                required=True,
                must_exist=True,
                filetypes=OPEN_TYPES,
                hint="The current image is the reference; pick a target to search.",
            ),
            FieldSpec(
                name="step_size",
                label="Search step (pixels)",
                kind="int",
                default=32,
                min_val=1,
                hint="A smaller step checks more positions but takes longer.",
            ),
            FieldSpec(
                name="method",
                label="Comparison method",
                kind="choice",
                default=METHODS[0],
                choices=METHODS,
                hint="Euclidean distance selects the minimum score; dot product selects the maximum.",
            ),
        ]

        def validate(values: dict[str, Any]) -> str | None:
            # The reference HOG block must fit inside the reference image.
            min_height = int(values["cell_rows"]) * int(values["block_rows"])
            min_width = int(values["cell_columns"]) * int(values["block_columns"])
            if ref_width < min_width or ref_height < min_height:
                return (
                    f"The reference image must be at least {min_width} x {min_height} "
                    "pixels to contain one HOG block with these settings."
                )

            # Read the target before closing the dialog so invalid files can be replaced.
            target_path = str(values["target_path"])
            try:
                with Image.open(target_path) as target:
                    target.load()
                    target_size = target.size
            except (OSError, ValueError, Image.DecompressionBombError):
                return "The target file could not be read as an image."

            # The reference sets the window size and must fit inside the target.
            if ref_width > target_size[0] or ref_height > target_size[1]:
                return "The target image must be at least as wide and tall as the reference."

            return None

        dialog = ToolFormDialog(
            parent,
            title="HOG sliding-window search",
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
            "target_path": str(values["target_path"]),
            "step_size": int(values["step_size"]),
            "method": str(values["method"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        """Worker-thread entry point; performs no UI interaction."""
        reference = document.current
        if reference is None:
            raise ValueError("No image loaded.")

        orientations = int(params["orientations"])
        pixels_per_cell = tuple(params["pixels_per_cell"])
        cells_per_block = tuple(params["cells_per_block"])
        target_path = str(params["target_path"])
        step_size = int(params["step_size"])
        method = str(params["method"])

        with Image.open(target_path) as target_image:
            target = target_image.convert("RGB")

        # Recheck the target size in case the file changed after validating the dialog.
        if reference.width > target.width or reference.height > target.height:
            raise ValueError("The target image must be at least as wide and tall as the reference.")

        # Convert both images the same way so their HOG descriptors can be compared.
        template = np.asarray(reference.convert("RGB"))
        img = np.asarray(target.convert("RGB"))
        window_height, window_width = template.shape[:2]

        # Use identical settings for the reference and every target window.
        # L2-Hys normalizes local contrast and limits dominant histogram values.
        # transform_sqrt=False keeps the slide's default lighting preprocessing.
        # feature_vector=True produces a flat descriptor for norm and dot comparisons.
        # channel_axis=-1 identifies the RGB channels. visualize=False avoids generating
        # unused drawings during detection; it does not change the HOG descriptor.
        hog_options = {
            "orientations": orientations,
            "pixels_per_cell": pixels_per_cell,
            "cells_per_block": cells_per_block,
            "block_norm": "L2-Hys",
            "visualize": False,
            "transform_sqrt": False,
            "feature_vector": True,
            "channel_axis": -1,
        }

        # The reference HOG is used for matching only and is never displayed.
        tmpl_fd = feature.hog(template, **hog_options)

        # Include the last valid position even when the step does not land on the border.
        # Equal-sized reference and target images still produce one search window.
        last_row = img.shape[0] - window_height
        last_column = img.shape[1] - window_width
        rows = list(range(0, last_row + 1, step_size))
        columns = list(range(0, last_column + 1, step_size))
        if rows[-1] != last_row:
            rows.append(last_row)
        if columns[-1] != last_column:
            columns.append(last_column)

        total_rows = len(rows)
        best_position = (0, 0)
        best_score = float("inf") if method == "Euclidean distance" else float("-inf")

        # Follow the slide's sliding-window comparison, keeping only the chosen method's best match.
        for i_idx, i in enumerate(rows):
            for j in columns:
                window_slice = img[i:i + window_height, j:j + window_width]
                img_fd = feature.hog(window_slice, **hog_options)

                if method == "Euclidean distance":
                    score = float(np.linalg.norm(tmpl_fd - img_fd))
                    better_match = score < best_score
                else:
                    score = float(np.dot(img_fd, tmpl_fd))
                    better_match = score > best_score

                if better_match:
                    best_score = score
                    best_position = (j, i)

            if progress:
                progress(
                    f"HOG sliding-window search: row {i_idx + 1}/{total_rows}",
                    i_idx / total_rows,
                )

        x, y = best_position
        score = best_score

        # Draw the slide's red rectangle on the target, preserving the reference and undo history.
        output = target.copy()
        draw = ImageDraw.Draw(output)
        draw.rectangle(
            (x, y, x + reference.width - 1, y + reference.height - 1),
            outline="red", width=2,
        )

        if progress:
            progress("HOG sliding-window search complete.", 1.0)

        return ToolResult(
            image=output,
            message="Completed HOG sliding-window search successfully.",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"HOG Match — {Path(target_path).name}",
                    image=output,
                    kind="figure",
                    subtitle=f"{method}: {score:.4f} at ({x}, {y})",
                    promotable=True,
                ),
            ),
            legend=(LegendItem("Best HOG match", "#EF4444"),),
            highlights={
                "Method": method,
                "Score": f"{score:.4f}",
                "Position": f"({x}, {y})",
            },
            details={
                "Operation": "HOG detection",
                "Target": Path(target_path).name,
                "Comparison method": method,
                "Score": f"{score:.4f}",
                "Position (x, y)": (x, y),
                "Window size": reference.size,
                "Search step": step_size,
                "Orientations": orientations,
                "Pixels per cell": pixels_per_cell,
                "Cells per block": cells_per_block,
                "Output mode": output.mode,
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
