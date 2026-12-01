"""Tool that extracts HOG features and displays their gradient visualization."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from skimage import exposure, feature

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult

ORIENTATIONS = (2, 4, 6, 8, 9, 12, 16)


class _HOGExtractionDialog(simpledialog.Dialog):
    """Request HOG settings for extraction and visualization."""

    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        self.orientations: tk.StringVar
        self.cell_rows: tk.StringVar
        self.cell_columns: tk.StringVar
        self.block_rows: tk.StringVar
        self.block_columns: tk.StringVar
        self.image_size = image_size
        self.result: tuple[int, tuple[int, int], tuple[int, int]] | None = None

        super().__init__(parent, title="HOG extraction and visualization")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.orientations = tk.StringVar(value="9")
        self.cell_rows = tk.StringVar(value="6")
        self.cell_columns = tk.StringVar(value="6")
        self.block_rows = tk.StringVar(value="3")
        self.block_columns = tk.StringVar(value="3")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Orientations controls how many direction bins describe each cell.
        ttk.Label(frame, text="Orientations:").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Combobox(
            frame,
            textvariable=self.orientations,
            values=ORIENTATIONS,
            state="readonly",
            width=10,
        ).grid(row=0, column=1, sticky="w", pady=(0, 10))

        # Smaller cells keep finer details; larger cells summarize more pixels.
        ttk.Label(frame, text="Pixels per cell (rows):").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.cell_rows, width=10).grid(
            row=1, column=1, sticky="w", pady=(0, 10)
        )

        ttk.Label(frame, text="Pixels per cell (columns):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.cell_columns, width=10).grid(
            row=2, column=1, sticky="w", pady=(0, 10)
        )

        # Blocks group nearby cells to normalize local contrast and lighting changes.
        ttk.Label(frame, text="Cells per block (rows):").grid(
            row=3, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.block_rows, width=10).grid(
            row=3, column=1, sticky="w", pady=(0, 10)
        )

        ttk.Label(frame, text="Cells per block (columns):").grid(
            row=4, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.block_columns, width=10).grid(
            row=4, column=1, sticky="w", pady=(0, 10)
        )

        return frame

    def validate(self) -> bool:
        try:
            orientations = int(self.orientations.get())
            pixels_per_cell = (int(self.cell_rows.get()), int(self.cell_columns.get()))
            cells_per_block = (int(self.block_rows.get()), int(self.block_columns.get()))

            if orientations not in ORIENTATIONS:
                raise ValueError
            if any(value <= 0 for value in pixels_per_cell + cells_per_block):
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Select a listed orientation value.\n"
                "Cell and block dimensions must be positive integers.",
                parent=self,
            )
            return False

        # PIL reports (width, height), while HOG parameters use (rows, columns).
        min_height = pixels_per_cell[0] * cells_per_block[0]
        min_width = pixels_per_cell[1] * cells_per_block[1]
        if self.image_size[0] < min_width or self.image_size[1] < min_height:
            messagebox.showinfo(
                "Invalid input",
                f"The reference image must be at least {min_width} x {min_height} "
                "pixels to contain one HOG block with these settings.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = (
            int(self.orientations.get()),
            (int(self.cell_rows.get()), int(self.cell_columns.get())),
            (int(self.block_rows.get()), int(self.block_columns.get())),
        )


class HOGExtractionVisualizationTool(ForensicsTool):
    tool_id = "hog_extraction_visualization"
    title = "HOG extraction and visualization"
    category = "HOG"
    description = "Extract HOG features with configurable orientations, cells, and blocks."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _HOGExtractionDialog(parent, document.current.size)

        if dialog.result is None:
            return None

        orientations, pixels_per_cell, cells_per_block = dialog.result

        # Work from current and use RGB so channel_axis=2 always refers to color channels.
        image = np.asarray(document.current.convert("RGB"))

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

        return ToolResult(
            image=output,
            message="Extracted and visualized HOG features successfully.",
            details={
                "Operation": "HOG extraction and visualization",
                "Orientations": orientations,
                "Pixels per cell": pixels_per_cell,
                "Cells per block": cells_per_block,
                "Descriptor length": fd.size,
                "Output mode": output.mode,
            },
        )
