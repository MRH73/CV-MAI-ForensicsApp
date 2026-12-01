"""Tool that locates a reference in a target image by comparing HOG features."""

from __future__ import annotations  # noqa: I001

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageDraw
from skimage import feature

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult
from forensics_app.ui.main_window import OPEN_TYPES

ORIENTATIONS = (2, 4, 6, 8, 9, 12, 16)
METHODS = ("Euclidean distance", "Dot product")


class _HOGDetectionDialog(simpledialog.Dialog):
    """Request HOG settings, a target image, and a search method."""

    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        self.orientations: tk.StringVar
        self.cell_rows: tk.StringVar
        self.cell_columns: tk.StringVar
        self.block_rows: tk.StringVar
        self.block_columns: tk.StringVar
        self.target: tk.StringVar
        self.step_size: tk.StringVar
        self.method: tk.StringVar
        self.image_size = image_size
        self.result: tuple[int, tuple[int, int], tuple[int, int], str, int, str] | None = None

        super().__init__(parent, title="HOG detection")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.orientations = tk.StringVar(value="16")
        self.cell_rows = tk.StringVar(value="8")
        self.cell_columns = tk.StringVar(value="8")
        self.block_rows = tk.StringVar(value="2")
        self.block_columns = tk.StringVar(value="2")
        self.target = tk.StringVar(value="")
        self.step_size = tk.StringVar(value="32")
        self.method = tk.StringVar(value="Euclidean distance")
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

        # Use the current image as the reference, then select a target like in masking.
        ttk.Label(frame, text="Use the current image as the reference.").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )
        ttk.Label(frame, text="Target image:").grid(
            row=6, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.target, state="readonly", width=40).grid(
            row=6, column=1, sticky="w", pady=(0, 10)
        )
        ttk.Button(frame, text="Open image", command=self._choose_target).grid(
            row=6, column=2, padx=(10, 0), pady=(0, 10)
        )

        # A smaller step checks more positions, but takes longer to search the target.
        ttk.Label(frame, text="Search step (pixels):").grid(
            row=7, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.step_size, width=10).grid(
            row=7, column=1, sticky="w", pady=(0, 10)
        )

        # Euclidean distance selects the minimum score; dot product selects the maximum.
        ttk.Label(frame, text="Comparison method:").grid(
            row=8, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Combobox(
            frame,
            textvariable=self.method,
            values=METHODS,
            state="readonly",
            width=22,
        ).grid(row=8, column=1, sticky="w")

        return frame

    def _choose_target(self) -> None:
        path = filedialog.askopenfilename(
            title="Select target image", filetypes=OPEN_TYPES, parent=self
        )
        if path:
            self.target.set(path)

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

        try:
            step_size = int(self.step_size.get())
            if step_size <= 0:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Search step must be a positive integer.",
                parent=self,
            )
            return False

        if self.method.get() not in METHODS:
            messagebox.showinfo(
                "Invalid input",
                "Select Euclidean distance or Dot product.",
                parent=self,
            )
            return False

        if not self.target.get():
            messagebox.showinfo(
                "Missing target",
                "Select a target image.",
                parent=self,
            )
            return False

        # Read the image before closing the dialog, so invalid files can be replaced.
        try:
            with Image.open(self.target.get()) as target:
                target.load()
                target_size = target.size
        except (OSError, ValueError, Image.DecompressionBombError):
            messagebox.showinfo(
                "Image Error",
                "The target file could not be read as an image.",
                parent=self,
            )
            return False

        # The reference sets the window size and must fit inside the target.
        if self.image_size[0] > target_size[0] or self.image_size[1] > target_size[1]:
            messagebox.showinfo(
                "Size error",
                "The target image must be at least as wide and tall as the reference.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = (
            int(self.orientations.get()),
            (int(self.cell_rows.get()), int(self.cell_columns.get())),
            (int(self.block_rows.get()), int(self.block_columns.get())),
            self.target.get(),
            int(self.step_size.get()),
            self.method.get(),
        )


class HOGDetectionTool(ForensicsTool):
    tool_id = "hog_detection"
    title = "HOG detection"
    category = "HOG"
    description = "Use the current image and find it in a target image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None
        reference = document.current

        dialog = _HOGDetectionDialog(parent, reference.size)

        if dialog.result is None:
            return None

        orientations, pixels_per_cell, cells_per_block, target_path, step_size, method = dialog.result
        with Image.open(target_path) as target_image:
            target = target_image.convert("RGB")

        # Recheck the target size in case the file changed after validating the dialog.
        if reference.width > target.width or reference.height > target.height:
            raise ValueError("The target image must be at least as wide and tall as the reference.")

        # Convert both images the same way so their HOG descriptors can be compared.
        template = np.asarray(reference.convert("RGB"))
        img = np.asarray(target.convert("RGB"))
        size_window_x, size_window_y = template.shape[:2]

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
        last_row = img.shape[0] - size_window_x
        last_column = img.shape[1] - size_window_y
        rows = list(range(0, last_row + 1, step_size))
        columns = list(range(0, last_column + 1, step_size))
        if rows[-1] != last_row:
            rows.append(last_row)
        if columns[-1] != last_column:
            columns.append(last_column)

        best_position = (0, 0)
        best_score = float("inf") if method == "Euclidean distance" else float("-inf")

        # Follow the slide's sliding-window comparison, keeping only the chosen method's best match.
        for i in rows:
            for j in columns:
                window_slice = img[i:i + size_window_x, j:j + size_window_y]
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

        x, y = best_position
        score = best_score

        # Draw the slide's red rectangle on the target, preserving the reference and undo history.
        output = target.copy()
        draw = ImageDraw.Draw(output)
        draw.rectangle(
            (x, y, x + reference.width - 1, y + reference.height - 1),
            outline="red", width=2,
        )

        return ToolResult(
            image=output,
            message="Completed HOG detection successfully.",
            details={
                "Operation": "HOG detection",
                "Target": Path(target_path).name,
                "Comparison method": method,
                "Score": score,
                "Position (x, y)": (x, y),
                "Window size": reference.size,
                "Search step": step_size,
                "Orientations": orientations,
                "Pixels per cell": pixels_per_cell,
                "Cells per block": cells_per_block,
                "Output mode": output.mode,
            },
        )
