"""Tool that smooths an image with a configurable median filter.

The filter replaces each pixel with the median value of its nearby pixels. A
larger kernel removes more isolated noise but can remove small image details.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from skimage.filters import median

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _MedianFilterDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        self.kernel_size: tk.StringVar
        self.image_size = image_size
        self.result: int | None = None

        super().__init__(parent, title="Median filter")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.kernel_size = tk.StringVar(value="3")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Only odd kernel sizes keep one pixel as the centre of the filter area, So we give options to only odd kernels
        ttk.Label(frame, text="Kernel size:").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Combobox(
            frame,
            textvariable=self.kernel_size,
            values=("3", "5", "7", "9"),
            state="readonly",
            width=8,
        ).grid(row=0, column=1, sticky="w")

        return frame

    def validate(self) -> bool:
        try:
            kernel_size = int(self.kernel_size.get())

            if kernel_size not in (3, 5, 7, 9): # Validation for good practice but not necessary
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Kernel size must be 3, 5, 7, or 9.",
                parent=self,
            )
            return False

        # The kernel must fit inside both image dimensions.
        if kernel_size > min(self.image_size): # Min(height,width)
            messagebox.showinfo(
                "Invalid input",
                f"Kernel size must not be larger than the image size {self.image_size}.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = int(self.kernel_size.get())


class MedianFilterTool(ForensicsTool):
    tool_id = "median_filter"
    title = "Median filter"
    category = "Filters"
    description = "Reduce isolated noise with a configurable median filter size."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _MedianFilterDialog(parent, document.current.size)

        if dialog.result is None:
            return None

        # Work from current
        rgb_image = np.asarray(document.current.convert("RGB"))

        # footprint defines the square neighbourhood used to find each channel median. Kernel * Kernel
        footprint = np.ones((dialog.result, dialog.result), dtype=bool)
        output_array = np.stack(
            [median(rgb_image[:, :, channel], footprint=footprint) for channel in range(3)], # 3 channels
            axis=-1,
        )
        output = Image.fromarray(output_array, mode="RGB")

        return ToolResult(
            image=output,
            message="Applied median filter successfully.",
            details={
                "Operation": "Median filter",
                "Kernel size": f"{dialog.result} x {dialog.result}",
                "Output mode": output.mode,
            },
        )
