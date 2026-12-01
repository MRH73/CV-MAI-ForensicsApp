"""Tool that performs adaptive histogram equalization (CLAHE) on the image."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image
from skimage.exposure import equalize_adapthist
import numpy as np

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _CLAHEDialog(simpledialog.Dialog):

    def __init__(self, parent: tk.Misc) -> None:
        self.clip_limit: tk.StringVar
        self.result: float | None = None

        super().__init__(parent, title="Adaptive Histogram Equalization (CLAHE)")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.clip_limit = tk.StringVar(value="0.01")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Clip limit (0.0 - 1.0):").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.clip_limit, width=10).grid(
            row=0, column=1, sticky="w"
        )

        return frame

    def validate(self) -> bool:
        try:
            cl = float(self.clip_limit.get())

            if not 0.0 < cl <= 1.0:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Clip limit must be a number strictly greater than 0.0 and lower than 1.0.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = float(self.clip_limit.get())


class CLAHETool(ForensicsTool):
    """Tool that enhances local contrast using Adaptive Histogram Equalization (CLAHE)."""

    tool_id = "clahe"
    title = "Adaptive Histogram Equalization (CLAHE)"
    category = "Contrast"
    description = "Enhances local image contrast using CLAHE with a configurable clip limit."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        dialog = _CLAHEDialog(parent)

        if dialog.result is None:
            return None

        clip_limit = dialog.result
        image = document.current
        img_array = np.array(image)

        # Apply adaptive histogram equalization (returns a float64 array in [0.0, 1.0])
        output = equalize_adapthist(img_array, clip_limit=clip_limit)

        # Scale back to 0-255, cast to uint8, and preserve the original image mode
        output = Image.fromarray((output * 255).astype(np.uint8), mode=image.mode)

        return ToolResult(
            image=output,
            message="Applied adaptive histogram equalization successfully.",
            details={
                "Output mode": output.mode,
                "Clip limit": f"{clip_limit:.3f}",
            },
        )
