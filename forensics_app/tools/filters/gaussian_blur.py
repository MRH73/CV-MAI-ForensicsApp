"""Tool that smooths an image with a configurable Gaussian blur.

The filter averages nearby pixels using a Gaussian distribution. A larger sigma
uses a wider area, which removes more noise but also softens more image detail.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from skimage.filters import gaussian

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _GaussianBlurDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.sigma: tk.StringVar
        self.result: float | None = None

        super().__init__(parent, title="Gaussian blur")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.sigma = tk.StringVar(value="1.0")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Sigma controls how much the image is smoothed before it is returned.
        ttk.Label(frame, text="Sigma (0.1-5.0):").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.sigma, width=10).grid(
            row=0, column=1, sticky="w"
        )

        return frame

    def validate(self) -> bool:
        try:
            sigma = float(self.sigma.get())
            if not 0.1 <= sigma <= 5.0:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Sigma must be a number between 0.1 and 5.0.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = float(self.sigma.get())


class GaussianBlurTool(ForensicsTool):
    tool_id = "gaussian_blur"
    title = "Gaussian blur"
    category = "Filters"
    description = "Smooth the working image with a configurable Gaussian sigma."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _GaussianBlurDialog(parent)

        if dialog.result is None:
            return None

        # Work from current
        rgb_image = np.asarray(document.current.convert("RGB"))

        # channel_axis keeps red, green, and blue separate while each one is blurred.
        output_array = gaussian(rgb_image, sigma=dialog.result, channel_axis=-1)
        output = Image.fromarray(
            (np.clip(output_array, 0, 1) * 255).astype(np.uint8), mode="RGB"
        )

        return ToolResult(
            image=output,
            message="Applied Gaussian blur successfully.",
            details={"Operation": "Gaussian blur", "Sigma": dialog.result, "Output mode": output.mode},
        )
