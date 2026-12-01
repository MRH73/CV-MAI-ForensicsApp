"""Tool that sharpens an image with a configurable unsharp mask.

The filter adds fine details back after blurring the image. Radius controls the
detail size to sharpen, while amount controls how strongly those details show.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from skimage.filters import unsharp_mask

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult


class _ImageSharpeningDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.radius: tk.StringVar
        self.amount: tk.StringVar
        self.result: tuple[float, float] | None = None

        super().__init__(parent, title="Image sharpening")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.radius = tk.StringVar(value="1.0")
        self.amount = tk.StringVar(value="1.0")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Radius controls how far from each pixel the blur looks for sharp details.
        ttk.Label(frame, text="Radius (0.1-5.0):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.radius, width=10).grid(
            row=0, column=1, sticky="w", pady=(0, 10)
        )

        # Amount controls how strongly the sharp details are added back to the image.
        ttk.Label(frame, text="Amount (0.0-5.0):").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.amount, width=10).grid(
            row=1, column=1, sticky="w"
        )

        return frame

    def validate(self) -> bool:
        try:
            radius = float(self.radius.get())
            amount = float(self.amount.get())

            if not 0.1 <= radius <= 5.0 or not 0.0 <= amount <= 5.0:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Radius must be between 0.1 and 5.0.\n"
                "Amount must be between 0.0 and 5.0.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = (float(self.radius.get()), float(self.amount.get()))


class ImageSharpeningTool(ForensicsTool):
    tool_id = "image_sharpening"
    title = "Image sharpening"
    category = "Sharpening"
    description = "Sharpen the working image with configurable radius and amount."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ImageSharpeningDialog(parent)

        if dialog.result is None:
            return None

        radius, amount = dialog.result

        # Work from current and normalize RGB values from 0-255 to 0-1.
        rgb_image = np.asarray(document.current.convert("RGB"), dtype=np.float32) / 255.0

        # Apply skimage unsharp_mask to each channel so red, green, and blue
        # are sharpened separately without mixing their color values.
        output_array = np.stack(
            [
                unsharp_mask(
                    rgb_image[:, :, channel],
                    radius=radius,
                    amount=amount,
                    preserve_range=True,
                )
                for channel in range(3)
            ],
            axis=-1,
        )
        output = Image.fromarray(
            (np.clip(output_array, 0, 1) * 255).astype(np.uint8), mode="RGB"
        )

        return ToolResult(
            image=output,
            message="Applied image sharpening successfully.",
            details={
                "Operation": "Image sharpening",
                "Radius": radius,
                "Amount": amount,
                "Output mode": output.mode,
            },
        )
