"""Tool that stretches the image histogram between specified percentiles."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image
from skimage.exposure import rescale_intensity
import numpy as np

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult


class _ContrastStretchingDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.lower_percentile: tk.StringVar
        self.upper_percentile: tk.StringVar
        self.result: tuple[float, float] | None = None

        super().__init__(parent, title="Contrast Stretching")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.lower_percentile = tk.StringVar(value="5")
        self.upper_percentile = tk.StringVar(value="95")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Lower percentile
        ttk.Label(frame, text="Lower percentile (%):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.lower_percentile, width=10).grid(
            row=0, column=1, sticky="w", pady=(0, 10)
        )

        # Upper percentile
        ttk.Label(frame, text="Upper percentile (%):").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.upper_percentile, width=10).grid(
            row=1, column=1, sticky="w"
        )

        return frame

    def validate(self) -> bool:
        try:
            lp = float(self.lower_percentile.get())
            up = float(self.upper_percentile.get())

            if not 0 <= lp < up <= 100:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Lower and upper percentiles should be between 0 and 100, "
                "and upper percentile must be strictly greater than lower percentile.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:
        self.result = (float(self.lower_percentile.get()), float(self.upper_percentile.get()))


class ContrastStretchingTool(ForensicsTool):
    """Tool that stretches image contrast based on calculated intensity percentiles."""

    tool_id = "contrast_stretching"
    title = "Contrast stretching"
    category = "Contrast"
    description = "Stretches the image histogram between specified percentiles."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        dialog = _ContrastStretchingDialog(parent)

        if dialog.result is None:
            return None

        lower_percentile, upper_percentile = dialog.result
        image = document.current
        img_array = np.array(image)

        # Compute threshold pixel values corresponding to the chosen percentiles
        lp_value, up_value = np.percentile(img_array, (lower_percentile, upper_percentile))

        # Rescale image intensities to span the full 0-255 range based on percentiles
        output = rescale_intensity(img_array, in_range=(lp_value, up_value), out_range=(0, 255))
        output = Image.fromarray(output.astype(np.uint8), mode=image.mode)

        return ToolResult(
            image=output,
            message="Stretched the image contrast successfully.",
            details={"Output mode": output.mode,
                     "Lower percentile": f"{lower_percentile: .2f}",
                     "Upper percentile": f"{upper_percentile: .2f}"
                     },
        )
