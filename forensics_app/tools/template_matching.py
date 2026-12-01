"""
Tool that performs template matching using normalized cross-correlation,
allowing template rotation and threshold-based visual highlight.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk, messagebox

from PIL import Image
from skimage.feature import match_template
from skimage import transform
import numpy as np

from forensics_app.core import ImageDocument
from forensics_app.ui.main_window import OPEN_TYPES
from .base import ForensicsTool, ToolResult


class _TemplateMatchingDialog(simpledialog.Dialog):
    """Modal dialog window to request parameters for template matching"""

    def __init__(self, parent: tk.Misc) -> None:
        self.angle: tk.StringVar
        self.threshold: tk.StringVar
        self.template: tk.StringVar
        self.result: tuple[int, int, str] | None = None

        super().__init__(parent, title="Template Matching Parameters")

    def body(self, master: tk.Misc) -> tk.Widget:

        root = master.winfo_toplevel()
        root.resizable(True, True)

        master.pack(fill="both", expand=True)

        self.angle = tk.StringVar(value="0")
        self.threshold = tk.StringVar(value="130")
        self.template = tk.StringVar(value="")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        frame.columnconfigure(1, weight=1)

        # Row 0: Rotation angle
        ttk.Label(frame, text="Rotation angle (0-360):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Spinbox(frame, from_=0, to=360, textvariable=self.angle, width=8).grid(
            row=0, column=1, sticky="w", pady=(0, 10)
        )

        # Row 1: Threshold
        ttk.Label(frame, text="Threshold (0-255):").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Spinbox(frame, from_=0, to=255, textvariable=self.threshold, width=8).grid(
            row=1, column=1, sticky="w", pady=(0, 10)
        )

        # Row 2: Template Image
        ttk.Label(frame, text="Template image:").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.template, state="readonly", width=40).grid(
            row=2, column=1, sticky="ew", pady=(0, 10)
        )
        ttk.Button(frame, text="Open image", command=self._choose_template).grid(
            row=2, column=2, padx=(10, 0), pady=(0, 10)
        )

        return frame

    def _choose_template(self) -> None:
        path = filedialog.askopenfilename(
            title="Select target image", filetypes=OPEN_TYPES, parent=self
        )
        if path:
            self.template.set(path)

    def validate(self) -> bool:
        try:
            threshold = int(self.threshold.get())
            if not 0 <= threshold <= 255:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Threshold must be an integer between 0 and 255.",
                parent=self
            )
            return False

        try:
            angle = int(self.angle.get())
            if not 0 <= angle <= 360:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Rotation angle must be an integer between 0 and 360.",
                parent=self
            )
            return False

        if not self.template.get():
            messagebox.showinfo(
                "Missing target",
                "Select a template image.",
                parent=self
            )
            return False

        return True

    def apply(self) -> None:
        self.result = (int(self.angle.get()), int(self.threshold.get()), self.template.get())


class TemplateMatchingTool(ForensicsTool):
    """
    Locates a template pattern inside the current working image using
    normalized cross-correlation and highlights matches above a given threshold.
    """

    tool_id = "template_matching"
    title = "Template matching"
    category = "Template matching"
    description = ("Finds a (rotated) template's pattern inside the current working image "
                   "using normalized cross-correlation and highlights matches above a given threshold.")

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:

        assert document.current is not None

        dialog = _TemplateMatchingDialog(parent)

        if dialog.result is None:
            return None

        angle, threshold, template_path = dialog.result

        # Convert target and foreground to RGBA to match color modes for Image.composite
        try:
            with Image.open(template_path) as template_image:
                template = template_image.convert("L")

        except Exception as e:
            messagebox.showerror(
                "Image Error",
                f"Failed to load image: {e}",
                parent=parent,
            )
            return None

        source_array = np.asarray(document.current.convert("L"))
        template_array = np.asarray(template)

        template_r = transform.rotate(template_array, angle, preserve_range=True)

        correlation = match_template(source_array, template_r, pad_input=True)

        mask = correlation > (threshold / 255.0)

        source_rgb = np.asarray(document.current.convert("RGB"))
        output = (source_rgb * 0.4).astype(np.uint8)
        output[mask] = [255, 0, 0]

        output = Image.fromarray(output, mode="RGB")

        return ToolResult(
            image=output,
            message="Applied template matching",
            details={
                "Operation": "Template Matching",
                "Rotation angle": angle,
                "Threshold": threshold,
                "Source": Path(document.path).name if document.path else "None",
                "Template": Path(template_path).name,
                "Output mode": output.mode
            }
        )
