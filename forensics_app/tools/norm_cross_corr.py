"""
Tool that computes normalized cross-correlation between the current image
and a selected template image.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk, messagebox

from PIL import Image
from skimage.feature import match_template
import numpy as np

from forensics_app.core import ImageDocument
from forensics_app.ui.main_window import OPEN_TYPES
from .base import ForensicsTool, ToolResult


class _NormCrossCorrelationDialog(simpledialog.Dialog):
    """Modal dialog window to request parameters for normalized cross-correlation"""

    def __init__(self, parent: tk.Misc) -> None:
        self.template: tk.StringVar
        self.result: str | None = None

        super().__init__(parent, title="Normalized cross-correlation")

    def body(self, master: tk.Misc) -> tk.Widget:

        root = master.winfo_toplevel()
        root.resizable(True, True)

        master.pack(fill="both", expand=True)

        self.template = tk.StringVar(value="")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        frame.columnconfigure(1, weight=1)

        # Template Image
        ttk.Label(frame, text="Template image:").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.template, state="readonly", width=40).grid(
            row=0, column=1, sticky="ew", pady=(0, 10)
        )
        ttk.Button(frame, text="Open image", command=self._choose_template).grid(
            row=0, column=2, padx=(10, 0), pady=(0, 10)
        )

        return frame

    def _choose_template(self) -> None:
        path = filedialog.askopenfilename(
            title="Select template image", filetypes=OPEN_TYPES, parent=self
        )
        if path:
            self.template.set(path)

    def validate(self) -> bool:

        if not self.template.get():
            messagebox.showinfo(
                "Missing template",
                "Select a template image.",
                parent=self
            )
            return False

        return True

    def apply(self) -> None:
        self.result = self.template.get()


class NormCrossCorrelationTool(ForensicsTool):
    """
    Computes normalized cross-correlation between the current image
    and a selected template image.
    """

    tool_id = "normalized_cross_correlation"
    title = "Normalized Cross-Correlation"
    category = "Template matching"
    description = ("Compute normalized cross-correlation between the current "
                   "working image and a selected template image.")

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:

        assert document.current is not None

        dialog = _NormCrossCorrelationDialog(parent)

        if dialog.result is None:
            return None

        template_path = dialog.result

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

        # match_template returns a matrix with values in [-1,1]
        correlation = match_template(source_array, template_array, pad_input=True)

        # Convert range [-1,1] to [0, 255] uint8
        normalized = ((correlation + 1.0) / 2.0 * 255.0).astype("uint8")

        output = Image.fromarray(normalized, mode="L")

        return ToolResult(
            image=output,
            message="Applied normalized cross-correlation",
            details={
                "Operation": "Normalized Cross-Correlation ",
                "Source": Path(document.path).name if document.path else "None",
                "Template": Path(template_path).name,
                "Output mode": output.mode
            }
        )
