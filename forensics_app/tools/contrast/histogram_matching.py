"""Tool that matches the histogram of the current image to a reference image."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image
from skimage.exposure import match_histograms
import numpy as np

from forensics_app.core import ImageDocument
from forensics_app.ui.main_window import OPEN_TYPES
from ..base import ForensicsTool, ToolResult


class _HistogramMatchingDialog(simpledialog.Dialog):
    """Dialog window to select a reference image for histogram matching."""

    def __init__(self, parent: tk.Misc) -> None:
        self.reference_path: tk.StringVar
        self.result: str | None = None

        super().__init__(parent, title="Histogram Matching")

    def body(self, master: tk.Misc) -> tk.Widget:

        root = master.winfo_toplevel()
        root.resizable(True, True)
        master.pack(fill="both", expand=True)

        self.reference_path = tk.StringVar(value="")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        # Reference Image
        ttk.Label(frame, text="Reference image:").grid(
            row=0, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.reference_path, state="readonly", width=40).grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Button(frame, text="Open image", command=self._choose_reference).grid(
            row=0, column=2, padx=(10, 0)
        )

        return frame

    def _choose_reference(self) -> None:
        path = filedialog.askopenfilename(
            title="Select reference image", filetypes=OPEN_TYPES, parent=self
        )
        if path:
            self.reference_path.set(path)

    def validate(self) -> bool:
        if not self.reference_path.get():
            messagebox.showinfo(
                "Missing reference",
                "Select a reference image.",
                parent=self,
            )
            return False
        return True

    def apply(self) -> None:
        self.result = self.reference_path.get()


class HistogramMatchingTool(ForensicsTool):
    """Tool that matches the histogram of the current image to a reference image."""

    tool_id = "histogram_matching"
    title = "Histogram Matching"
    category = "Contrast"
    description = "Modifies the current image so its histogram matches a reference image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        source = document.current

        dialog = _HistogramMatchingDialog(parent)

        if dialog.result is None:
            return None

        reference_path = dialog.result

        # Load reference image
        try:
            with Image.open(reference_path) as ref_img:
                # Force both source and reference to share the exact same base color mode
                if source.mode in ("RGBA", "RGB"):
                    source_work = source.convert("RGB")
                    reference = ref_img.convert("RGB")
                else:
                    source_work = source.convert("L")
                    reference = ref_img.convert("L")
        except Exception as e:
            messagebox.showerror(
                "Image Error",
                f"Failed to load reference image: {e}",
                parent=parent,
            )
            return None

        # Convert to numpy arrays
        source_array = np.array(source_work)
        reference_array = np.array(reference)

        # Apply histogram matching
        matched_array = match_histograms(source_array, reference_array)

        # Convert back to Pillow Image
        output = Image.fromarray(matched_array.astype(np.uint8), mode=source_work.mode)

        return ToolResult(
            image=output,
            message="Matched image histogram successfully.",
            details={
                "Output mode": output.mode,
                "Source": Path(document.path).name if document.path else "None",
                "Reference": Path(reference_path).name
            },
        )
