"""
Tool that extracts image descriptors using ORB or SIFT
and marks the detected keypoints with red circles on the grayscale image.
"""

from __future__ import annotations  # noqa: I001

import math
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import color, feature

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, ToolResult

try:  # Darkroom theme styling; degrade gracefully when unavailable.
    from forensics_app.ui.theme import apply_theme
except Exception:  # pragma: no cover - defensive import guard
    apply_theme = None  # type: ignore[assignment]


class _DescriptorExtractionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, dict[str, int | float]] | None = None
        super().__init__(parent, title="Descriptor extraction")

    def _apply_darkroom_theme(self) -> None:
        """Apply Precision Forensic Darkroom styling gracefully; never break tests."""
        try:
            if apply_theme is not None:
                apply_theme(self)
        except Exception:
            pass

    def body(self, master: tk.Misc) -> tk.Widget:
        self.method = tk.StringVar(value="ORB")
        self.n_keypoints = tk.StringVar(value="200")
        self.n_octaves = tk.StringVar(value="8")
        self.n_scales = tk.StringVar(value="3")
        self.sigma_min = tk.StringVar(value="1.6")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Method:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        method_input = ttk.Combobox(
            frame, textvariable=self.method, values=("ORB", "SIFT"), state="readonly"
        )
        method_input.grid(row=0, column=1, pady=(0, 10))
        method_input.bind("<<ComboboxSelected>>", self._update_fields)

        # ORB controls the maximum number of keypoints to keep.
        ttk.Label(frame, text="ORB n_keypoints (integer >= 1):").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        self.orb_entry = ttk.Entry(frame, textvariable=self.n_keypoints)
        self.orb_entry.grid(row=1, column=1, pady=(0, 10))

        # SIFT controls resolution levels, scales.
        self.sift_entries = []
        fields = (
            ("SIFT n_octaves (integer >= 1):", self.n_octaves),
            ("SIFT n_scales (integer >= 1):", self.n_scales),
            ("SIFT sigma_min (>= 1):", self.sigma_min),
        )
        for row, (label, variable) in enumerate(fields, start=2):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
            entry = ttk.Entry(frame, textvariable=variable)
            entry.grid(row=row, column=1, pady=(0, 10))
            self.sift_entries.append(entry)

        self._update_fields()
        self._apply_darkroom_theme()
        return method_input

    def _update_fields(self, event=None) -> None:
        # Only enable the settings used by the selected method.
        use_orb = self.method.get() == "ORB"
        self.orb_entry.configure(state="normal" if use_orb else "disabled")
        for entry in self.sift_entries:
            entry.configure(state="disabled" if use_orb else "normal")

    def validate(self) -> bool:
        try:
            if self.method.get() == "ORB":
                if int(self.n_keypoints.get()) <= 0:
                    raise ValueError
            elif self.method.get() == "SIFT":
                if int(self.n_octaves.get()) <= 0 or int(self.n_scales.get()) <= 0:
                    raise ValueError
                sigma = float(self.sigma_min.get())
                # The default SIFT upsampling needs sigma_min to be at least 1.
                if not math.isfinite(sigma) or sigma < 1:
                    raise ValueError
            else:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Select ORB or SIFT. Counts must be positive integers.\n"
                "SIFT sigma_min must be a finite number of at least 1.",
                parent=self,
            )
            return False
        return True

    def apply(self) -> None:
        # Read only the active fields, so unused settings do not affect the result.
        if self.method.get() == "ORB":
            parameters = {"n_keypoints": int(self.n_keypoints.get())}
        else:
            parameters = {
                "n_octaves": int(self.n_octaves.get()),
                "n_scales": int(self.n_scales.get()),
                "sigma_min": float(self.sigma_min.get()),
            }
        self.result = (self.method.get(), parameters)


class DescriptorExtractionTool(ForensicsTool):
    tool_id = "descriptor_extraction"
    title = "Keypoint descriptors (ORB / SIFT)"
    category = "Features & Matching"
    description = "Extract ORB or SIFT descriptors and visualize the detected keypoints."
    keywords = (
        "orb",
        "sift",
        "keypoint descriptors",
        "feature extraction",
        "binary descriptors",
        "local features",
    )
    tool_kind = "overlay"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None
        dialog = _DescriptorExtractionDialog(parent)
        if dialog.result is None:
            return None
        method, parameters = dialog.result

        # Very small images do not provide enough neighbours for these detectors.
        if min(document.current.size) < 7:
            return ToolResult(message="Use an image at least 7 x 7 pixels for descriptors.")

        # Use the same grayscale image for extraction and display.
        image = np.asarray(document.current.convert("RGB"))
        grayscale = color.rgb2gray(image)
        if method == "ORB":
            extractor = feature.ORB(**parameters)
        else:
            extractor = feature.SIFT(**parameters)

        # Detect the positions and calculate a descriptor for each point.
        try:
            extractor.detect_and_extract(grayscale)
        except RuntimeError as error:
            # An image without enough contrast may not contain any features.
            if "found no features" not in str(error):
                raise
            return ToolResult(
                message="No keypoints found. Try an image with more detail or contrast.",
                details={"Method": method, **parameters, "Keypoints": 0},
            )

        keypoints = extractor.keypoints
        descriptors = extractor.descriptors
        if len(keypoints) == 0:
            return ToolResult(
                message="No keypoints found. Try an image with more detail or contrast.",
                details={"Method": method, **parameters, "Keypoints": 0},
            )

        # Draw the keypoint positions, not the descriptor values.
        # Descriptors are calculated here; Results only shows their dimensions.
        output = self._visualize(grayscale, keypoints)
        return ToolResult(
            image=output,
            message="Extracted descriptors successfully.",
            output_kind="overlay",
            details={
                "Method": method, **parameters,
                "Keypoints": len(keypoints),
                "Descriptor shape": descriptors.shape,
            },
        )

    def _visualize(self, grayscale: np.ndarray, keypoints: np.ndarray) -> Image.Image:
        # Keep the original size so the drawing fits the current image.
        height, width = grayscale.shape
        figure = Figure(figsize=(width / 100, height / 100), dpi=100)
        axes = figure.add_axes((0, 0, 1, 1))
        axes.imshow(grayscale, cmap="gray", vmin=0, vmax=1)
        axes.axis("off")

        # Swap row and column to draw the points at the correct positions.
        axes.scatter(keypoints[:, 1], keypoints[:, 0], facecolors="none", edgecolors="r")

        # The background stays gray; color channels are only needed for the red circles.
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba()
        ).convert("RGB")
