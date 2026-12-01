"""
Tool that detects image corners using FAST or Harris
and shows the response map or corners on the grayscale image.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import color, feature

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool, LegendItem, ToolResult

try:  # Darkroom theme styling; degrade gracefully when unavailable.
    from forensics_app.ui.theme import apply_theme
except Exception:  # pragma: no cover - defensive import guard
    apply_theme = None  # type: ignore[assignment]


class _CornerDetectionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, float | None, str] | None = None
        super().__init__(parent, title="Corner detection")

    def _apply_darkroom_theme(self) -> None:
        """Apply Precision Forensic Darkroom styling gracefully; never break tests."""
        try:
            if apply_theme is not None:
                apply_theme(self)
        except Exception:
            pass

    def body(self, master: tk.Misc) -> tk.Widget:
        self.method = tk.StringVar(value="FAST")
        self.threshold = tk.StringVar(value="0")
        self.output = tk.StringVar(value="Corners on image")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Choose which detector calculates the corner response.
        ttk.Label(frame, text="Method:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        method_input = ttk.Combobox(
            frame, textvariable=self.method, values=("FAST", "Harris"), state="readonly"
        )
        method_input.grid(row=0, column=1, pady=(0, 10))

        ttk.Label(frame, text="Output:").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        output_input = ttk.Combobox(
            frame, textvariable=self.output,
            values=("Corners on image", "Response map"), state="readonly",
        )
        output_input.grid(row=1, column=1, pady=(0, 10))
        output_input.bind("<<ComboboxSelected>>", self._update_fields)

        # Peak filtering only affects the circles, not the response map.
        ttk.Label(frame, text="Peak threshold (0-1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10)
        )
        self.threshold_entry = ttk.Entry(frame, textvariable=self.threshold)
        self.threshold_entry.grid(row=2, column=1)
        self._update_fields()
        self._apply_darkroom_theme()
        return method_input

    def _update_fields(self, event=None) -> None:
        state = "normal" if self.output.get() == "Corners on image" else "disabled"
        self.threshold_entry.configure(state=state)

    def validate(self) -> bool:
        try:
            if self.method.get() not in ("FAST", "Harris"):
                raise ValueError("Select FAST or Harris.")
            if self.output.get() not in ("Corners on image", "Response map"):
                raise ValueError("Select a listed output.")
            if self.output.get() == "Corners on image":
                try:
                    threshold = float(self.threshold.get())
                except ValueError:
                    raise ValueError("Peak threshold must be a number from 0 to 1.") from None
                # This also rejects NaN and infinity.
                if not 0 <= threshold <= 1:
                    raise ValueError("Peak threshold must be a number from 0 to 1.")
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        threshold = None
        if self.output.get() == "Corners on image":
            threshold = float(self.threshold.get())
        self.result = (self.method.get(), threshold, self.output.get())


class CornerDetectionTool(ForensicsTool):
    tool_id = "corner_detection"
    title = "Corner detection (FAST / Harris)"
    category = "Features & Matching"
    description = "Show FAST or Harris responses, or corners with a configurable peak threshold."
    keywords = (
        "corner detection",
        "fast",
        "harris",
        "corner response",
        "peaks",
        "keypoints",
        "response map",
    )
    tool_kind = "overlay"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _CornerDetectionDialog(parent)
        if dialog.result is None:
            return None
        method, threshold, output_mode = dialog.result

        # Use the same grayscale image for detection and display.
        image = np.asarray(document.current.convert("RGB"))
        grayscale = color.rgb2gray(image)
        if method == "FAST":
            response = feature.corner_fast(grayscale)
        else:
            response = feature.corner_harris(grayscale)

        # Show the raw detector response without filtering its peaks.
        # Even an image with no corners still has a response map to display.
        if output_mode == "Response map":
            return ToolResult(
                image=self._visualize(response),
                message="Displayed corner response map.",
                output_kind="overlay",
                details={"Method": method, "Output": output_mode},
            )

        # Higher thresholds remove weaker corners from the response map.
        points = feature.corner_peaks(response, threshold_rel=threshold)

        if len(points) == 0:
            return ToolResult(
                message="No corners found. Try a lower peak threshold or another image.",
                details={
                    "Method": method, "Output": output_mode,
                    "Peak threshold": threshold, "Corners": 0,
                },
            )

        output = self._visualize(grayscale, points)
        return ToolResult(
            image=output,
            message="Detected corners successfully.",
            output_kind="overlay",
            legend=(LegendItem("Corner", "#EF4444"),),
            details={
                "Method": method, "Output": output_mode,
                "Peak threshold": threshold, "Corners": len(points),
            },
        )

    # helper function to visualize the response or corners on the grayscale image

    def _visualize(self, image: np.ndarray, points: np.ndarray | None = None) -> Image.Image:
        # Match the image size and remove the plot margins.
        height, width = image.shape

        # convert to inches for plot coordinates.
        figure = Figure(figsize=(width / 100, height / 100), dpi=100)
        axes = figure.add_axes((0, 0, 1, 1))
        if points is None:
            # Let the response range set the colors, including negative Harris values.
            axes.imshow(image, cmap="viridis")
        else:
            axes.imshow(image, cmap="gray", vmin=0, vmax=1)
            # The plot uses (x, y), while points contain (row, column).
            axes.scatter(points[:, 1], points[:, 0], facecolors="none", edgecolors="r")
        axes.axis("off")

        # Color channels preserve the map colors or the red circles.
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba()
        ).convert("RGB")
