"""Tool that displays a histogram of an image."""

from __future__ import annotations

import tkinter as tk

from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ResultArtifact, ToolResult
from forensics_app.ui.theme import style_matplotlib_figure

CHANNEL_COLORS = {"R": "tab:red", "G": "tab:green", "B": "tab:blue"}


def create_histogram(image: Image.Image) -> Image.Image:
    """Generate an intensity histogram for grayscale or RGB images."""

    fig = Figure(figsize=(6, 4), layout="constrained")
    axes = fig.add_subplot()

    if image.mode in ("1", "L"):
        counts = image.convert("L").histogram()
        axes.plot(counts, color="tab:gray")
    else:
        # Separate image into red, green and blue bands and pair each with its corresponding plot color
        bands = image.convert("RGB").split()
        colors = [CHANNEL_COLORS[c] for c in "RGB"]
        channels = [(band.histogram(), color) for band, color in zip(bands, colors)]

        for counts, color in channels:
            axes.plot(counts, color=color)

    axes.set_xlim(0, 255)
    axes.set_ylim(0)
    axes.set_xlabel("Pixel Intensity")
    axes.set_ylabel("Frequency")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    style_matplotlib_figure(fig, axes)
    canvas.draw()
    plot_image = Image.frombuffer(
        "RGBA", canvas.get_width_height(), canvas.buffer_rgba()
    ).convert("RGB")

    return plot_image


class HistogramTool(ForensicsTool):
    tool_id = "histogram_visualization"
    title = "Image histogram"
    category = "Inspection & Color"
    tool_kind = "artifact"
    keywords = ("intensity", "rgb", "distribution", "chart")
    description = "Display a continuous histogram of an image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        assert document.current is not None
        output = create_histogram(document.current)
        return ToolResult(
            message="Generated image intensity histogram.",
            image=None,
            output_kind="artifact",
            artifacts=(ResultArtifact(
                title="Intensity Histogram",
                image=output,
                kind="chart",
                subtitle=f"{document.current.width} × {document.current.height} ({document.current.mode})",
                promotable=True,
            ),),
            details={"Operation": "Intensity histogram", "Mode": document.current.mode},
        )
