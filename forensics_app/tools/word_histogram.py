"""
Tool that assigns the SIFT descriptors of the current image to their closest
visual word and shows the normalized histogram of visual words.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
import numpy as np
from PIL import Image
from skimage import feature
from sklearn.metrics import pairwise_distances_argmin

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import COLORS, style_matplotlib_figure
from .base import ForensicsTool, ResultArtifact, ToolResult
from .codebook_construction import (
    DEFAULT_FOLDER,
    DEFAULT_WORDS_PER_CLASS,
    MODEL_NAME,
    CodebookConstructionTool,
)


def _report(
    progress: Callable[[str, float | None], None] | None,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is not None:
        progress(message, fraction)


def collect_bovw_params(
    parent: tk.Misc,
    title: str,
    *,
    description: str = "",
    submit_label: str = "Run",
) -> dict[str, Any] | None:
    """Open a darkroom form dialog to choose a BoVW training folder and codebook mode."""

    def _validate(values: dict[str, Any]) -> str | None:
        folder = Path(values["folder"])
        if values["mode"] == "Load saved model" and not (folder / MODEL_NAME).is_file():
            return f"No {MODEL_NAME} in this folder. Build the model first."
        return None

    dialog = ToolFormDialog(
        parent,
        title,
        fields=[
            FieldSpec(
                name="folder",
                label="Training folder",
                kind="folder",
                default=str(DEFAULT_FOLDER),
                must_exist=True,
                hint="Folder containing class subfolders and saved codebook_model.npz.",
            ),
            FieldSpec(
                name="mode",
                label="Model",
                kind="choice",
                default="Load saved model",
                choices=("Load saved model", "Build and save model"),
                hint="Reuse the saved codebook or rebuild it with K-Means.",
            ),
            FieldSpec(
                name="words_per_class",
                label="Words per class",
                kind="int",
                default=DEFAULT_WORDS_PER_CLASS,
                min_val=1,
                enabled_when=lambda values: values.get("mode") == "Build and save model",
                hint="Only used when rebuilding the codebook (integer >= 1).",
            ),
        ],
        description=description,
        submit_label=submit_label,
        validator=_validate,
    )
    if dialog.result is None:
        return None
    words = dialog.result["words_per_class"]
    return {
        "folder": Path(dialog.result["folder"]),
        "mode": str(dialog.result["mode"]),
        "words_per_class": int(words) if words is not None else None,
    }


class BoVWModelDialog:
    """Compatibility wrapper around :func:`collect_bovw_params`."""

    def __init__(self, parent: tk.Misc, title: str) -> None:
        params = collect_bovw_params(parent, title)
        if params is None:
            self.result: tuple[Path, str, int | None] | None = None
        else:
            self.result = (params["folder"], params["mode"], params["words_per_class"])


def extract_sift(gray: Image.Image) -> tuple[np.ndarray | None, np.ndarray | None]:
    # Same extraction as the codebook, so the descriptors are comparable.
    if min(gray.size) < 8:
        return None, None
    extractor = feature.SIFT()
    try:
        extractor.detect_and_extract(np.asarray(gray, dtype=np.float32) / 255.0)
    except RuntimeError as error:
        if "found no features" not in str(error):
            raise
        return None, None
    return extractor.keypoints, extractor.descriptors.astype(np.float32)


def build_histogram(descriptors: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Each descriptor becomes the index of its closest centre (visual word).
    words = pairwise_distances_argmin(descriptors, codebook)
    # Count each word and divide by the total, so images with more keypoints are comparable.
    counts = np.bincount(words, minlength=len(codebook))
    return words, counts / counts.sum()


def visualize_histogram(
    gray: Image.Image,
    keypoints: np.ndarray,
    words: np.ndarray,
    histogram: np.ndarray,
) -> Image.Image:
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    image_axes, bar_axes = figure.subplots(1, 2, width_ratios=(1, 1.4))
    image_axes.imshow(gray, cmap="gray", vmin=0, vmax=255)
    # Keypoints with the same colour belong to the same visual word.
    # Swap row and column to draw the points at the correct positions.
    image_axes.scatter(keypoints[:, 1], keypoints[:, 0], c=words, cmap="tab20", s=14, edgecolors="none")
    image_axes.set_title("SIFT Keypoints by Visual Word")
    image_axes.axis("off")

    bar_axes.bar(
        np.arange(len(histogram)),
        histogram,
        color=COLORS["accent_primary"],
        edgecolor=COLORS["info"],
        linewidth=0.6,
    )
    bar_axes.set_title("Histogram of Visual Words")
    bar_axes.set_xlabel("Visual word index")
    bar_axes.set_ylabel("Normalized frequency")
    bar_axes.grid(axis="y", alpha=0.35, linestyle="--")

    # Thin line from each keypoint to the bar of its visual word.
    for (row, column), word in zip(keypoints, words):
        figure.add_artist(
            ConnectionPatch(
                xyA=(column, row),
                coordsA=image_axes.transData,
                xyB=(word, histogram[word]),
                coordsB=bar_axes.transData,
                color=COLORS["info"],
                linewidth=0.35,
                alpha=0.35,
            )
        )

    style_matplotlib_figure(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.frombuffer(
        "RGBA",
        canvas.get_width_height(),
        canvas.buffer_rgba(),
    ).convert("RGB")


class WordHistogramTool(ForensicsTool):
    tool_id = "word_histogram"
    title = "Histogram of visual words"
    category = "Bag of Visual Words"
    description = "Assign each SIFT descriptor to its closest visual word and show the histogram."
    requires_image = True
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True
    keywords = ("histogram", "bovw", "visual words", "sift", "bag of words", "descriptors")

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        return collect_bovw_params(
            parent,
            self.title,
            description=self.description,
            submit_label="Build Histogram",
        )

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: dict[str, Any],
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult:
        if document.current is None:
            raise RuntimeError("Open an image first.")

        folder = Path(params["folder"])
        mode = str(params["mode"])
        words_per_class = (
            int(params["words_per_class"]) if params.get("words_per_class") is not None else None
        )

        # Reuse the loading and K-Means code of 'Codebook construction'.
        model, message = CodebookConstructionTool().load_or_build(
            folder,
            mode,
            words_per_class,
            progress=lambda msg, frac: _report(
                progress, msg, None if frac is None else 0.55 * frac
            ),
        )
        codebook = model["codebook"]

        _report(progress, "Extracting SIFT keypoints from current image…", 0.65)
        gray = document.current.convert("L")
        keypoints, descriptors = extract_sift(gray)
        if descriptors is None or keypoints is None:
            return ToolResult(
                message="No SIFT keypoints found. Try an image with more detail.",
                output_kind="analysis",
            )

        _report(progress, "Assigning descriptors to visual words…", 0.8)
        words, histogram = build_histogram(descriptors, codebook)

        _report(progress, "Rendering visual word histogram…", 0.92)
        chart = visualize_histogram(gray, keypoints, words, histogram)
        _report(progress, "Visual word histogram complete.", 1.0)

        top = np.argsort(histogram)[::-1][:3]
        return ToolResult(
            message=f"{message} Built the histogram of visual words.",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title="Histogram of Visual Words",
                    image=chart,
                    kind="chart",
                    subtitle=f"{len(keypoints)} SIFT keypoints · K={len(codebook)}",
                ),
            ),
            highlights={
                "Keypoints": str(len(keypoints)),
                "Visual Words": str(len(codebook)),
            },
            details={
                "Keypoints": len(keypoints),
                "Visual words K": len(codebook),
                "Most frequent words": ", ".join(f"vw {i} ({histogram[i]:.2f})" for i in top),
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
