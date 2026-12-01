"""
Tool that extracts image descriptors using ORB and matches them
with a target image, visualizing the connected correspondences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import tkinter as tk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import color, feature
from skimage.feature import match_descriptors, plot_matched_features

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.core.formats import OPEN_TYPES
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog

WORK_SIZE = 640

# Every image is resized so that its longest side has this length before ORB.
def _load_gray(image: Image.Image) -> np.ndarray:
    """Convert to grayscale float array resized so the longest side is WORK_SIZE."""
    rgb = image.convert("RGB")
    scale = WORK_SIZE / max(rgb.size)
    if scale != 1.0:
        new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
    return color.rgb2gray(np.asarray(rgb))


class FeatureMatchingTool(ForensicsTool):
    tool_id = "feature_matching"
    title = "Image feature matching"
    category = "Features & Matching"
    description = "Extract ORB descriptors and visualize matches with a target image."
    keywords = (
        "orb",
        "feature matching",
        "descriptor matching",
        "correspondences",
        "lowe ratio",
        "match descriptors",
    )
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the feature-matching dialog on the UI thread; ``None`` on cancel."""
        # MainWindow checks that an image is loaded before running this tool
        assert document.current is not None

        fields: list[FieldSpec] = [
            FieldSpec(
                name="target_path",
                label="Target image",
                kind="file",
                required=True,
                must_exist=True,
                filetypes=OPEN_TYPES,
            ),
            FieldSpec(
                name="n_keypoints",
                label="Number of keypoints (integer >= 1)",
                kind="int",
                default=200,
                min_val=1,
            ),
            FieldSpec(
                name="max_ratio",
                label="Max ratio (0.1 - 1.0)",
                kind="float",
                default=0.8,
                min_val=0.1,
                max_val=1.0,
                hint="Lowe's ratio test threshold.",
            ),
        ]

        dialog = ToolFormDialog(
            parent,
            title="Image feature matching",
            fields=fields,
        )

        if dialog.result is None:
            return None

        values = dialog.result
        return {
            "target_path": str(values["target_path"]),
            "n_keypoints": int(values["n_keypoints"]),
            "max_ratio": float(values["max_ratio"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        """Worker-thread entry point; performs no UI interaction."""
        current = document.current
        if current is None:
            raise ValueError("No image loaded.")

        target_path = str(params["target_path"])
        n_keypoints = int(params["n_keypoints"])
        max_ratio = float(params["max_ratio"])

        if progress:
            progress("Opening target image…", None)

        # Open target image
        try:
            with Image.open(target_path) as target:
                target_image = target.copy()
        except Exception as error:
            return ToolResult(message=f"Could not open target image: {error}")

        # Check that both images satisfy the minimum size requirement for ORB
        if min(current.size) < 7 or min(target_image.size) < 7:
            return ToolResult(
                message="Use images at least 7 x 7 pixels for descriptors."
            )

        # Convert both images to grayscale
        gray1 = _load_gray(current)
        gray2 = _load_gray(target_image)

        if progress:
            progress("Extracting ORB keypoints…", None)

        # Initialize ORB extractor with the configured number of keypoints.
        extractor = feature.ORB(n_keypoints=n_keypoints)

        # Detect positions and extract descriptors for both images
        try:
            extractor.detect_and_extract(gray1)
            keypoints1, descriptors1 = extractor.keypoints, extractor.descriptors

            extractor.detect_and_extract(gray2)
            keypoints2, descriptors2 = extractor.keypoints, extractor.descriptors
        except RuntimeError as error:
            if "found no features" not in str(error):
                raise
            return ToolResult(
                message="No keypoints found in one of the images. Try images with more detail or contrast.",
                details={"Keypoints": 0},
            )

        if (
                descriptors1 is None
                or descriptors2 is None
                or len(descriptors1) == 0
                or len(descriptors2) == 0
        ):
            return ToolResult(
                message="Not enough descriptors found to perform matching.",
                details={
                    "Keypoints": n_keypoints if keypoints1 is not None else 0,
                },
            )

        if progress:
            progress("Matching descriptors…", None)

        # Match descriptors with cross_check
        matches = match_descriptors(
            descriptors1, descriptors2, cross_check=True, max_ratio=max_ratio, metric="hamming"
        )

        if len(matches) == 0:
            return ToolResult(
                message="No matching features found between the two images.",
                details={
                    "Keypoints": n_keypoints,
                    "Matches": 0,
                },
            )

        # Draw the images side by side with line connections between matching keypoints
        output = self._visualize(gray1, gray2, keypoints1, keypoints2, matches)

        if progress:
            progress("Feature matching complete.", 1.0)

        return ToolResult(
            image=output,
            message="Feature matching completed.",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"ORB Matches ({len(matches)})",
                    image=output,
                    kind="comparison",
                    subtitle=f"Target: {Path(target_path).name} · max ratio {max_ratio:g}",
                    promotable=True,
                ),
            ),
            highlights={
                "Matches": str(len(matches)),
                "Keypoints": str(n_keypoints),
            },
            legend=(
                LegendItem("Keypoints", "#EF4444"),
                LegendItem("Correspondences", "#22C55E"),
            ),
            details={
                "Keypoints": n_keypoints,
                "Matches": len(matches),
                "Max ratio": max_ratio,
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def _visualize(
            self,
            gray1: np.ndarray,
            gray2: np.ndarray,
            keypoints1: np.ndarray,
            keypoints2: np.ndarray,
            matches: np.ndarray,
    ) -> Image.Image:
        # Side-by-side dimensions for Matplotlib figure
        h1, w1 = gray1.shape
        h2, w2 = gray2.shape
        total_width = w1 + w2
        max_height = max(h1, h2)

        figure = Figure(figsize=(total_width / 100, max_height / 100), dpi=100)
        axes = figure.add_axes((0, 0, 1, 1))

        # plot_matches_features draws both images side by side and connects matching keypoints
        plot_matched_features(
            gray1,
            gray2,
            keypoints0=keypoints1,
            keypoints1=keypoints2,
            matches=matches,
            ax=axes,
            keypoints_color="r",
            matches_color="g",
            only_matches=False,
        )
        axes.axis("off")

        # Convert plot canvas to RGB Pillow image.
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba()
        ).convert("RGB")
