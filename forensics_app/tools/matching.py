"""
Tool that extracts image descriptors using ORB and matches them
with a target image, visualizing the connected correspondences.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import color, feature
from skimage.feature import match_descriptors, plot_matched_features

from forensics_app.core import ImageDocument
from forensics_app.ui.main_window import OPEN_TYPES
from .base import ForensicsTool, ToolResult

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


class _FeatureMatchingDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, int, float] | None = None
        self.target = tk.StringVar()
        self.n_keypoints = tk.StringVar(value="200")
        self.max_ratio = tk.StringVar(value="0.8")
        super().__init__(parent, title="Matching with second image")

    def body(self, master: tk.Misc) -> tk.Widget:
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Row 1: Target Image
        ttk.Label(frame, text="Target image:").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.target, state="readonly", width=40).grid(
            row=1, column=1, sticky="ew", pady=(0, 10)
        )
        ttk.Button(frame, text="Open image", command=self._choose_target).grid(
            row=1, column=2, padx=(10, 0), pady=(0, 10)
        )

        # Row 2: ORB maximum number of keypoints
        ttk.Label(frame, text="Number of keypoints (integer >= 1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.n_keypoints).grid(
            row=2, column=1, columnspan=2, sticky="ew", pady=(0, 10)
        )

        # Row 3: Lowe's ratio test threshold
        ttk.Label(frame, text="Max ratio (0.1 - 1.0):").grid(
            row=3, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.max_ratio).grid(
            row=3, column=1, columnspan=2, sticky="ew", pady=(0, 10)
        )

        return frame

    def _choose_target(self) -> None:
        path = filedialog.askopenfilename(
            title="Select target image", filetypes=OPEN_TYPES, parent=self
        )
        if path:
            self.target.set(path)

    def validate(self) -> bool:
        try:
            if not self.target.get():
                raise ValueError("Select a target image.")

            try:
                kps = int(self.n_keypoints.get())
            except:
                raise ValueError("Number of keypoints must be an integer.")
            if kps <= 0:
                raise ValueError("Number of keypoints must be a positive integer.")

            try:
                ratio = float(self.max_ratio.get())
            except:
                raise ValueError("Max ratio must be a number between 0.1 and 1.0.")
            if not (0.1 <= ratio <= 1.0):
                raise ValueError("Max ratio must be a number between 0.1 and 1.0.")

        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = (
            self.target.get(),
            int(self.n_keypoints.get()),
            float(self.max_ratio.get()),
        )


class FeatureMatchingTool(ForensicsTool):
    tool_id = "feature_matching"
    title = "Matching with second image"
    category = "Detection"
    description = "Extract ORB descriptors and visualize matches with a target image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool
        assert document.current is not None

        dialog = _FeatureMatchingDialog(parent)
        if dialog.result is None:
            return None

        target_path, n_keypoints, max_ratio = dialog.result

        # Open target image
        try:
            with Image.open(target_path) as target:
                target_image = target.copy()
        except Exception as error:
            return ToolResult(message=f"Could not open target image: {error}")

        # Check that both images satisfy the minimum size requirement for ORB
        if min(document.current.size) < 7 or min(target_image.size) < 7:
            return ToolResult(
                message="Use images at least 7 x 7 pixels for descriptors."
            )

        # Convert both images to grayscale
        gray1 = _load_gray(document.current)
        gray2 = _load_gray(target_image)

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
        return ToolResult(
            image=output,
            message="Feature matching completed.",
            details={
                "Keypoints": n_keypoints,
                "Matches": len(matches),
                "Max ratio": max_ratio,
            },
        )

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
