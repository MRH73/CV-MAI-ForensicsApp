"""
Tool that extracts image descriptors using ORB, iterates through a folder
to find the best matching image using RANSAC, and visualizes the matches.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import color, feature
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .matching import _load_gray

# Valid extensions to filter files when iterating through the directory
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MIN_RANSAC_INLIERS = 4
DEFAULT_MIN_INLIERS = 8


class _FolderMatchingDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, int, float, int] | None = None
        self.target_dir = tk.StringVar()
        self.n_keypoints = tk.StringVar(value="2000")
        self.max_ratio = tk.StringVar(value="0.8")
        self.min_inliers = tk.StringVar(value=str(DEFAULT_MIN_INLIERS))
        super().__init__(parent, title="Lookup closest image in folder")

    def body(self, master: tk.Misc) -> tk.Widget:
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Target Directory
        ttk.Label(frame, text="Target folder:").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 10))
        ttk.Entry(frame, textvariable=self.target_dir, state="readonly", width=40).grid(row=1, column=1, sticky="ew",
                                                                                        pady=(0, 10))
        ttk.Button(frame, text="Open folder", command=self._choose_target).grid(row=1, column=2, padx=(10, 0),
                                                                                pady=(0, 10))

        # Keypoints
        ttk.Label(frame, text=f"Number of keypoints (integer >= {MIN_RANSAC_INLIERS}):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.n_keypoints).grid(row=2, column=1, columnspan=2, sticky="ew", pady=(0, 10))

        # Ratio
        ttk.Label(frame, text="Max ratio (0.1 - 1.0):").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=(0, 10))
        ttk.Entry(frame, textvariable=self.max_ratio).grid(row=3, column=1, columnspan=2, sticky="ew", pady=(0, 10))

        # Minimum geometrically consistent feature matches
        ttk.Label(
            frame,
            text=f"Minimum inliers ({MIN_RANSAC_INLIERS} - number of keypoints):",
        ).grid(row=4, column=0, sticky="w", padx=(0, 10), pady=(0, 10))
        ttk.Entry(frame, textvariable=self.min_inliers).grid(
            row=4, column=1, columnspan=2, sticky="ew", pady=(0, 10)
        )

        return frame

    def _choose_target(self) -> None:
        path = filedialog.askdirectory(title="Select target folder", parent=self)
        if path:
            self.target_dir.set(path)

    def validate(self) -> bool:
        try:
            if not self.target_dir.get():
                raise ValueError("Select a target folder.")
            n_keypoints = int(self.n_keypoints.get())
            if n_keypoints < MIN_RANSAC_INLIERS:
                raise ValueError(
                    f"Number of keypoints must be at least {MIN_RANSAC_INLIERS}."
                )
            if not (0.1 <= float(self.max_ratio.get()) <= 1.0):
                raise ValueError("Max ratio must be a number between 0.1 and 1.0.")
            min_inliers = int(self.min_inliers.get())
            if not (MIN_RANSAC_INLIERS <= min_inliers <= n_keypoints):
                raise ValueError(
                    f"Minimum inliers must be between {MIN_RANSAC_INLIERS} "
                    "and the number of keypoints."
                )
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = (
            self.target_dir.get(),
            int(self.n_keypoints.get()),
            float(self.max_ratio.get()),
            int(self.min_inliers.get()),
        )


class FolderMatchingTool(ForensicsTool):
    tool_id = "folder_feature_matching"
    title = "Lookup closest image in folder"
    category = "Detection"
    description = "Find the best matching image in a folder using ORB and RANSAC."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None

        dialog = _FolderMatchingDialog(parent)
        if dialog.result is None:
            return None

        target_dir_path, n_keypoints, max_ratio, min_inliers = dialog.result
        target_folder = Path(target_dir_path)

        # Extract features from reference (using leveled size)
        gray_ref = _load_gray(document.current)
        extractor = feature.ORB(n_keypoints=n_keypoints)

        try:
            extractor.detect_and_extract(gray_ref)
            keypoints_ref, descriptors_ref = extractor.keypoints, extractor.descriptors
        except RuntimeError:
            return ToolResult(message="No keypoints found in the reference image.")

        if descriptors_ref is None or len(descriptors_ref) == 0:
            return ToolResult(message="Not enough descriptors found in the reference image.")

        reference_name = "reference"
        reference_path = None
        if getattr(document, "path", None) is not None:
            reference_path = Path(document.path).resolve()
            reference_name = Path(document.path).name

        best_inliers_count = -1
        best_image_path = None
        best_keypoints_tgt = None
        best_all_matches = None
        best_inliers_mask = None
        best_gray_tgt = None

        # Iterate over folder
        for file_path in target_folder.iterdir():
            if file_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            if reference_path is not None and file_path.resolve() == reference_path:
                continue

            try:
                with Image.open(file_path) as tgt:
                    target_image = tgt.convert("RGB")
            except Exception:
                continue

            gray_tgt = _load_gray(target_image)

            try:
                extractor.detect_and_extract(gray_tgt)
                keypoints_tgt, descriptors_tgt = extractor.keypoints, extractor.descriptors
            except RuntimeError:
                continue

            if descriptors_tgt is None or len(descriptors_tgt) == 0:
                continue

            matches = feature.match_descriptors(
                descriptors_ref,
                descriptors_tgt,
                cross_check=True,
                max_ratio=max_ratio,
                metric="hamming",
            )

            if len(matches) < 4:
                continue

            src = keypoints_ref[matches[:, 0]]
            dst = keypoints_tgt[matches[:, 1]]

            try:
                model, inliers = ransac(
                    (src, dst), ProjectiveTransform, min_samples=4,
                    residual_threshold=10.0, max_trials=1000
                )
            except Exception:
                continue

            if model is None or inliers is None:
                continue

            inliers_count = inliers.sum()
            if inliers_count < min_inliers:
                continue
            if inliers_count > best_inliers_count:
                best_inliers_count = inliers_count
                best_image_path = file_path
                best_keypoints_tgt = keypoints_tgt
                best_all_matches = matches
                best_inliers_mask = inliers
                best_gray_tgt = gray_tgt

        if best_image_path is None or best_inliers_count == -1:
            message = (
                "No similar image was found in the selected folder. "
                "Try lowering the minimum inliers or using a more detailed reference image."
            )
            messagebox.showinfo("No similar image found", message, parent=parent)
            return ToolResult(message=message)

        # Visualize
        output = self._visualize(
            gray_ref, best_gray_tgt, keypoints_ref, best_keypoints_tgt,
            best_all_matches, best_inliers_mask
        )

        return ToolResult(
            image=output,
            message=f"Best match found: {best_image_path.name} ({best_inliers_count} inliers)",
            details={
                "Reference": document.path.name if document.path else "Unknown",
                "Best Match": best_image_path.name,
                "Inliers": best_inliers_count,
            },
        )

    def _visualize(self, gray1, gray2, keypoints1, keypoints2, matches, inliers):
        h1, w1 = gray1.shape
        h2, w2 = gray2.shape
        height = max(h1, h2)
        width = w1 + w2

        # Create one big canvas for both images
        canvas_img = np.ones((height, width))
        canvas_img[:h1, :w1] = gray1
        canvas_img[:h2, w1:] = gray2

        figure = Figure(figsize=(width / 100, height / 100), dpi=100)
        axes = figure.add_axes((0, 0, 1, 1))
        axes.imshow(canvas_img, cmap="gray", vmin=0, vmax=1)
        axes.axis("off")

        if len(matches) > 0:
            p1 = keypoints1[matches[:, 0]]
            p2 = keypoints2[matches[:, 1]]

            # Red lines for outliers (rejected by RANSAC)
            for a, b in zip(p1[~inliers], p2[~inliers]):
                axes.plot([a[1], b[1] + w1], [a[0], b[0]], "-", color="red", linewidth=1.4, alpha=0.6)

            # Green lines for inliers (accepted by RANSAC)
            for a, b in zip(p1[inliers], p2[inliers]):
                axes.plot([a[1], b[1] + w1], [a[0], b[0]], "-", color="green", linewidth=2)

        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")
