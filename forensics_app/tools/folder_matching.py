"""
Tool that extracts image descriptors using ORB, iterates through a folder
to find the best matching image using RANSAC, and visualizes the matches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import tkinter as tk

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import feature
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.core.formats import IMAGE_EXTENSIONS
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from .matching import _load_gray

# Valid extensions to filter files when iterating through the directory
VALID_EXTENSIONS = IMAGE_EXTENSIONS
MIN_RANSAC_INLIERS = 4
DEFAULT_MIN_INLIERS = 8


class FolderMatchingTool(ForensicsTool):
    tool_id = "folder_feature_matching"
    title = "Folder image search (RANSAC)"
    category = "Features & Matching"
    description = "Find the best matching image in a folder using ORB and RANSAC."
    keywords = (
        "folder matching",
        "image search",
        "orb",
        "ransac",
        "closest match",
        "feature matching",
    )
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        """Open the folder-matching dialog on the UI thread; ``None`` on cancel."""
        assert document.current is not None

        fields: list[FieldSpec] = [
            FieldSpec(
                name="target_dir",
                label="Target folder",
                kind="folder",
                required=True,
                must_exist=True,
            ),
            FieldSpec(
                name="n_keypoints",
                label=f"Number of keypoints (integer >= {MIN_RANSAC_INLIERS})",
                kind="int",
                default=2000,
                min_val=MIN_RANSAC_INLIERS,
            ),
            FieldSpec(
                name="max_ratio",
                label="Max ratio (0.1 - 1.0)",
                kind="float",
                default=0.8,
                min_val=0.1,
                max_val=1.0,
            ),
            FieldSpec(
                name="min_inliers",
                label=f"Minimum inliers ({MIN_RANSAC_INLIERS} - number of keypoints)",
                kind="int",
                default=DEFAULT_MIN_INLIERS,
                min_val=MIN_RANSAC_INLIERS,
            ),
        ]

        def validate(values: dict[str, Any]) -> str | None:
            n_keypoints = int(values["n_keypoints"])
            min_inliers = int(values["min_inliers"])
            if not (MIN_RANSAC_INLIERS <= min_inliers <= n_keypoints):
                return (
                    f"Minimum inliers must be between {MIN_RANSAC_INLIERS} "
                    "and the number of keypoints."
                )
            return None

        dialog = ToolFormDialog(
            parent,
            title="Folder image search (RANSAC)",
            fields=fields,
            validator=validate,
        )

        if dialog.result is None:
            return None

        values = dialog.result
        return {
            "target_dir": str(values["target_dir"]),
            "n_keypoints": int(values["n_keypoints"]),
            "max_ratio": float(values["max_ratio"]),
            "min_inliers": int(values["min_inliers"]),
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

        target_folder = Path(str(params["target_dir"]))
        n_keypoints = int(params["n_keypoints"])
        max_ratio = float(params["max_ratio"])
        min_inliers = int(params["min_inliers"])

        # Extract features from reference (using leveled size)
        gray_ref = _load_gray(current)
        extractor = feature.ORB(n_keypoints=n_keypoints)

        try:
            extractor.detect_and_extract(gray_ref)
            keypoints_ref, descriptors_ref = extractor.keypoints, extractor.descriptors
        except RuntimeError:
            return ToolResult(message="No keypoints found in the reference image.", output_kind="analysis")

        if descriptors_ref is None or len(descriptors_ref) == 0:
            return ToolResult(message="Not enough descriptors found in the reference image.", output_kind="analysis")

        reference_name = "Unknown"
        reference_path = None
        if getattr(document, "path", None) is not None:
            reference_path = Path(document.path).resolve()
            reference_name = Path(document.path).name

        # Collect candidate files up front so progress can report totals.
        candidates: list[Path] = []
        for file_path in sorted(target_folder.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if reference_path is not None and file_path.resolve() == reference_path:
                continue
            candidates.append(file_path)

        total = len(candidates)

        best_inliers_count = -1
        best_image_path = None
        best_keypoints_tgt = None
        best_all_matches = None
        best_inliers_mask = None
        best_gray_tgt = None

        # Iterate over folder
        for idx, file_path in enumerate(candidates, start=1):
            if progress:
                progress(f"Scanning {idx}/{total}: {file_path.name}", idx / total)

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
            # No-match is a valid analysis result, not a blocking dialog.
            return ToolResult(message=message, output_kind="analysis")

        # Visualize
        output = self._visualize(
            gray_ref, best_gray_tgt, keypoints_ref, best_keypoints_tgt,
            best_all_matches, best_inliers_mask
        )

        return ToolResult(
            image=output,
            message=f"Best match found: {best_image_path.name} ({best_inliers_count} inliers)",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"Closest Match: {best_image_path.name}",
                    image=output,
                    kind="comparison",
                    subtitle=f"{best_inliers_count} RANSAC inliers",
                    promotable=True,
                ),
            ),
            highlights={
                "Best Match": best_image_path.name,
                "Inliers": str(best_inliers_count),
            },
            legend=(
                LegendItem("RANSAC inliers", "#22C55E"),
                LegendItem("Outliers", "#EF4444"),
            ),
            details={
                "Reference": reference_name,
                "Best Match": best_image_path.name,
                "Inliers": int(best_inliers_count),
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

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
