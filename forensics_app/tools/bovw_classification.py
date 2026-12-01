"""
Tool that trains an SVM on the visual word histograms of the training images
and classifies the current image directly into Analysis Output and Results.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import tkinter as tk
from typing import Any, Callable

import numpy as np
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.core.formats import IMAGE_EXTENSIONS
from .base import ForensicsTool, ResultArtifact, ToolResult
from .codebook_construction import CodebookConstructionTool
from .word_histogram import (
    build_histogram,
    collect_bovw_params,
    extract_sift,
    visualize_histogram,
)

# Training histograms saved next to the codebook, so they are only computed once.
HISTOGRAMS_NAME = "bovw_histograms.npz"


def _report(
    progress: Callable[[str, float | None], None] | None,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is not None:
        progress(message, fraction)


class BoVWClassificationTool(ForensicsTool):
    tool_id = "bovw_classification"
    title = "BoVW classification (SVM)"
    category = "Bag of Visual Words"
    description = "Train an SVM on visual word histograms and classify the current image."
    requires_image = True
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True
    keywords = ("bovw", "svm", "classification", "visual words", "sift", "bag of words")

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        return collect_bovw_params(
            parent,
            self.title,
            description=self.description,
            submit_label="Classify Image",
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

        # 1. Load or build the visual codebook.
        model, codebook_message = CodebookConstructionTool().load_or_build(
            folder,
            mode,
            words_per_class,
            progress=lambda msg, frac: _report(
                progress, msg, None if frac is None else 0.35 * frac
            ),
        )
        codebook = model["codebook"]

        # 2. Load or compute one K-dimensional histogram per training image.
        histograms, labels, hist_message = self._training_histograms(
            folder,
            codebook,
            progress=lambda msg, frac: _report(
                progress, msg, None if frac is None else 0.35 + 0.3 * frac
            ),
        )
        message = f"{codebook_message} {hist_message}"
        if len(set(labels)) < 2:
            raise ValueError("Use a training folder with at least two class subfolders.")

        # 3. Fit or reuse the calibrated SVM classifier.
        _report(progress, "Training calibrated SVM classifier…", 0.72)
        classifier = self._get_or_fit_classifier(folder, codebook, histograms, labels)

        # 4. Extract SIFT and classify the current image directly.
        _report(progress, "Extracting SIFT features and classifying current image…", 0.84)
        gray = document.current.convert("L")
        keypoints, descriptors = extract_sift(gray)
        if descriptors is None or keypoints is None:
            return ToolResult(
                message="No SIFT keypoints found. Try an image with more detail.",
                output_kind="analysis",
            )
        words, histogram = build_histogram(descriptors, codebook)
        values = classifier.predict_proba(histogram.reshape(1, -1))[0]
        probabilities = {str(name): float(value) for name, value in zip(classifier.classes_, values)}
        best = max(probabilities, key=probabilities.get)

        _report(progress, "Rendering BoVW classification histogram…", 0.94)
        figure = visualize_histogram(gray, keypoints, words, histogram)
        _report(progress, "BoVW classification complete.", 1.0)

        return ToolResult(
            message=f"{message} Predicted {best} ({probabilities[best]:.1%}).",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"BoVW Histogram — Predicted: {best}",
                    image=figure,
                    kind="chart",
                    subtitle=f"p({best}) = {probabilities[best]:.2%}",
                ),
            ),
            scores=probabilities,
            highlights={
                "Predicted": best,
                "Confidence": f"{probabilities[best]:.1%}",
                "Keypoints": str(len(keypoints)),
            },
            details={
                "Predicted": best,
                "Training images": len(labels),
                "Keypoints": len(keypoints),
                "Visual words K": len(codebook),
                **{f"p({name})": f"{value:.2%}" for name, value in probabilities.items()},
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def _get_or_fit_classifier(
        self,
        folder: Path,
        codebook: np.ndarray,
        histograms: np.ndarray,
        labels: np.ndarray,
    ) -> CalibratedClassifierCV:
        _, class_counts = np.unique(labels, return_counts=True)
        min_count = int(class_counts.min())
        if min_count < 2:
            raise ValueError("Each class needs at least two training images with SIFT features.")
        cv_folds = min(5, min_count)

        def _fit() -> CalibratedClassifierCV:
            # The SVM gives scores; calibration turns them into one probability per class.
            return CalibratedClassifierCV(SVC(), cv=cv_folds, ensemble=False).fit(histograms, labels)

        hist_path = folder / HISTOGRAMS_NAME
        if not hist_path.is_file():
            return _fit()

        stat = hist_path.stat()
        codebook_digest = hashlib.sha256(np.ascontiguousarray(codebook).tobytes()).hexdigest()
        cache_key = (
            "bovw_svm",
            str(hist_path.resolve()),
            codebook_digest,
            stat.st_mtime_ns,
            stat.st_size,
        )
        return MODEL_CACHE.get_or_load(cache_key, _fit)

    def _training_histograms(
        self,
        folder: Path,
        codebook: np.ndarray,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        path = folder / HISTOGRAMS_NAME
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                # Reuse them only if they were built with this same codebook.
                if np.array_equal(saved["codebook"], codebook):
                    _report(progress, "Loaded saved training histograms.", 1.0)
                    return saved["histograms"], saved["labels"], "Loaded the saved training histograms."

        # Collect image paths first to report deterministic progress.
        image_entries: list[tuple[str, Path]] = []
        for class_folder in sorted(folder.iterdir()):
            if not class_folder.is_dir() or class_folder.name.startswith("."):
                continue
            for image_path in sorted(class_folder.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    image_entries.append((class_folder.name, image_path))

        histograms, labels = [], []
        total = len(image_entries)
        for index, (class_name, image_path) in enumerate(image_entries, start=1):
            if progress is not None and total > 0:
                _report(
                    progress,
                    f"Building training histograms ({index}/{total}: {class_name})…",
                    index / total,
                )
            with Image.open(image_path) as image:
                gray = image.convert("L")
            _, descriptors = extract_sift(gray)
            if descriptors is None:
                continue
            # One K-dimensional histogram (one row) per training image.
            histograms.append(build_histogram(descriptors, codebook)[1])
            labels.append(class_name)

        histograms_arr = np.asarray(histograms)
        labels_arr = np.asarray(labels)
        # Save them so the next classification does not extract SIFT again.
        np.savez_compressed(path, histograms=histograms_arr, labels=labels_arr, codebook=codebook)
        return histograms_arr, labels_arr, f"Built and saved {len(labels_arr)} training histograms."
