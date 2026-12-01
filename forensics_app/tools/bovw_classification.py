"""
Tool that trains an SVM on the visual word histograms of the training images
and, after clicking 'Classify', shows the most probable class of the current image.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .codebook_construction import IMAGE_EXTENSIONS, CodebookConstructionTool
from .word_histogram import (
    BoVWModelDialog, build_histogram, extract_sift, visualize_histogram,
)

# Training histograms saved next to the codebook, so they are only computed once.
HISTOGRAMS_NAME = "bovw_histograms.npz"


class BoVWClassificationTool(ForensicsTool):
    tool_id = "bovw_classification"
    title = "BoVW classification"
    category = "Bag of visual words"
    description = "Train an SVM on visual word histograms and classify the current image."
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        dialog = BoVWModelDialog(parent, "BoVW classification")
        if dialog.result is None:
            return None
        folder, mode, words_per_class = dialog.result
        # Reuse the loading and K-Means code of 'Codebook construction'.
        model, codebook_message = CodebookConstructionTool().load_or_build(folder, mode, words_per_class)
        codebook = model["codebook"]

        # One histogram per training image, with its class name as label.
        # A new codebook makes the saved histograms outdated, so they are built again.
        histograms, labels, message = self._training_histograms(folder, codebook)
        message = f"{codebook_message} {message}"
        if len(set(labels)) < 2:
            raise ValueError("Use a training folder with at least two class subfolders.")
        # The SVM gives scores; calibration turns them into one probability per class.
        # Training only takes milliseconds, because each image is just K numbers.
        classifier = CalibratedClassifierCV(SVC(), ensemble=False).fit(histograms, labels)

        # Histogram of the new image, as in 'Histogram of visual words'.
        gray = document.current.convert("L")
        keypoints, descriptors = extract_sift(gray)
        if descriptors is None:
            return ToolResult(message="No SIFT keypoints found. Try an image with more detail.")
        words, histogram = build_histogram(descriptors, codebook)
        figure = visualize_histogram(gray, keypoints, words, histogram)

        probabilities = self._show_window(parent, figure, document.current, histogram, classifier)
        if probabilities is None:
            return ToolResult(message=f"{message} The image was not classified.")
        best = max(probabilities, key=probabilities.get)
        return ToolResult(
            message=f"{message} p({best}) = {probabilities[best]:.2f}",
            details={
                "Predicted": best, "Training images": len(labels),
                "Keypoints": len(keypoints), "Visual words K": len(codebook),
                **{f"p({name})": f"{value:.2f}" for name, value in probabilities.items()},
            },
        )

    def _training_histograms(self, folder: Path, codebook: np.ndarray):
        path = folder / HISTOGRAMS_NAME
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                # Reuse them only if they were built with this same codebook.
                if np.array_equal(saved["codebook"], codebook):
                    return saved["histograms"], saved["labels"], "Loaded the saved training histograms."

        histograms, labels = [], []
        # Same folder layout as the codebook: the subfolder name is the class.
        for class_folder in sorted(folder.iterdir()):
            if not class_folder.is_dir() or class_folder.name.startswith("."):
                continue
            for image_path in sorted(class_folder.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                with Image.open(image_path) as image:
                    gray = image.convert("L")
                _, descriptors = extract_sift(gray)
                if descriptors is None:
                    continue
                # One K-dimensional histogram (one row) per training image.
                histograms.append(build_histogram(descriptors, codebook)[1])
                labels.append(class_folder.name)
        histograms, labels = np.asarray(histograms), np.asarray(labels)
        # Save them so the next classification does not extract SIFT again.
        np.savez_compressed(path, histograms=histograms, labels=labels, codebook=codebook)
        return histograms, labels, f"Built and saved {len(labels)} training histograms."

    def _show_window(
            self, parent: tk.Misc, figure: Image.Image, image: Image.Image,
            histogram: np.ndarray, classifier: CalibratedClassifierCV,
    ) -> dict[str, float] | None:
        window = tk.Toplevel(parent)
        window.title("BoVW classification")
        figure.thumbnail((int(window.winfo_screenwidth() * 0.8), int(window.winfo_screenheight() * 0.5)))
        photo = ImageTk.PhotoImage(figure, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        # Filled after clicking 'Classify': top probability above the image.
        title = ttk.Label(window, font=("TkDefaultFont", 14))
        title.pack()
        picture = ttk.Label(window)
        picture.pack(padx=10, pady=5)
        result: dict[str, float] = {}

        def classify() -> None:
            # One probability per class; they add up to 1.
            values = classifier.predict_proba(histogram.reshape(1, -1))[0]
            result.update({str(name): float(value) for name, value in zip(classifier.classes_, values)})
            best = max(result, key=result.get)
            title.configure(text=f"p({best}) = {result[best]:.2f}")
            thumbnail = image.convert("RGB")
            thumbnail.thumbnail((400, int(window.winfo_screenheight() * 0.3)))
            # Keep a reference, otherwise Tkinter removes the image.
            picture.image = ImageTk.PhotoImage(thumbnail, master=window)
            picture.configure(image=picture.image)

        buttons = ttk.Frame(window)
        buttons.pack(pady=(0, 10))
        ttk.Button(buttons, text="Classify", command=classify).pack(side="left", padx=5)
        ttk.Button(buttons, text="Close", command=window.destroy).pack(side="left", padx=5)
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
        return result or None
