"""
Tool that assigns the SIFT descriptors of the current image to their closest
visual word and shows the normalized histogram of visual words.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from skimage import feature
from sklearn.metrics import pairwise_distances_argmin

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .codebook_construction import (
    DEFAULT_FOLDER, DEFAULT_WORDS_PER_CLASS, MODEL_NAME, CodebookConstructionTool,
)


class BoVWModelDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, title: str) -> None:
        self.result: tuple[Path, str, int | None] | None = None
        super().__init__(parent, title=title)

    def body(self, master: tk.Misc) -> tk.Widget:
        self.folder = tk.StringVar(value=str(DEFAULT_FOLDER))
        self.mode = tk.StringVar(value="Load saved model")
        self.words_per_class = tk.StringVar(value=str(DEFAULT_WORDS_PER_CLASS))
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        # Row 1: Same folder used in 'Codebook construction', where its model is saved.
        ttk.Label(frame, text="Training folder:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.folder, width=45, state="readonly").grid(row=0, column=1)
        ttk.Button(frame, text="Open folder", command=self._choose_folder).grid(row=0, column=2, padx=10)
        # Row 2: Load the saved codebook or build it again.
        ttk.Label(frame, text="Model:").grid(row=1, column=0, sticky="w", pady=10)
        combobox = ttk.Combobox(
            frame, textvariable=self.mode, state="readonly",
            values=("Load saved model", "Build and save model"), width=24,
        )
        combobox.grid(row=1, column=1, sticky="w", pady=10)
        # Row 3: Words per class. Only editable when the model is rebuilt,
        # because a saved codebook already has its own K.
        ttk.Label(frame, text="Words per class (integer >= 1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=10,
        )
        self.words_entry = ttk.Entry(frame, textvariable=self.words_per_class, width=10)
        self.words_entry.grid(row=2, column=1, sticky="w", pady=10)
        # Enable or disable the words entry every time the model option changes.
        self.mode.trace_add("write", lambda *args: self._update_words_state())
        self._update_words_state()
        return combobox

    def _update_words_state(self) -> None:
        state = "normal" if self.mode.get() == "Build and save model" else "disabled"
        self.words_entry.configure(state=state)

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(
            title="Select training folder (one subfolder per class)", parent=self,
        )
        if folder:
            self.folder.set(folder)

    def validate(self) -> bool:
        try:
            folder = Path(self.folder.get())
            if not self.folder.get().strip() or not folder.is_dir():
                raise ValueError("Select a training folder.")
            if self.mode.get() == "Load saved model" and not (folder / MODEL_NAME).is_file():
                raise ValueError(f"No {MODEL_NAME} in this folder. Build the model first.")
            if self.mode.get() == "Build and save model" and int(self.words_per_class.get()) < 1:
                raise ValueError("Words per class must be an integer of at least 1.")
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        # Words per class is only read when the model is rebuilt; None keeps the saved K.
        words = int(self.words_per_class.get()) if self.mode.get() == "Build and save model" else None
        self.result = (Path(self.folder.get()), self.mode.get(), words)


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
        gray: Image.Image, keypoints: np.ndarray, words: np.ndarray, histogram: np.ndarray,
) -> Image.Image:
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    image_axes, bar_axes = figure.subplots(1, 2, width_ratios=(1, 1.4))
    image_axes.imshow(gray, cmap="gray", vmin=0, vmax=255)
    # Keypoints with the same colour belong to the same visual word.
    # Swap row and column to draw the points at the correct positions.
    image_axes.scatter(keypoints[:, 1], keypoints[:, 0], c=words, cmap="tab20", s=12)
    image_axes.axis("off")

    bar_axes.bar(np.arange(len(histogram)), histogram, color="lightgray", edgecolor="black")
    bar_axes.set_title("Histogram of visual words")
    bar_axes.set_xlabel("Visual word index")
    bar_axes.set_ylabel("Normalized frequency")

    # Thin line from each keypoint to the bar of its visual word.
    for (row, column), word in zip(keypoints, words):
        figure.add_artist(ConnectionPatch(
            xyA=(column, row), coordsA=image_axes.transData,
            xyB=(word, histogram[word]), coordsB=bar_axes.transData,
            color="gray", linewidth=0.3, alpha=0.4,
        ))
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.frombuffer(
        "RGBA", canvas.get_width_height(), canvas.buffer_rgba(),
    ).convert("RGB")


class WordHistogramTool(ForensicsTool):
    tool_id = "word_histogram"
    title = "Histogram of visual words"
    category = "Bag of visual words"
    description = "Assign each SIFT descriptor to its closest visual word and show the histogram."
    requires_image = True   

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        dialog = BoVWModelDialog(parent, "Histogram of visual words")
        if dialog.result is None:
            return None
        folder, mode, words_per_class = dialog.result
        # Reuse the loading and K-Means code of 'Codebook construction'.
        model, message = CodebookConstructionTool().load_or_build(folder, mode, words_per_class)
        codebook = model["codebook"]

        gray = document.current.convert("L")
        keypoints, descriptors = extract_sift(gray)
        if descriptors is None:
            return ToolResult(message="No SIFT keypoints found. Try an image with more detail.")

        words, histogram = build_histogram(descriptors, codebook)
        self._show_window(parent, visualize_histogram(gray, keypoints, words, histogram))
        top = np.argsort(histogram)[::-1][:3]
        return ToolResult(
            message=f"{message} Built the histogram of visual words.",
            details={
                "Keypoints": len(keypoints), "Visual words K": len(codebook),
                "Most frequent words": ", ".join(f"vw {i} ({histogram[i]:.2f})" for i in top),
            },
        )

    def _show_window(self, parent: tk.Misc, figure: Image.Image) -> None:
        # Separate window, so the current image stays available for other tools.
        window = tk.Toplevel(parent)
        window.title("Histogram of visual words")
        figure.thumbnail((int(window.winfo_screenwidth() * 0.8), int(window.winfo_screenheight() * 0.75)))
        photo = ImageTk.PhotoImage(figure, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
