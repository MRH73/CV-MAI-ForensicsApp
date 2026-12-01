"""
Tool that groups SIFT descriptors into visual words using K-Means
and shows a representative image patch for each word.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from skimage import feature
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

# Default dataset: one subfolder of training images per class.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "Caltech_101_subset"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# Saved inside the training folder, so the histogram and classification tools can load it.
MODEL_NAME = "codebook_model.npz"
# Size of the saved patch that represents each visual word.
PATCH_SIZE = 32
# K = words per class x number of classes (10 x num_classes in Set 7).
DEFAULT_WORDS_PER_CLASS = 10


class _CodebookDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[Path, str, int] | None = None
        super().__init__(parent, title="Codebook construction")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.folder = tk.StringVar(value=str(DEFAULT_FOLDER))
        # Build the codebook unless the user asks to reuse the saved one.
        self.mode = tk.StringVar(value="Build and save model")
        self.words_per_class = tk.StringVar(value=str(DEFAULT_WORDS_PER_CLASS))
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        # Row 1: Each subfolder contains the training images of one class.
        ttk.Label(frame, text="Training folder:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.folder, width=45, state="readonly").grid(row=0, column=1)
        ttk.Button(frame, text="Open folder", command=self._choose_folder).grid(row=0, column=2, padx=10)
        # Row 2: Run K-Means again or load the codebook already saved on disk.
        ttk.Label(frame, text="Model:").grid(row=1, column=0, sticky="w", pady=10)
        ttk.Combobox(
            frame, textvariable=self.mode, state="readonly",
            values=("Load saved model", "Build and save model"), width=24,
        ).grid(row=1, column=1, sticky="w", pady=10)
        # Row 3: Multiply this value by the number of classes to get the total K.
        # A different K builds a new codebook.
        ttk.Label(frame, text="Words per class (integer >= 1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=10,
        )
        entry = ttk.Entry(frame, textvariable=self.words_per_class, width=10)
        entry.grid(row=2, column=1, sticky="w", pady=10)
        return entry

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
            if int(self.words_per_class.get()) < 1:
                raise ValueError("Words per class must be an integer of at least 1.")
            if self.mode.get() not in ("Load saved model", "Build and save model"):
                raise ValueError("Select whether to build or load the model.")
            if self.mode.get() == "Load saved model" and not (folder / MODEL_NAME).is_file():
                raise ValueError(f"No {MODEL_NAME} in this folder. Build the model first.")
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = (Path(self.folder.get()), self.mode.get(), int(self.words_per_class.get()))


class CodebookConstructionTool(ForensicsTool):
    tool_id = "codebook_construction"
    title = "Codebook construction"
    category = "Bag of visual words"
    description = "Cluster SIFT descriptors using a configurable number of words per class and visualize them."
    requires_image = False

    def __init__(self) -> None:
        self.codebook: np.ndarray | None = None

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        dialog = _CodebookDialog(parent)
        if dialog.result is None:
            return None

        folder, mode, words_per_class = dialog.result
        model, message = self.load_or_build(folder, mode, words_per_class)
        self.codebook = model["codebook"]
        k = len(self.codebook)

        # A centre is a vector, not an image. Show the saved patch of its nearest descriptor.
        gallery = self._visualize(list(model["patches"]))
        self._show_gallery(parent, gallery)
        return ToolResult(
            message=message,
            details={
                "Classes": len(model["classes"]), "Images": int(model["images"]),
                "Words per class": k // len(model["classes"]),
                "Descriptors": int(model["descriptors"]), "Visual words K": k,
                "Codebook shape": self.codebook.shape,
                "Model": str(folder / MODEL_NAME),
            },
        )

    def load_or_build(self, folder: Path, mode: str, words_per_class: int | None) -> tuple[dict, str]:
        # Also used by the histogram and classification tools.
        # words_per_class=None reuses the saved codebook with its own K.
        model_path = folder / MODEL_NAME
        model = None
        if mode == "Load saved model":
            # Read the saved visual words. No SIFT or K-Means happens here.
            model = self._load_model(model_path)
            message = "Loaded the saved codebook without clustering again."
        if model is None or (
                words_per_class is not None
                and len(model["codebook"]) != words_per_class * len(model["classes"])):
            # A different K always runs K-Means again with all training images.
            model = self._build(folder, words_per_class or DEFAULT_WORDS_PER_CLASS)
            # Save the visual words, classes and patches in one file.
            np.savez_compressed(model_path, **model)
            message = f"Built and saved a codebook with {len(model['codebook'])} visual words."
        return model, message

    def _build(self, folder: Path, words_per_class: int) -> dict:
        descriptors, patches, classes, image_count = self._extract(folder)
        # K depends on the number of classes, not the number of images.
        k = words_per_class * len(classes)
        if len(descriptors) < k or len(np.unique(descriptors, axis=0)) < k:
            raise ValueError(f"At least {k} different descriptors are needed for {k} visual words.")

        # Each learned centre is one visual word in the codebook.
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=0).fit(descriptors)
        codebook = kmeans.cluster_centers_
        # Keep the patch of the descriptor nearest to each centre, at the same size,
        # so a loaded codebook can be shown without extracting SIFT again.
        nearest = pairwise_distances_argmin(codebook, descriptors)
        word_patches = np.stack([
            np.asarray(patches[index].resize((PATCH_SIZE, PATCH_SIZE))) for index in nearest
        ])
        return {
            "codebook": codebook, "classes": np.asarray(classes), "patches": word_patches,
            "images": np.asarray(image_count), "descriptors": np.asarray(len(descriptors)),
        }

    def _load_model(self, path: Path) -> dict:
        fields = ("codebook", "classes", "patches", "images", "descriptors")
        with np.load(path, allow_pickle=False) as saved:
            if not set(fields).issubset(saved.files):
                raise ValueError("The saved codebook is missing some arrays. Build the model again.")
            model = {field: saved[field] for field in fields}

        # Check that the visual words, patches and classes belong to the same model.
        codebook = model["codebook"]
        if (codebook.ndim != 2 or len(codebook) < 1 or not np.isfinite(codebook).all()
                or model["classes"].ndim != 1 or len(model["classes"]) < 1
                or model["patches"].shape != (len(codebook), PATCH_SIZE, PATCH_SIZE)):
            raise ValueError("The saved codebook has inconsistent array sizes.")
        return model

    def _extract(self, folder: Path):
        classes, descriptors, patches = [], [], []
        image_count = 0
        extractor = feature.SIFT()
        for class_folder in sorted(folder.iterdir()):
            if not class_folder.is_dir() or class_folder.name.startswith("."):
                continue
            files = sorted(
                path for path in class_folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not files:
                continue
            classes.append(class_folder.name)
            image_count += len(files)
            for path in files:
                with Image.open(path) as image:
                    gray = image.convert("L")
                # Tiny or flat images may not contain any SIFT keypoints.
                if min(gray.size) < 8:
                    continue
                try:
                    extractor.detect_and_extract(np.asarray(gray, dtype=np.float32) / 255.0)
                except RuntimeError as error:
                    if "found no features" not in str(error):
                        raise
                    continue
                descriptors.append(extractor.descriptors.astype(np.float32))
                # Keep one small image patch for each descriptor, in the same order.
                for row, column in extractor.keypoints:
                    row, column = int(row), int(column)
                    patches.append(gray.crop((
                        max(0, column - 16), max(0, row - 16),
                        min(gray.width, column + 16), min(gray.height, row + 16),
                    )))

        if not classes:
            raise ValueError("Use a training folder with one image subfolder per class.")
        if not descriptors:
            raise ValueError("No SIFT descriptors found in the training images.")
        # Join descriptors from every training image before clustering.
        return np.vstack(descriptors), patches, classes, image_count

    def _visualize(self, patches: list[np.ndarray]) -> Image.Image:
        columns = min(5, len(patches))
        rows = (len(patches) + columns - 1) // columns
        figure = Figure(figsize=(columns * 1.5, rows * 1.5), layout="constrained")
        for index, patch in enumerate(patches):
            axes = figure.add_subplot(rows, columns, index + 1)
            axes.imshow(patch, cmap="gray", vmin=0, vmax=255)
            axes.set_title(f"vw {index}", fontsize=9)
            axes.axis("off")
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba(),
        ).convert("RGB")

    def _show_gallery(self, parent: tk.Misc, gallery: Image.Image) -> None:

        window = tk.Toplevel(parent)
        window.title("Visual words")
        gallery.thumbnail((int(window.winfo_screenwidth() * 0.8), int(window.winfo_screenheight() * 0.75)))
        photo = ImageTk.PhotoImage(gallery, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
