"""
Tool that builds K eigenfaces from the provided training face images
and saves the PCA model for later use.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

# Use the provided dataset, which already has training and test folders.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "images"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class _EigenfacesDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[Path, int, str] | None = None
        super().__init__(parent, title="Eigenface builder")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.folder = tk.StringVar(value=str(DEFAULT_FOLDER))
        self.components = tk.StringVar(value="5")
        # Build exactly K patterns unless the user asks to reuse the same model.
        self.mode = tk.StringVar(value="Build and save model")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        # Row 1: Folder containing the dataset and its saved model.
        ttk.Label(frame, text="Face folder:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.folder, width=45, state="readonly").grid(row=0, column=1)
        ttk.Button(frame, text="Open folder", command=self._choose_folder).grid(row=0, column=2, padx=10)
        # Row 2: Build PCA once or load the values already saved on disk.
        ttk.Label(frame, text="Model:").grid(row=1, column=0, sticky="w", pady=10)
        ttk.Combobox(
            frame, textvariable=self.mode, state="readonly",
            values=("Load saved model", "Build and save model"), width=24,
        ).grid(row=1, column=1, sticky="w", pady=10)
        # Row 3: Number of patterns to learn. A different K trains a new model.
        ttk.Label(frame, text="Eigenfaces K (integer >= 1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=10,
        )
        entry = ttk.Entry(frame, textvariable=self.components, width=10)
        entry.grid(row=2, column=1, sticky="w", pady=10)
        return entry

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select face dataset folder", parent=self)
        if folder:
            self.folder.set(folder)

    def validate(self) -> bool:
        try:
            folder = Path(self.folder.get())
            if not self.folder.get().strip() or (folder.exists() and not folder.is_dir()):
                raise ValueError("Select a folder for the face images.")
            if int(self.components.get()) < 1:
                raise ValueError("K must be a positive integer.")
            if self.mode.get() not in ("Load saved model", "Build and save model"):
                raise ValueError("Select whether to build or load the model.")
            if self.mode.get() == "Load saved model" and not (folder / "eigenfaces_model.npz").is_file():
                raise ValueError("No eigenfaces_model.npz in this folder. Build the model first.")
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = (Path(self.folder.get()), int(self.components.get()), self.mode.get())


class EigenfacesTool(ForensicsTool):
    tool_id = "eigenfaces"
    title = "Eigenface builder"
    category = "Faces"
    description = "Train K eigenfaces from the provided faces, or reuse a model with the same K."
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        dialog = _EigenfacesDialog(parent)
        if dialog.result is None:
            return None
        folder, k, mode = dialog.result
        # The model file is inside the folder selected in the dialog.
        model_path = folder / "eigenfaces_model.npz"
        model = None
        if mode == "Load saved model":
            # Reuse all saved patterns only when their count matches K.
            model = self._load_model(model_path)
            message = "Loaded the saved eigenface model without retraining."
        if model is None or len(model["eigenfaces"]) != k:
            # A different K always fits PCA again using all training faces.
            images, labels, files, shape = self._load_training(folder)
            model = self._fit(images, k)
            # These labels say 'faces'; this dataset has no person names.
            model.update(train_labels=labels, train_files=files, image_shape=np.asarray(shape))
            # Save the mean, K patterns, weights and file paths in one file.
            np.savez_compressed(model_path, **model)
            message = f"Trained and saved a model with {k} eigenfaces."

        shape = tuple(model["image_shape"])
        # Show all K patterns learned by this model, without slicing an older model.
        gallery = self._visualize(model["eigenfaces"], shape)
        self._show_gallery(parent, gallery)
        return ToolResult(
            message=message,
            details={
                "Training images": len(model["train_labels"]), "Training class": "faces",
                "Eigenfaces": len(model["eigenfaces"]),
                "Image size": f"{shape[1]} x {shape[0]}",
                "Explained variance": f"{model['explained_variance_ratio'].sum():.1%}",
                "Model": str(model_path),
            },
        )

    def _load_model(self, path: Path) -> dict:
        # Read the learned values from disk. No training happens here.
        fields = (
            "mean", "eigenfaces", "coefficients", "explained_variance_ratio",
            "train_labels", "train_files", "image_shape",
        )
        with np.load(path, allow_pickle=False) as saved:
            if not set(fields).issubset(saved.files):
                raise ValueError("The saved model is missing PCA arrays or image labels.")
            model = {field: saved[field] for field in fields}

        # Check that the image size, patterns and labels belong to the same model.
        shape = model["image_shape"]
        faces = model["eigenfaces"]
        labels = model["train_labels"]
        if (shape.shape != (2,) or shape.dtype.kind not in "iu" or np.any(shape <= 0)
                or faces.ndim != 2 or faces.shape[0] < 1
                or faces.shape[1] != int(np.prod(shape))
                or model["mean"].shape != (faces.shape[1],)
                or labels.ndim != 1 or len(labels) < 2
                or model["train_files"].shape != labels.shape
                or model["coefficients"].shape != (len(labels), len(faces))
                or model["explained_variance_ratio"].shape != (len(faces),)):
            raise ValueError("The saved model has inconsistent array sizes.")
        for field in fields[:4]:
            if model[field].dtype.kind not in "fiu" or not np.isfinite(model[field]).all():
                raise ValueError("The saved PCA arrays must contain finite numbers.")
        return model

    def _load_training(self, folder: Path):
        images, labels, files = [], [], []
        shape = None
        training = folder / "train_data" / "faces"
        if not training.is_dir():
            raise ValueError("Select the dataset folder containing train_data/faces.")
        # Only use training faces. Leave test_data and non_faces out of PCA.
        for path in sorted(training.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            with Image.open(path) as image:
                # Keep the original size and convert gray values from 0-255 to 0-1.
                pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
            if shape is None:
                shape = pixels.shape
            if pixels.shape != shape:
                raise ValueError("All training faces must have the same width and height.")
            # One row per photo, with its class and file path in the same order.
            images.append(pixels.ravel())
            labels.append("faces")
            files.append(path.relative_to(folder).as_posix())
        if len(images) < 2:
            raise ValueError("At least two face images are required in train_data/faces.")
        return np.asarray(images), np.asarray(labels), np.asarray(files), shape

    def _fit(self, images: np.ndarray, k: int) -> dict:
        # Centering leaves at most N-1 independent directions for N training images.
        maximum = min(len(images) - 1, images.shape[1])
        if not 1 <= k <= maximum:
            raise ValueError(f"K must be between 1 and {maximum} for this training set.")
        if not np.any(np.ptp(images, axis=0) > 0):
            raise ValueError("Training images must contain some variation.")

        # PCA finds shared patterns in the training faces. K is the pattern count.
        # Each pattern uses all pixel positions, not just one eye or one mouth.
        # randomized is a faster approximate calculation; 42 makes it repeatable.
        pca = PCA(n_components=k, svd_solver="randomized", random_state=42)
        # Fit learns the average face and K patterns. Test photos are not used.
        pca.fit(images)
        # Give each photo K weights: how much of each pattern it uses.
        coefficients = pca.transform(images)
        # mean_ is the average face; components_ are the shared patterns.
        return {
            "mean": pca.mean_, "eigenfaces": pca.components_,
            "coefficients": coefficients, "explained_variance_ratio": pca.explained_variance_ratio_,
        }

    def _visualize(self, eigenfaces: np.ndarray, shape: tuple[int, int]) -> Image.Image:
        columns = min(4, len(eigenfaces))
        rows = (len(eigenfaces) + columns - 1) // columns
        figure = Figure(figsize=(columns * 2, rows * 2.5), layout="constrained")
        for index, eigenface in enumerate(eigenfaces):
            axes = figure.add_subplot(rows, columns, index + 1)
            # Put the flattened pattern back into the original image shape.
            # Only the display is rescaled; the saved eigenvectors keep their values.
            axes.imshow(eigenface.reshape(shape), cmap="gray")
            # This is a shared pattern, not a person's photo, so it has no person name.
            axes.set_title(f"Eigenface {index + 1}")
            axes.axis("off")
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba(),
        ).convert("RGB")

    def _show_gallery(self, parent: tk.Misc, gallery: Image.Image) -> None:
        # A dataset tool can run without a current image, so keep its gallery separate.
        window = tk.Toplevel(parent)
        window.title("First K eigenfaces")
        gallery.thumbnail((int(window.winfo_screenwidth() * 0.8), int(window.winfo_screenheight() * 0.75)))
        photo = ImageTk.PhotoImage(gallery, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
