"""
Tool that recognizes the current face image with the eigenface model
and shows the closest training faces with their names.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .eigenfaces import EigenfacesTool

# Folder with train_data, test_data and the saved eigenfaces_model.npz.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "images"
MODEL_NAME = "eigenfaces_model.npz"
# Default number of eigenfaces K, used only when the model is trained here.
DEFAULT_K = 20


class _FaceRecognitionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[Path, str, int, int] | None = None
        super().__init__(parent, title="Face recognition")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.folder = tk.StringVar(value=str(DEFAULT_FOLDER))
        self.mode = tk.StringVar(value="Load saved model")
        self.components = tk.StringVar(value=str(DEFAULT_K))
        self.closest = tk.StringVar(value="3")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        # Row 1: Folder containing the dataset and its saved model.
        ttk.Label(frame, text="Face folder:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.folder, width=45, state="readonly").grid(row=0, column=1)
        ttk.Button(frame, text="Open folder", command=self._choose_folder).grid(row=0, column=2, padx=10)
        # Row 2: Load the saved PCA values or build them again.
        ttk.Label(frame, text="Model:").grid(row=1, column=0, sticky="w", pady=10)
        ttk.Combobox(
            frame, textvariable=self.mode, state="readonly",
            values=("Load saved model", "Build and save model"), width=24,
        ).grid(row=1, column=1, sticky="w", pady=10)
        # Row 3: Projection dimensions K. Only editable when the model is rebuilt,
        # because a saved model already has its own K.
        ttk.Label(frame, text="Eigenfaces K (integer >= 1):").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=10,
        )
        self.k_entry = ttk.Entry(frame, textvariable=self.components, width=10)
        self.k_entry.grid(row=2, column=1, sticky="w", pady=10)
        # Row 4: How many of the closest training faces to show.
        ttk.Label(frame, text="Closest faces N (integer >= 1):").grid(
            row=3, column=0, sticky="w", padx=(0, 10), pady=10,
        )
        entry = ttk.Entry(frame, textvariable=self.closest, width=10)
        entry.grid(row=3, column=1, sticky="w", pady=10)
        # Enable or disable K every time the model option changes.
        self.mode.trace_add("write", lambda *args: self._update_k_state())
        self._update_k_state()
        return entry

    def _update_k_state(self) -> None:
        state = "normal" if self.mode.get() == "Build and save model" else "disabled"
        self.k_entry.configure(state=state)

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select face dataset folder", parent=self)
        if folder:
            self.folder.set(folder)

    def validate(self) -> bool:
        try:
            folder = Path(self.folder.get())
            if not folder.is_dir():
                raise ValueError("Select a folder for the face images.")
            if self.mode.get() == "Load saved model" and not (folder / MODEL_NAME).is_file():
                raise ValueError(f"No {MODEL_NAME} in this folder. Build the model first.")
            if int(self.closest.get()) < 1:
                raise ValueError("N must be a positive integer.")
            if self.mode.get() == "Build and save model" and int(self.components.get()) < 1:
                raise ValueError("K must be a positive integer.")
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        # K is only read when the model is rebuilt; otherwise keep the default.
        k = int(self.components.get()) if self.mode.get() == "Build and save model" else DEFAULT_K
        self.result = (Path(self.folder.get()), self.mode.get(), k, int(self.closest.get()))


class FaceRecognitionTool(ForensicsTool):
    tool_id = "face_recognition"
    title = "Face recognition"
    category = "Faces"
    description = "Find the N training faces closest to the current image in eigenface space."
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        dialog = _FaceRecognitionDialog(parent)
        if dialog.result is None:
            return None
        folder, mode, k, n = dialog.result
        # The model file is inside the folder selected in the dialog.
        model_path = folder / MODEL_NAME
        # Reuse the loading and PCA code of the eigenface builder.
        builder = EigenfacesTool()
        if mode == "Load saved model":
            # Read the mean, eigenfaces and PCA coefficients without retraining.
            model = builder._load_model(model_path)
            message = "Loaded the saved eigenface model."
        else:
            # The user asked to rebuild it: train with all training faces
            # and project them onto K eigenfaces.
            images, labels, files, shape = builder._load_training(folder)
            model = builder._fit(images, k)
            model.update(train_labels=labels, train_files=files, image_shape=np.asarray(shape))
            # Save it so the next run can load it directly.
            np.savez_compressed(model_path, **model)
            message = f"Trained and saved a model with {len(model['eigenfaces'])} eigenfaces."

        shape = tuple(model["image_shape"])
        # Weights of the test image: w_test = U_K^T (x_test - mean).
        test = self._prepare(document.current, shape)
        weights = model["eigenfaces"] @ (test - model["mean"])
        # Distance to every training face: d_i = ||w_test - w_i||_2.
        distances = np.linalg.norm(model["coefficients"] - weights, axis=1)
        # The N smallest distances are the closest faces; the first one is the prediction.
        nearest = np.argsort(distances)[: min(n, len(distances))]

        names = [Path(str(model["train_files"][i])).name for i in nearest]
        prediction = str(model["train_labels"][nearest[0]])
        gallery = self._visualize(test, shape, folder, model["train_files"], nearest, distances, prediction)
        self._show_gallery(parent, gallery)

        details = {"Model": str(model_path), "Eigenfaces": len(model["eigenfaces"]), "Predicted": prediction}
        for rank, (name, index) in enumerate(zip(names, nearest), start=1):
            details[f"Closest {rank}"] = f"{name} (d = {distances[index]:.3f})"
        return ToolResult(message=f"{message} Closest face: {names[0]}.", details=details)

    def _prepare(self, image: Image.Image, shape: tuple[int, int]) -> np.ndarray:
        # Same preprocessing as training: gray, model size and values from 0 to 1.
        # PIL resize takes (width, height), while shape is (height, width).
        gray = image.convert("L").resize((int(shape[1]), int(shape[0])))
        return (np.asarray(gray, dtype=np.float32) / 255.0).ravel()

    def _visualize(
            self, test: np.ndarray, shape: tuple[int, int], folder: Path, files: np.ndarray,
            nearest: np.ndarray, distances: np.ndarray, prediction: str,
    ) -> Image.Image:
        # Grid with at most 4 columns: the test image plus the N closest faces.
        panels = len(nearest) + 1
        columns = min(4, panels)
        rows = (panels + columns - 1) // columns
        figure = Figure(figsize=(columns * 2, rows * 2.5), layout="constrained")
        # First panel: the test image as the model sees it.
        axes = figure.add_subplot(rows, columns, 1)
        axes.imshow(test.reshape(shape), cmap="gray")
        axes.set_title(f"Test image\npredicted: {prediction}", fontsize=9)
        axes.axis("off")
        for position, index in enumerate(nearest, start=2):
            # Open the original training photo using the path saved in the model.
            with Image.open(folder / str(files[index])) as image:
                face = np.asarray(image.convert("L"))
            axes = figure.add_subplot(rows, columns, position)
            axes.imshow(face, cmap="gray")
            # The file name is the name of this training face.
            axes.set_title(f"{Path(str(files[index])).name}\nd = {distances[index]:.3f}", fontsize=9)
            axes.axis("off")
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA", canvas.get_width_height(), canvas.buffer_rgba(),
        ).convert("RGB")

    def _show_gallery(self, parent: tk.Misc, gallery: Image.Image) -> None:
        # Show the test image and its closest faces in a separate window.
        window = tk.Toplevel(parent)
        window.title("Closest training faces")
        gallery.thumbnail((int(window.winfo_screenwidth() * 0.8), int(window.winfo_screenheight() * 0.75)))
        photo = ImageTk.PhotoImage(gallery, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
