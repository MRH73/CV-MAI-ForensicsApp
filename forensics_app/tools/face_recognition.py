"""
Tool that recognizes the current face image with the eigenface model
and shows the closest training faces with their names.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import style_matplotlib_figure
from .base import ForensicsTool, ResultArtifact, ToolResult
from .eigenfaces import EigenfacesTool

# Folder with train_data, test_data and the saved eigenfaces_model.npz.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "images"
MODEL_NAME = "eigenfaces_model.npz"
# Default number of eigenfaces K, used only when the model is trained here.
DEFAULT_K = 20


def _report(
    progress: Callable[[str, float | None], None] | None,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is not None:
        progress(message, fraction)


class FaceRecognitionTool(ForensicsTool):
    tool_id = "face_recognition"
    title = "Face recognition (Eigenfaces)"
    category = "Faces & Biometrics"
    description = "Find the N training faces closest to the current image in eigenface space."
    requires_image = True
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True
    keywords = ("face", "recognition", "eigenfaces", "pca", "nearest", "biometrics")

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        def _validate(values: dict[str, Any]) -> str | None:
            folder = Path(values["folder"])
            if values["mode"] == "Load saved model" and not (folder / MODEL_NAME).is_file():
                return f"No {MODEL_NAME} in this folder. Build the model first."
            if values["mode"] == "Build and save model" and not (folder / "train_data" / "faces").is_dir():
                return "Select the dataset folder containing train_data/faces/."
            return None

        dialog = ToolFormDialog(
            parent,
            self.title,
            fields=[
                FieldSpec(
                    name="folder",
                    label="Face folder",
                    kind="folder",
                    default=str(DEFAULT_FOLDER),
                    must_exist=True,
                    hint="Dataset folder containing train_data/faces/ and eigenfaces_model.npz.",
                ),
                FieldSpec(
                    name="mode",
                    label="Model",
                    kind="choice",
                    default="Load saved model",
                    choices=("Load saved model", "Build and save model"),
                    hint="Reuse an existing saved PCA model or retrain from train_data/faces/.",
                ),
                FieldSpec(
                    name="k",
                    label="Eigenfaces K",
                    kind="int",
                    default=DEFAULT_K,
                    min_val=1,
                    enabled_when=lambda values: values.get("mode") == "Build and save model",
                    hint="Projection dimension K (used only when rebuilding the model).",
                ),
                FieldSpec(
                    name="n",
                    label="Closest faces N",
                    kind="int",
                    default=3,
                    min_val=1,
                    hint="Number of nearest training faces to include in the gallery.",
                ),
            ],
            description=self.description,
            submit_label="Recognize Face",
            validator=_validate,
        )
        if dialog.result is None:
            return None
        k_value = dialog.result["k"]
        return {
            "folder": Path(dialog.result["folder"]),
            "mode": str(dialog.result["mode"]),
            "k": int(k_value) if k_value is not None else DEFAULT_K,
            "n": int(dialog.result["n"]),
        }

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
        k = int(params.get("k") or DEFAULT_K)
        n = int(params["n"])
        if n < 1:
            raise ValueError("N must be a positive integer.")

        model_path = folder / MODEL_NAME
        # Reuse the loading and PCA code of the eigenface builder.
        builder = EigenfacesTool()
        if mode == "Load saved model":
            _report(progress, "Loading saved eigenface model…", 0.25)
            model = builder._load_model(model_path)
            message = "Loaded the saved eigenface model."
        else:
            _report(progress, "Loading training face images…", 0.15)
            images, labels, files, shape = builder._load_training(folder)
            _report(progress, f"Fitting PCA for {k} eigenfaces…", 0.45)
            model = builder._fit(images, k)
            model.update(train_labels=labels, train_files=files, image_shape=np.asarray(shape))
            _report(progress, "Saving eigenface model…", 0.65)
            np.savez_compressed(model_path, **model)
            builder._cache_model(model_path, model)
            message = f"Trained and saved a model with {len(model['eigenfaces'])} eigenfaces."

        shape = tuple(int(dim) for dim in model["image_shape"])
        _report(progress, "Projecting query image into eigenface space…", 0.75)
        # Weights of the test image: w_test = U_K^T (x_test - mean).
        test = self._prepare(document.current, shape)
        weights = model["eigenfaces"] @ (test - model["mean"])
        # Distance to every training face: d_i = ||w_test - w_i||_2.
        distances = np.linalg.norm(model["coefficients"] - weights, axis=1)
        # The N smallest distances are the closest faces; the first one is the prediction.
        nearest = np.argsort(distances)[: min(n, len(distances))]

        names = [Path(str(model["train_files"][i])).name for i in nearest]
        prediction = str(model["train_labels"][nearest[0]])

        _report(progress, "Rendering closest training faces…", 0.9)
        gallery = self._visualize(test, shape, folder, model["train_files"], nearest, distances, prediction)
        _report(progress, "Face recognition complete.", 1.0)

        details: dict[str, Any] = {
            "Model": str(model_path),
            "Eigenfaces": len(model["eigenfaces"]),
            "Predicted": prediction,
        }
        for rank, (name, index) in enumerate(zip(names, nearest), start=1):
            details[f"Closest {rank}"] = f"{name} (d = {distances[index]:.3f})"

        return ToolResult(
            message=f"{message} Closest face: {names[0]}.",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title="Closest Training Faces",
                    image=gallery,
                    kind="gallery",
                    subtitle=f"Top {len(nearest)} matches in {len(model['eigenfaces'])}D eigenface space",
                ),
            ),
            highlights={
                "Closest": names[0],
                "Distance": f"{distances[nearest[0]]:.3f}",
            },
            details=details,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def _prepare(self, image: Image.Image, shape: tuple[int, int]) -> np.ndarray:
        # Same preprocessing as training: gray, model size and values from 0 to 1.
        # PIL resize takes (width, height), while shape is (height, width).
        gray = image.convert("L").resize((int(shape[1]), int(shape[0])))
        return (np.asarray(gray, dtype=np.float32) / 255.0).ravel()

    def _visualize(
        self,
        test: np.ndarray,
        shape: tuple[int, int],
        folder: Path,
        files: np.ndarray,
        nearest: np.ndarray,
        distances: np.ndarray,
        prediction: str,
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
        style_matplotlib_figure(figure)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA",
            canvas.get_width_height(),
            canvas.buffer_rgba(),
        ).convert("RGB")
