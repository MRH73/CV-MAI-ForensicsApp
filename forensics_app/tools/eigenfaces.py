"""
Tool that builds K eigenfaces from the provided training face images
and saves the PCA model for later use.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.core.formats import IMAGE_EXTENSIONS
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import style_matplotlib_figure
from .base import ForensicsTool, ResultArtifact, ToolResult

# Use the provided dataset, which already has training and test folders.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "images"
MODEL_NAME = "eigenfaces_model.npz"


def _report(
    progress: Callable[[str, float | None], None] | None,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is not None:
        progress(message, fraction)


class EigenfacesTool(ForensicsTool):
    tool_id = "eigenfaces"
    title = "Eigenface builder (PCA)"
    category = "Faces & Biometrics"
    description = "Train K eigenfaces from the provided faces, or reuse a model with the same K."
    requires_image = False
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True
    keywords = ("eigenfaces", "pca", "faces", "biometrics", "subspace", "components")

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
                    hint="Dataset folder containing the expected train_data/faces/ subfolder and saved model.",
                ),
                FieldSpec(
                    name="mode",
                    label="Model",
                    kind="choice",
                    default="Build and save model",
                    choices=("Load saved model", "Build and save model"),
                    hint="Load saved PCA components or fit a new eigenface subspace.",
                ),
                FieldSpec(
                    name="k",
                    label="Eigenfaces K",
                    kind="int",
                    default=5,
                    min_val=1,
                    hint="Number of principal components (integer >= 1). A different K retrains the model.",
                ),
            ],
            description=self.description,
            submit_label="Run PCA",
            validator=_validate,
        )
        if dialog.result is None:
            return None
        return {
            "folder": Path(dialog.result["folder"]),
            "k": int(dialog.result["k"]),
            "mode": str(dialog.result["mode"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: dict[str, Any],
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult:
        folder = Path(params["folder"])
        k = int(params["k"])
        mode = str(params["mode"])
        if k < 1:
            raise ValueError("K must be a positive integer.")

        model_path = folder / MODEL_NAME
        model: dict[str, np.ndarray] | None = None
        message = ""

        if mode == "Load saved model":
            _report(progress, "Loading saved eigenface model…", 0.2)
            model = self._load_model(model_path)
            message = "Loaded the saved eigenface model without retraining."

        if model is None or len(model["eigenfaces"]) != k:
            _report(progress, "Loading training face images…", 0.2)
            images, labels, files, shape = self._load_training(folder)
            _report(progress, f"Fitting PCA for {k} eigenfaces…", 0.55)
            model = self._fit(images, k)
            # These labels say 'faces'; this dataset has no person names.
            model.update(train_labels=labels, train_files=files, image_shape=np.asarray(shape))
            _report(progress, "Saving eigenface model…", 0.8)
            np.savez_compressed(model_path, **model)
            self._cache_model(model_path, model)
            message = f"Trained and saved a model with {k} eigenfaces."

        shape = tuple(int(dim) for dim in model["image_shape"])
        actual_k = len(model["eigenfaces"])
        variance = float(model["explained_variance_ratio"].sum())

        _report(progress, "Rendering eigenface gallery…", 0.9)
        gallery = self._visualize(model["eigenfaces"], shape)
        _report(progress, "Eigenface builder complete.", 1.0)

        return ToolResult(
            message=message,
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"First {actual_k} Eigenfaces",
                    image=gallery,
                    kind="gallery",
                    subtitle=f"{len(model['train_labels'])} faces · {variance:.1%} explained variance",
                ),
            ),
            highlights={
                "Eigenfaces": str(actual_k),
                "Variance": f"{variance:.1%}",
            },
            details={
                "Training images": len(model["train_labels"]),
                "Training class": "faces",
                "Eigenfaces": actual_k,
                "Image size": f"{shape[1]} x {shape[0]}",
                "Explained variance": f"{variance:.1%}",
                "Model": str(model_path),
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def _model_cache_key(self, path: Path) -> tuple[str, str, int, int]:
        stat = path.stat()
        return ("eigenfaces", str(path.resolve()), stat.st_mtime_ns, stat.st_size)

    def _cache_model(self, path: Path, model: dict[str, np.ndarray]) -> None:
        if path.is_file():
            MODEL_CACHE.set(self._model_cache_key(path), model)

    def _load_model(self, path: Path) -> dict[str, np.ndarray]:
        if not path.is_file():
            raise FileNotFoundError(f"No {path.name} in {path.parent}. Build the model first.")

        def _read_and_validate() -> dict[str, np.ndarray]:
            fields = (
                "mean",
                "eigenfaces",
                "coefficients",
                "explained_variance_ratio",
                "train_labels",
                "train_files",
                "image_shape",
            )
            with np.load(path, allow_pickle=False) as saved:
                if not set(fields).issubset(saved.files):
                    raise ValueError("The saved model is missing PCA arrays or image labels.")
                model = {field: saved[field] for field in fields}

            # Check that the image size, patterns and labels belong to the same model.
            shape = model["image_shape"]
            faces = model["eigenfaces"]
            labels = model["train_labels"]
            if (
                shape.shape != (2,)
                or shape.dtype.kind not in "iu"
                or np.any(shape <= 0)
                or faces.ndim != 2
                or faces.shape[0] < 1
                or faces.shape[1] != int(np.prod(shape))
                or model["mean"].shape != (faces.shape[1],)
                or labels.ndim != 1
                or len(labels) < 2
                or model["train_files"].shape != labels.shape
                or model["coefficients"].shape != (len(labels), len(faces))
                or model["explained_variance_ratio"].shape != (len(faces),)
            ):
                raise ValueError("The saved model has inconsistent array sizes.")
            for field in fields[:4]:
                if model[field].dtype.kind not in "fiu" or not np.isfinite(model[field]).all():
                    raise ValueError("The saved PCA arrays must contain finite numbers.")
            return model

        return MODEL_CACHE.get_or_load(self._model_cache_key(path), _read_and_validate)

    def _load_training(self, folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        images, labels, files = [], [], []
        shape: tuple[int, int] | None = None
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
        if len(images) < 2 or shape is None:
            raise ValueError("At least two face images are required in train_data/faces.")
        return np.asarray(images), np.asarray(labels), np.asarray(files), shape

    def _fit(self, images: np.ndarray, k: int) -> dict[str, np.ndarray]:
        # Centering leaves at most N-1 independent directions for N training images.
        maximum = min(len(images) - 1, images.shape[1])
        if not 1 <= k <= maximum:
            raise ValueError(f"K must be between 1 and {maximum} for this training set.")
        if not np.any(np.ptp(images, axis=0) > 0):
            raise ValueError("Training images must contain some variation.")

        # PCA finds shared patterns in the training faces. K is the pattern count.
        # randomized is a faster approximate calculation; 42 makes it repeatable.
        pca = PCA(n_components=k, svd_solver="randomized", random_state=42)
        pca.fit(images)
        coefficients = pca.transform(images)
        return {
            "mean": pca.mean_,
            "eigenfaces": pca.components_,
            "coefficients": coefficients,
            "explained_variance_ratio": pca.explained_variance_ratio_,
        }

    def _visualize(self, eigenfaces: np.ndarray, shape: tuple[int, int]) -> Image.Image:
        columns = min(4, len(eigenfaces))
        rows = (len(eigenfaces) + columns - 1) // columns
        figure = Figure(figsize=(columns * 2, rows * 2.5), layout="constrained")
        for index, eigenface in enumerate(eigenfaces):
            axes = figure.add_subplot(rows, columns, index + 1)
            # Only the display is rescaled; the saved eigenvectors keep their values.
            axes.imshow(eigenface.reshape(shape), cmap="gray")
            axes.set_title(f"Eigenface {index + 1}", fontsize=9)
            axes.axis("off")
        style_matplotlib_figure(figure)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA",
            canvas.get_width_height(),
            canvas.buffer_rgba(),
        ).convert("RGB")
