"""
Tool that groups SIFT descriptors into visual words using K-Means
and shows a representative image patch for each word.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from skimage import feature
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.core.formats import IMAGE_EXTENSIONS
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import style_matplotlib_figure
from .base import ForensicsTool, ResultArtifact, ToolResult

# Default dataset: one subfolder of training images per class.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "datasets" / "Caltech_101_subset"
# Saved inside the training folder, so the histogram and classification tools can load it.
MODEL_NAME = "codebook_model.npz"
# Size of the saved patch that represents each visual word.
PATCH_SIZE = 32
# K = words per class x number of classes (10 x num_classes in Set 7).
DEFAULT_WORDS_PER_CLASS = 10


def _report(
    progress: Callable[[str, float | None], None] | None,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is not None:
        progress(message, fraction)


class CodebookConstructionTool(ForensicsTool):
    tool_id = "codebook_construction"
    title = "Codebook construction"
    category = "Bag of Visual Words"
    description = "Cluster SIFT descriptors using a configurable number of words per class and visualize them."
    requires_image = False
    tool_kind = "artifact"
    supports_async = True
    is_heavy = True
    keywords = ("codebook", "bovw", "sift", "kmeans", "visual words", "clustering")

    def __init__(self) -> None:
        self.codebook: np.ndarray | None = None

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        def _validate(values: dict[str, Any]) -> str | None:
            folder = Path(values["folder"])
            if values["mode"] == "Load saved model" and not (folder / MODEL_NAME).is_file():
                return f"No {MODEL_NAME} in this folder. Build the model first."
            return None

        dialog = ToolFormDialog(
            parent,
            self.title,
            fields=[
                FieldSpec(
                    name="folder",
                    label="Training folder",
                    kind="folder",
                    default=str(DEFAULT_FOLDER),
                    must_exist=True,
                    hint="Training dataset folder containing one subfolder of images per class.",
                ),
                FieldSpec(
                    name="mode",
                    label="Model",
                    kind="choice",
                    default="Build and save model",
                    choices=("Load saved model", "Build and save model"),
                    hint="Load codebook_model.npz from disk or run SIFT + K-Means clustering.",
                ),
                FieldSpec(
                    name="words_per_class",
                    label="Words per class",
                    kind="int",
                    default=DEFAULT_WORDS_PER_CLASS,
                    min_val=1,
                    hint="Total visual words K = words per class × number of classes (integer >= 1).",
                ),
            ],
            description=self.description,
            submit_label="Build Codebook",
            validator=_validate,
        )
        if dialog.result is None:
            return None
        return {
            "folder": Path(dialog.result["folder"]),
            "mode": str(dialog.result["mode"]),
            "words_per_class": int(dialog.result["words_per_class"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: dict[str, Any],
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult:
        folder = Path(params["folder"])
        mode = str(params["mode"])
        words_per_class = (
            int(params["words_per_class"]) if params.get("words_per_class") is not None else None
        )
        if words_per_class is not None and words_per_class < 1:
            raise ValueError("Words per class must be an integer of at least 1.")

        model, message = self.load_or_build(
            folder,
            mode,
            words_per_class,
            progress=lambda msg, frac: _report(
                progress, msg, None if frac is None else 0.85 * frac
            ),
        )
        self.codebook = model["codebook"]
        k = len(self.codebook)

        _report(progress, "Rendering visual words patch grid…", 0.9)
        # A centre is a vector, not an image. Show the saved patch of its nearest descriptor.
        gallery = self._visualize(list(model["patches"]))
        _report(progress, "Codebook construction complete.", 1.0)

        return ToolResult(
            message=message,
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"Visual Words Codebook (K={k})",
                    image=gallery,
                    kind="gallery",
                    subtitle=f"{len(model['classes'])} classes · {int(model['descriptors'])} SIFT descriptors",
                ),
            ),
            highlights={
                "Visual Words": str(k),
                "Classes": str(len(model["classes"])),
            },
            details={
                "Classes": len(model["classes"]),
                "Images": int(model["images"]),
                "Words per class": k // len(model["classes"]),
                "Descriptors": int(model["descriptors"]),
                "Visual words K": k,
                "Codebook shape": self.codebook.shape,
                "Model": str(folder / MODEL_NAME),
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def load_or_build(
        self,
        folder: Path,
        mode: str,
        words_per_class: int | None,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> tuple[dict[str, np.ndarray], str]:
        # Also used by the histogram and classification tools.
        # words_per_class=None reuses the saved codebook with its own K.
        model_path = folder / MODEL_NAME
        model: dict[str, np.ndarray] | None = None
        message = ""
        if mode == "Load saved model":
            _report(progress, "Loading saved visual codebook…", 0.3)
            # Read the saved visual words. No SIFT or K-Means happens here.
            model = self._load_model(model_path)
            message = "Loaded the saved codebook without clustering again."
        if model is None or (
            words_per_class is not None
            and len(model["codebook"]) != words_per_class * len(model["classes"])
        ):
            # A different K always runs K-Means again with all training images.
            model = self._build(folder, words_per_class or DEFAULT_WORDS_PER_CLASS, progress=progress)
            _report(progress, "Saving visual codebook…", 0.9)
            # Save the visual words, classes and patches in one file.
            np.savez_compressed(model_path, **model)
            self._cache_model(model_path, model)
            message = f"Built and saved a codebook with {len(model['codebook'])} visual words."
        _report(progress, "Codebook ready.", 1.0)
        return model, message

    def _model_cache_key(self, path: Path) -> tuple[str, str, int, int]:
        stat = path.stat()
        return ("bovw_codebook", str(path.resolve()), stat.st_mtime_ns, stat.st_size)

    def _cache_model(self, path: Path, model: dict[str, np.ndarray]) -> None:
        if path.is_file():
            MODEL_CACHE.set(self._model_cache_key(path), model)

    def _build(
        self,
        folder: Path,
        words_per_class: int,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> dict[str, np.ndarray]:
        _report(progress, "Extracting SIFT descriptors from training classes…", 0.1)
        descriptors, patches, classes, image_count = self._extract(folder, progress=progress)
        # K depends on the number of classes, not the number of images.
        k = words_per_class * len(classes)
        if len(descriptors) < k or len(np.unique(descriptors, axis=0)) < k:
            raise ValueError(f"At least {k} different descriptors are needed for {k} visual words.")

        _report(progress, f"Clustering {len(descriptors)} descriptors into {k} visual words…", 0.65)
        # Each learned centre is one visual word in the codebook.
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=0).fit(descriptors)
        codebook = kmeans.cluster_centers_
        # Keep the patch of the descriptor nearest to each centre, at the same size,
        # so a loaded codebook can be shown without extracting SIFT again.
        nearest = pairwise_distances_argmin(codebook, descriptors)
        word_patches = np.stack(
            [np.asarray(patches[index].resize((PATCH_SIZE, PATCH_SIZE))) for index in nearest]
        )
        return {
            "codebook": codebook,
            "classes": np.asarray(classes),
            "patches": word_patches,
            "images": np.asarray(image_count),
            "descriptors": np.asarray(len(descriptors)),
        }

    def _load_model(self, path: Path) -> dict[str, np.ndarray]:
        if not path.is_file():
            raise FileNotFoundError(f"No {path.name} in {path.parent}. Build the model first.")

        def _read_and_validate() -> dict[str, np.ndarray]:
            fields = ("codebook", "classes", "patches", "images", "descriptors")
            with np.load(path, allow_pickle=False) as saved:
                if not set(fields).issubset(saved.files):
                    raise ValueError("The saved codebook is missing some arrays. Build the model again.")
                model = {field: saved[field] for field in fields}

            # Check that the visual words, patches and classes belong to the same model.
            codebook = model["codebook"]
            if (
                codebook.ndim != 2
                or len(codebook) < 1
                or not np.isfinite(codebook).all()
                or model["classes"].ndim != 1
                or len(model["classes"]) < 1
                or model["patches"].shape != (len(codebook), PATCH_SIZE, PATCH_SIZE)
            ):
                raise ValueError("The saved codebook has inconsistent array sizes.")
            return model

        return MODEL_CACHE.get_or_load(self._model_cache_key(path), _read_and_validate)

    def _extract(
        self,
        folder: Path,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> tuple[np.ndarray, list[Image.Image], list[str], int]:
        class_entries: list[tuple[str, list[Path]]] = []
        for class_folder in sorted(folder.iterdir()):
            if not class_folder.is_dir() or class_folder.name.startswith("."):
                continue
            files = sorted(
                path
                for path in class_folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if files:
                class_entries.append((class_folder.name, files))

        if not class_entries:
            raise ValueError("Use a training folder with one image subfolder per class.")

        classes, descriptors, patches = [], [], []
        image_count = 0
        total_images = sum(len(files) for _, files in class_entries)
        processed = 0
        extractor = feature.SIFT()

        for class_name, files in class_entries:
            classes.append(class_name)
            image_count += len(files)
            for path in files:
                processed += 1
                if progress is not None and total_images > 0:
                    _report(
                        progress,
                        f"Extracting SIFT ({processed}/{total_images}: {class_name})…",
                        0.1 + 0.5 * (processed / total_images),
                    )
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
                    row_i, col_i = int(row), int(column)
                    patches.append(
                        gray.crop(
                            (
                                max(0, col_i - 16),
                                max(0, row_i - 16),
                                min(gray.width, col_i + 16),
                                min(gray.height, row_i + 16),
                            )
                        )
                    )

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
        style_matplotlib_figure(figure)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return Image.frombuffer(
            "RGBA",
            canvas.get_width_height(),
            canvas.buffer_rgba(),
        ).convert("RGB")
