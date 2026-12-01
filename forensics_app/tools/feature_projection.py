"""
Tool that extracts CNN feature vectors of the CIFAR-10 test set, saves them next to
the weights in models/, and projects them onto 2D with t-SNE and/or UMAP.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import tkinter as tk
from typing import Any, Callable

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.passport_viewer import show_passport_window
from forensics_app.ui.theme import style_matplotlib_figure
from .base import ForensicsTool, ResultArtifact, ToolResult
from .model_classification import (
    MODEL_FOLDER, WEIGHTS_SUFFIX, available_weights, build_cnn, load_passport,
)

# Saved next to the weights (models/ is shared in git, datasets/ is not).
# Each model has its own file. The original shared file stays valid for the weights it records.
FEATURES_NAME = "cifar10_test_features.npz"
FEATURES_SUFFIX = "_test_features.npz"
MODES = ("Load saved features", "Extract and save features")
METHODS = ("t-SNE", "UMAP", "t-SNE and UMAP")
DEFAULT_POINTS = 2000
TEST_SIZE = 10000
SEED = 42


def _saved_weights_name(path: Path) -> str | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        return str(saved["weights"]) if "weights" in saved.files else None


def features_path(weights_path: Path) -> Path:
    shared = weights_path.with_name(FEATURES_NAME)
    if _saved_weights_name(shared) == weights_path.name:
        return shared
    model_name = weights_path.name.removesuffix(WEIGHTS_SUFFIX)
    return weights_path.with_name(f"{model_name}{FEATURES_SUFFIX}")


def _preprocess_batch(images: np.ndarray, passport: dict) -> np.ndarray:
    """Apply the input size and pixel scaling recorded in the model passport."""
    import tensorflow as tf

    height, width = passport["input_size"]
    batch = images.astype(np.float32)
    if batch.shape[1:3] != (height, width):
        batch = tf.image.resize(batch, (height, width)).numpy()
    if passport["preprocessing"]["mode"] == "inception_v3_preprocess_input":
        return tf.keras.applications.inception_v3.preprocess_input(batch)
    return batch / 255.0


def extract_test_features(weights_path: Path, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Penultimate-layer feature vector for every CIFAR-10 test image."""
    try:
        from tensorflow.keras import Model
        from tensorflow.keras.datasets import cifar10
    except ImportError as error:
        raise RuntimeError("TensorFlow is required to extract CNN features.") from error

    _, passport = load_passport(weights_path)
    architecture = passport["architecture"]
    model = MODEL_CACHE.get_or_load(
        ("cnn", str(weights_path), architecture),
        lambda: build_cnn(weights_path, num_classes, architecture),
    )
    # The first call downloads CIFAR-10 (~170 MB) to ~/.keras/datasets; later calls reuse it.
    (_, _), (x_test, y_test) = cifar10.load_data()
    # Input of the final classification layer: the feature vector the classifier sees
    # (128 values for the VGG model, 2048 for InceptionV3).
    extractor = Model(inputs=model.inputs, outputs=model.layers[-1].input)
    # Work in batches: all test images at 299x299 would need about 10 GB of memory.
    batch_size = 32 if passport["input_size"][0] > 32 else 256
    features = [
        extractor.predict_on_batch(_preprocess_batch(x_test[start:start + batch_size], passport))
        for start in range(0, len(x_test), batch_size)
    ]
    return np.concatenate(features).astype(np.float32), y_test.ravel().astype(np.int64)


def save_features(path: Path, features: np.ndarray, labels: np.ndarray,
                  class_names: list[str], weights_name: str) -> None:
    np.savez_compressed(
        path, features=features, labels=labels,
        class_names=np.asarray(class_names), weights=np.asarray(weights_name),
    )


def load_features(path: Path, weights_name: str) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Saved features, or None when they were extracted with other weights."""
    with np.load(path, allow_pickle=False) as saved:
        if not {"features", "labels", "class_names"}.issubset(saved.files):
            raise ValueError(f"{path.name} is missing features, labels or class names.")
        # Files made in the notebook have no weights name; files made by this tool do.
        if "weights" in saved.files and str(saved["weights"]) != weights_name:
            return None
        features, labels = saved["features"], saved["labels"]
        class_names = [str(name) for name in saved["class_names"]]
    if (features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels)
            or len(labels) < 2 or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= len(class_names)):
        raise ValueError(f"{path.name} has inconsistent array sizes or labels.")
    if not np.isfinite(features).all():
        raise ValueError(f"{path.name} must contain finite feature values.")
    return features, labels, class_names


def sample_per_class(labels: np.ndarray, points: int, seed: int = SEED) -> np.ndarray:
    """Indices of about points/num_classes random samples of each class, so all classes show."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class = max(1, points // len(classes))
    indices = [
        rng.choice(np.flatnonzero(labels == label), min(per_class, np.sum(labels == label)), replace=False)
        for label in classes
    ]
    return np.sort(np.concatenate(indices))


def project(features: np.ndarray, method: str) -> np.ndarray:
    """Project the feature vectors onto 2D. Close points have similar features."""
    if method == "t-SNE":
        from sklearn.manifold import TSNE

        # Perplexity is roughly the number of neighbours each point looks at.
        perplexity = min(30.0, len(features) - 1)
        tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=SEED)
        return tsne.fit_transform(features)
    if method == "UMAP":
        try:
            import umap
        except ImportError as error:
            raise RuntimeError("Install umap-learn to use UMAP: pip install umap-learn") from error
        # n_neighbors balances local detail (small) against global structure (large).
        reducer = umap.UMAP(
            n_components=2, n_neighbors=min(15, len(features) - 1), min_dist=0.1, random_state=SEED,
        )
        return reducer.fit_transform(features)
    raise ValueError(f"Unknown projection method: {method}")


def plot_projections(projections: dict[str, np.ndarray], labels: np.ndarray,
                     class_names: list[str]) -> Image.Image:
    figure = Figure(figsize=(6.5 * len(projections), 6), layout="constrained")
    axes_list = []
    for index, (method, points) in enumerate(projections.items()):
        axes = figure.add_subplot(1, len(projections), index + 1)
        axes_list.append(axes)
        # One colour per class, so clusters of the same class are easy to spot.
        for label, name in enumerate(class_names):
            mask = labels == label
            axes.scatter(points[mask, 0], points[mask, 1], s=6, alpha=0.7, label=name, color=f"C{label}")
        axes.set_title(f"{method} ({len(labels)} test images)")
        # The axes of t-SNE and UMAP have no units; only distances between points matter.
        axes.set_xticks([])
        axes.set_yticks([])
    if axes_list:
        axes_list[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3, frameon=True)
    style_matplotlib_figure(figure, axes_list)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")


class FeatureProjectionTool(ForensicsTool):
    tool_id = "feature_projection"
    title = "Embedding projection (t-SNE / UMAP)"
    category = "Deep Learning & Vision-Language"
    description = (
        "Extract or load CNN feature vectors of the CIFAR-10 test set and project them onto 2D "
        "with t-SNE and/or UMAP."
    )
    requires_image = False
    tool_kind = "artifact"
    keywords = (
        "embedding",
        "projection",
        "t-sne",
        "tsne",
        "umap",
        "features",
        "cnn",
        "cifar-10",
        "manifold",
        "visualization",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        models = available_weights()
        if not models:
            raise RuntimeError(f"No trained CNN weights found in {MODEL_FOLDER}.")

        model_by_name = {path.name: path for path in models}
        default_mode = MODES[0] if features_path(models[0]).is_file() else MODES[1]

        fields = [
            FieldSpec(
                "model_name",
                "Weights from models/",
                "choice",
                default=models[0].name,
                choices=tuple(path.name for path in models),
                width=45,
            ),
            FieldSpec(
                "mode",
                "Features",
                "choice",
                default=default_mode,
                choices=MODES,
                width=45,
                hint="Reuse saved .npz features or extract them once from CIFAR-10.",
            ),
            FieldSpec(
                "method",
                "Projection",
                "choice",
                default=METHODS[2],
                choices=METHODS,
                width=45,
            ),
            FieldSpec(
                "points",
                f"Points (10–{TEST_SIZE})",
                "int",
                default=DEFAULT_POINTS,
                min_val=10,
                max_val=TEST_SIZE,
                hint="Stratified sample across classes; fewer points project faster.",
            ),
        ]

        def _validate(values: dict[str, Any]) -> str | None:
            weights_path = model_by_name[values["model_name"]]
            if values["mode"] == MODES[0] and not features_path(weights_path).is_file():
                return (
                    f"No {features_path(weights_path).name} in models/. "
                    "Switch to 'Extract and save features' first."
                )
            return None

        def _view_passport(raw_values: dict[str, Any]) -> None:
            selected = str(raw_values.get("model_name", "")).strip()
            weights_path = model_by_name.get(selected)
            if weights_path is None:
                raise ValueError("Select a CNN weights file first.")
            passport_file, passport = load_passport(weights_path)
            show_passport_window(parent, passport_file.name, passport)

        dialog = ToolFormDialog(
            parent,
            title=self.title,
            fields=fields,
            description=self.description,
            submit_label="Project",
            extra_buttons=[("View Model Passport", _view_passport)],
            validator=_validate,
        )
        if dialog.result is None:
            return None

        return {
            "weights_path": model_by_name[dialog.result["model_name"]],
            "mode": str(dialog.result["mode"]),
            "method": str(dialog.result["method"]),
            "points": int(dialog.result["points"]),
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        weights_path = Path(params["weights_path"])
        mode = str(params["mode"])
        method = str(params["method"])
        points = int(params["points"])

        if progress:
            progress(
                "Loading feature vectors…" if mode == MODES[0] else "Extracting feature vectors…",
                0.15,
            )
        features, labels, class_names, message = self.load_or_extract(weights_path, mode)

        # A stratified subset keeps every class visible and the projection fast.
        indices = sample_per_class(labels, points)
        features, labels = features[indices], labels[indices]

        methods = ("t-SNE", "UMAP") if method == "t-SNE and UMAP" else (method,)
        projections: dict[str, np.ndarray] = {}
        timings: dict[str, float] = {}
        for idx, name in enumerate(methods):
            if progress:
                frac = 0.35 + (0.45 * idx / len(methods))
                progress(f"Running {name}…", frac)
            start = time.perf_counter()
            projections[name] = project(features, name)
            timings[name] = time.perf_counter() - start

        if progress:
            progress("Rendering projection figure…", 0.9)
        figure = plot_projections(projections, labels, class_names)
        model_stem = weights_path.name.removesuffix(WEIGHTS_SUFFIX)

        passport_file = None
        passport = None
        try:
            passport_file, passport = load_passport(weights_path)
        except (OSError, ValueError, json.JSONDecodeError):
            passport_file, passport = None, None

        if progress:
            progress("Projection complete.", 1.0)
        return ToolResult(
            message=f"{message} Projected {len(labels)} points with {method}.",
            details={
                "Weights": weights_path.name,
                "Features file": features_path(weights_path).name,
                "Feature size": int(features.shape[1]),
                "Projected points": len(labels),
                "Points per class": len(labels) // len(class_names) if class_names else 0,
                **{f"{name} time": f"{seconds:.1f} s" for name, seconds in timings.items()},
            },
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title=f"Feature Projection — {model_stem}",
                    image=figure,
                    kind="chart",
                    subtitle=f"{method} · {len(labels)} stratified test samples",
                ),
            ),
            highlights={
                "Points": str(len(labels)),
                "Method": method,
            },
            passport=passport,
            passport_name=passport_file.name if passport_file is not None else None,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    def load_or_extract(self, weights_path: Path, mode: str):
        path = features_path(weights_path)
        if mode == MODES[0] and path.is_file():
            loaded = load_features(path, weights_path.name)
            # Reuse them only if they come from these same weights.
            if loaded is not None:
                return (*loaded, f"Loaded {len(loaded[1])} saved feature vectors.")

        _, passport = load_passport(weights_path)
        class_names = [str(name) for name in passport["class_names"]]
        features, labels = extract_test_features(weights_path, len(class_names))
        # Save them so the next projection does not need TensorFlow or the dataset.
        save_features(path, features, labels, class_names, weights_path.name)
        return features, labels, class_names, f"Extracted and saved {len(labels)} feature vectors."
