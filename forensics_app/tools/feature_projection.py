"""
Tool that extracts CNN feature vectors of the CIFAR-10 test set, saves them next to
the weights in models/, and projects them onto 2D with t-SNE and/or UMAP.
"""

from __future__ import annotations

from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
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
    model = build_cnn(weights_path, num_classes, passport["architecture"])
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
    for index, (method, points) in enumerate(projections.items()):
        axes = figure.add_subplot(1, len(projections), index + 1)
        # One colour per class, so clusters of the same class are easy to spot.
        for label, name in enumerate(class_names):
            mask = labels == label
            axes.scatter(points[mask, 0], points[mask, 1], s=6, alpha=0.7, label=name, color=f"C{label}")
        axes.set_title(f"{method} ({len(labels)} test images)")
        # The axes of t-SNE and UMAP have no units; only distances between points matter.
        axes.set_xticks([])
        axes.set_yticks([])
    axes.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=3, frameon=False)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")


class _ProjectionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, models: list[Path]) -> None:
        self.models = models
        self.result: tuple[Path, str, str, int] | None = None
        super().__init__(parent, title="Feature projection")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.model_name = tk.StringVar(value=self.models[0].name)
        self.mode = tk.StringVar()
        self._update_mode()
        self.method = tk.StringVar(value=METHODS[2])
        self.points = tk.StringVar(value=str(DEFAULT_POINTS))
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        # Row 1: weights of the CNN that produces the features.
        ttk.Label(frame, text="Weights from models/:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        model = ttk.Combobox(
            frame, textvariable=self.model_name, state="readonly", width=45,
            values=[path.name for path in self.models],
        )
        model.grid(row=0, column=1, sticky="w", pady=5)
        model.bind("<<ComboboxSelected>>", self._update_mode)
        # Row 2: extract once (needs TensorFlow) or reuse the saved .npz.
        ttk.Label(frame, text="Features:").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Combobox(frame, textvariable=self.mode, state="readonly", values=MODES, width=45).grid(
            row=1, column=1, sticky="w", pady=5,
        )
        # Row 3: projection method.
        ttk.Label(frame, text="Projection:").grid(row=2, column=0, sticky="w", pady=5)
        ttk.Combobox(frame, textvariable=self.method, state="readonly", values=METHODS, width=45).grid(
            row=2, column=1, sticky="w", pady=5,
        )
        # Row 4: fewer points are faster; t-SNE on all 10000 can take minutes.
        ttk.Label(frame, text=f"Points (10-{TEST_SIZE}):").grid(row=3, column=0, sticky="w", pady=5)
        ttk.Entry(frame, textvariable=self.points, width=10).grid(row=3, column=1, sticky="w", pady=5)
        return model

    def _update_mode(self, event: tk.Event | None = None) -> None:
        # Load when the selected model already has features; otherwise extract them.
        self.mode.set(MODES[0] if features_path(self._weights()).is_file() else MODES[1])

    def _weights(self) -> Path:
        return next(path for path in self.models if path.name == self.model_name.get())

    def validate(self) -> bool:
        try:
            points = int(self.points.get())
            if not 10 <= points <= TEST_SIZE:
                raise ValueError(f"Points must be an integer between 10 and {TEST_SIZE}.")
            if self.mode.get() == MODES[0] and not features_path(self._weights()).is_file():
                raise ValueError(
                    f"No {features_path(self._weights()).name} in models/. Extract the features first."
                )
        except ValueError as error:
            messagebox.showinfo("Invalid input", str(error), parent=self)
            return False
        return True

    def apply(self) -> None:
        self.result = (self._weights(), self.mode.get(), self.method.get(), int(self.points.get()))


class FeatureProjectionTool(ForensicsTool):
    tool_id = "feature_projection"
    title = "Feature projection (t-SNE, UMAP)"
    category = "Deep learning"
    description = "Extract CNN features of the CIFAR-10 test set and project them onto 2D with t-SNE or UMAP."
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        models = available_weights()
        if not models:
            return ToolResult(message=f"No trained CNN weights found in {MODEL_FOLDER}.")
        dialog = _ProjectionDialog(parent, models)
        if dialog.result is None:
            return None
        weights_path, mode, method, points = dialog.result

        features, labels, class_names, message = self.load_or_extract(weights_path, mode)
        # A stratified subset keeps every class visible and the projection fast.
        indices = sample_per_class(labels, points)
        features, labels = features[indices], labels[indices]

        methods = ("t-SNE", "UMAP") if method == "t-SNE and UMAP" else (method,)
        projections, timings = {}, {}
        for name in methods:
            start = time.perf_counter()
            projections[name] = project(features, name)
            timings[name] = time.perf_counter() - start

        figure = plot_projections(projections, labels, class_names)
        self._show_window(parent, figure, weights_path.name.removesuffix(WEIGHTS_SUFFIX))
        return ToolResult(
            message=f"{message} Projected {len(labels)} points with {method}.",
            details={
                "Weights": weights_path.name,
                "Features file": features_path(weights_path).name,
                "Feature size": features.shape[1],
                "Projected points": len(labels),
                "Points per class": len(labels) // len(class_names),
                **{f"{name} time": f"{seconds:.1f} s" for name, seconds in timings.items()},
            },
        )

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

    def _show_window(self, parent: tk.Misc, figure: Image.Image, model_name: str) -> None:
        # A dataset tool can run without a current image, so show the plot in its own window.
        window = tk.Toplevel(parent)
        window.title(f"Feature projection - {model_name}")
        figure.thumbnail((int(window.winfo_screenwidth() * 0.9), int(window.winfo_screenheight() * 0.75)))
        photo = ImageTk.PhotoImage(figure, master=window)
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.bind("<Escape>", lambda event: window.destroy())
        parent.wait_window(window)
