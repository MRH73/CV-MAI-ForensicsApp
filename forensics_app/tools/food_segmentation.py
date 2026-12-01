"""Tool that runs the U-Net trained on TrayDataset to segment food and compares it with a ground-truth mask."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import warnings

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .blood_cell_detection import load_detector_passport
from .model_classification import MODEL_FOLDER

SEGMENTER_SUFFIX = ".pt"
MASK_SUFFIXES = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
DEFAULT_THRESHOLD = 0.5
DEFAULT_INPUT_SIZE = (128, 208)  # (height, width) used in the training notebook
DEFAULT_FIRST_FOOD_CLASS = 5     # TrayDataset: classes >= 5 are food
OVERLAY_ALPHA = 0.45
PREDICTION_COLOR = (255, 140, 0)        # predicted food when there is no ground truth
TRUE_POSITIVE_COLOR = (0, 170, 0)       # food in both masks
FALSE_POSITIVE_COLOR = (220, 30, 30)    # predicted food, ground truth says no
FALSE_NEGATIVE_COLOR = (20, 60, 220)    # missed food

# Sibling folders that hold the masks of an image folder (dataset layout -> mask layout).
MASK_FOLDERS = {"images": "masks", "XTest": "yTest", "XTrain": "yTrain"}


@dataclass(frozen=True)
class MaskScores:
    """Pixel-level comparison of a predicted binary mask with the ground truth."""

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @property
    def dice(self) -> float:
        total = 2 * self.true_positives + self.false_positives + self.false_negatives
        return 2 * self.true_positives / total if total else 1.0

    @property
    def iou(self) -> float:
        union = self.true_positives + self.false_positives + self.false_negatives
        return self.true_positives / union if union else 1.0

    @property
    def precision(self) -> float:
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 0.0

    @property
    def recall(self) -> float:
        actual = self.true_positives + self.false_negatives
        return self.true_positives / actual if actual else 0.0

    @property
    def pixel_accuracy(self) -> float:
        total = self.true_positives + self.false_positives + self.false_negatives + self.true_negatives
        return (self.true_positives + self.true_negatives) / total if total else 0.0


def available_segmenters() -> list[Path]:
    """TorchScript weights in models/ whose passport declares a segmentation task."""
    if not MODEL_FOLDER.is_dir():
        return []
    return sorted(
        path for path in MODEL_FOLDER.iterdir()
        if path.is_file() and path.suffix == SEGMENTER_SUFFIX
        and (load_detector_passport(path) or {}).get("task") == "segmentation"
    )


def default_mask_path(image_path: Path | None) -> Path | None:
    """Find the ground-truth mask of an image (images -> masks, XTest -> yTest, same file name)."""
    if image_path is None:
        return None
    folder = MASK_FOLDERS.get(image_path.parent.name)
    if folder is None:
        return None
    mask_folder = image_path.parent.parent / folder
    candidates = [mask_folder / f"{image_path.stem}{suffix}" for suffix in MASK_SUFFIXES]
    return next((path for path in candidates if path.is_file()), None)


def read_food_mask(path: Path, size: tuple[int, int], first_food_class: int) -> np.ndarray:
    """Read a class-index mask, resize it (NEAREST) to ``size`` and keep food classes as True."""
    mask = Image.open(path)
    if mask.mode not in ("L", "P", "I", "I;16"):
        mask = Image.fromarray(np.array(mask.convert("RGB"))[..., 0])  # 3 identical channels
    if mask.size != size:
        # NEAREST so that no new class index is invented between two classes.
        mask = mask.resize(size, Image.NEAREST)
    return np.array(mask) >= first_food_class


def load_segmenter(weights_path: Path):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is required. Install it with: pip install torch") from error
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch.jit.load deprecation notice
        return torch.jit.load(str(weights_path), map_location="cpu").eval()


def predict_food_probability(model, image: Image.Image, input_size: tuple[int, int]) -> np.ndarray:
    """Probability of food for every pixel of ``image``, as a float array of shape (height, width).

    The image is resized to the training size, the network output goes through a sigmoid, and the
    probability map is resized back (bilinear) so it lines up with the original image.
    """
    import torch

    height, width = input_size
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb.resize((width, height), Image.BILINEAR), dtype=np.float32) / 255.0
    batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W) in [0, 1]
    with torch.no_grad():
        probability = torch.sigmoid(model(batch))[0, 0].numpy().astype(np.float32)
    resized = Image.fromarray(probability, mode="F").resize(rgb.size, Image.BILINEAR)
    return np.clip(np.asarray(resized), 0.0, 1.0)


def compare_masks(prediction: np.ndarray, ground_truth: np.ndarray) -> MaskScores:
    return MaskScores(
        true_positives=int(np.sum(prediction & ground_truth)),
        false_positives=int(np.sum(prediction & ~ground_truth)),
        false_negatives=int(np.sum(~prediction & ground_truth)),
        true_negatives=int(np.sum(~prediction & ~ground_truth)),
    )


def draw_overlay(image: Image.Image, prediction: np.ndarray, ground_truth: np.ndarray | None) -> Image.Image:
    """Tint predicted food; with ground truth, colour true/false positives and false negatives."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    layers = (
        [(prediction, PREDICTION_COLOR)] if ground_truth is None else [
            (prediction & ground_truth, TRUE_POSITIVE_COLOR),
            (prediction & ~ground_truth, FALSE_POSITIVE_COLOR),
            (~prediction & ground_truth, FALSE_NEGATIVE_COLOR),
        ]
    )
    for region, color in layers:
        pixels[region] = (1 - OVERLAY_ALPHA) * pixels[region] + OVERLAY_ALPHA * np.array(color, dtype=np.float32)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


class _FoodSegmentationDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, models: list[Path], mask_path: Path | None) -> None:
        self.models = models
        self.mask_path = mask_path
        self.result: tuple[Path, float, Path | None] | None = None
        super().__init__(parent, title="Food segmentation (trained U-Net)")

    def body(self, master: tk.Misc) -> tk.Widget:
        passport = load_detector_passport(self.models[0]) or {}
        self.model_name = tk.StringVar(value=self.models[0].name)
        self.threshold = tk.StringVar(value=str(passport.get("threshold", DEFAULT_THRESHOLD)))
        self.mask = tk.StringVar(value=str(self.mask_path) if self.mask_path else "")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Segmenter from models/:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        model = ttk.Combobox(
            frame, textvariable=self.model_name, values=[path.name for path in self.models],
            state="readonly", width=38,
        )
        model.grid(row=0, column=1, columnspan=2, sticky="we", pady=(0, 8))

        ttk.Label(frame, text="Food probability threshold (0-1):").grid(row=1, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.threshold, width=10).grid(row=1, column=1, sticky="w", pady=(0, 8))

        ttk.Label(frame, text="Ground-truth mask:").grid(row=2, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.mask, width=38).grid(row=2, column=1, sticky="we")
        ttk.Button(frame, text="Browse...", command=self._browse).grid(row=2, column=2, padx=(6, 0))
        ttk.Label(
            frame, text="Class-index mask (TrayDataset yTest). Leave empty to show the prediction only.",
            foreground="gray",
        ).grid(row=3, column=1, columnspan=2, sticky="w")
        return model

    def _browse(self) -> None:
        initial = Path(self.mask.get()).parent if self.mask.get() else None
        path = filedialog.askopenfilename(
            parent=self, title="Ground-truth mask",
            initialdir=str(initial) if initial and initial.is_dir() else None,
            filetypes=[("Masks", " ".join(f"*{suffix}" for suffix in MASK_SUFFIXES)), ("All files", "*.*")],
        )
        if path:
            self.mask.set(path)

    def validate(self) -> bool:
        try:
            threshold = float(self.threshold.get())
            if not 0 < threshold < 1:
                raise ValueError
        except ValueError:
            messagebox.showinfo("Invalid input", "The threshold must be in (0, 1).", parent=self)
            return False
        mask = self.mask.get().strip()
        if mask and not Path(mask).is_file():
            messagebox.showinfo("Invalid input", f"Mask file not found:\n{mask}", parent=self)
            return False
        return True

    def apply(self) -> None:
        mask = self.mask.get().strip()
        self.result = (
            next(path for path in self.models if path.name == self.model_name.get()),
            float(self.threshold.get()),
            Path(mask) if mask else None,
        )


class FoodSegmentationTool(ForensicsTool):
    tool_id = "food_segmentation"
    title = "Trained U-Net: food segmentation"
    category = "Deep learning"
    description = (
        "Segment the food on a tray with the U-Net trained on TrayDataset (models/*.pt with a "
        "segmentation passport) and compare it pixel by pixel with a ground-truth mask."
    )
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if document.current is None:
            return ToolResult(message="Open an image before running segmentation.")

        models = available_segmenters()
        if not models:
            return ToolResult(message=(
                f"No segmentation model found in {MODEL_FOLDER}. Train it with "
                "notebooks/unet_tray_food_segmentation.ipynb and copy unet_tray_traced.pt plus its "
                "_passport.json (task: segmentation) there."
            ))

        dialog = _FoodSegmentationDialog(parent, models, default_mask_path(document.path))
        if dialog.result is None:
            return None
        weights_path, threshold, mask_path = dialog.result

        passport = load_detector_passport(weights_path) or {}
        input_size = tuple(int(value) for value in passport.get("input_size", DEFAULT_INPUT_SIZE))
        first_food_class = int(passport.get("first_food_class", DEFAULT_FIRST_FOOD_CLASS))
        image = document.current.convert("RGB")

        probability = predict_food_probability(load_segmenter(weights_path), image, input_size)
        prediction = probability > threshold
        ground_truth = read_food_mask(mask_path, image.size, first_food_class) if mask_path else None
        output = draw_overlay(image, prediction, ground_truth)

        details: dict[str, object] = {
            "Segmenter": weights_path.name,
            "Network input (H x W)": f"{input_size[0]} x {input_size[1]}",
            "Threshold": threshold,
            "Predicted food pixels": f"{prediction.mean():.1%}",
        }
        metrics = passport.get("test_metrics")
        if isinstance(metrics, dict) and "dice_mean" in metrics:
            details["Segmenter test Dice"] = f"{float(metrics['dice_mean']):.3f}"

        if ground_truth is None:
            return ToolResult(
                image=output,
                message=f"Predicted food (orange) covers {prediction.mean():.1%} of the image. No ground-truth mask selected.",
                details=details,
            )

        scores = compare_masks(prediction, ground_truth)
        details.update({
            "Ground-truth mask": mask_path.name,
            "Ground-truth food pixels": f"{ground_truth.mean():.1%}",
            "Dice": f"{scores.dice:.3f}",
            "IoU": f"{scores.iou:.3f}",
            "Precision": f"{scores.precision:.3f}",
            "Recall": f"{scores.recall:.3f}",
            "Pixel accuracy": f"{scores.pixel_accuracy:.3f}",
            "True positive pixels (green)": scores.true_positives,
            "False positive pixels (red)": scores.false_positives,
            "False negative pixels (blue)": scores.false_negatives,
        })
        return ToolResult(
            image=output,
            message=(
                f"Dice {scores.dice:.3f}, IoU {scores.iou:.3f}. Green: food found; red: predicted food "
                "that is not food; blue: food the network missed."
            ),
            details=details,
        )
