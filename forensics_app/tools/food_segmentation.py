"""Tool that runs the U-Net trained on TrayDataset to segment food and compares it with a ground-truth mask."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from typing import Any, Callable
import warnings

import numpy as np
from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.passport_viewer import show_passport_window
from .base import ForensicsTool, LegendItem, ToolResult
from .blood_cell_detection import detector_passport_path, load_detector_passport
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


class FoodSegmentationTool(ForensicsTool):
    tool_id = "food_segmentation"
    title = "Food segmentation (U-Net vs GT)"
    category = "Deep Learning & Vision-Language"
    description = (
        "Segment the food on a tray with the U-Net trained on TrayDataset (models/*.pt with a "
        "segmentation passport) and compare it pixel by pixel with a ground-truth mask."
    )
    requires_image = True
    tool_kind = "overlay"
    keywords = (
        "food",
        "segmentation",
        "u-net",
        "unet",
        "mask",
        "dice",
        "iou",
        "ground truth",
        "pytorch",
        "deep learning",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        models = available_segmenters()
        if not models:
            raise RuntimeError(
                f"No segmentation model found in {MODEL_FOLDER}. Train it with "
                "notebooks/unet_tray_food_segmentation.ipynb and copy unet_tray_traced.pt plus its "
                "_passport.json (task: segmentation) there."
            )

        model_by_name = {path.name: path for path in models}
        first_passport = load_detector_passport(models[0]) or {}
        default_threshold = float(first_passport.get("threshold", DEFAULT_THRESHOLD))
        initial_mask = default_mask_path(document.path)

        fields = [
            FieldSpec(
                "model_name",
                "Segmenter from models/",
                "choice",
                default=models[0].name,
                choices=tuple(path.name for path in models),
                width=40,
            ),
            FieldSpec(
                "threshold",
                "Food probability threshold",
                "float",
                default=default_threshold,
                min_val=0.0,
                max_val=1.0,
                exclusive_min=True,
                exclusive_max=True,
                hint="Probability cutoff strictly inside (0.0, 1.0).",
            ),
            FieldSpec(
                "mask_path",
                "Ground-truth mask",
                "file",
                default=str(initial_mask) if initial_mask else "",
                required=False,
                must_exist=True,
                filetypes=[
                    ("Masks", " ".join(f"*{suffix}" for suffix in MASK_SUFFIXES)),
                    ("All files", "*.*"),
                ],
                hint="Class-index mask (TrayDataset yTest). Leave empty to show predictions only.",
            ),
        ]

        extra_buttons: list[tuple[str, Callable[[dict[str, Any]], None]]] = []
        if any(load_detector_passport(path) is not None for path in models):
            def _view_passport(raw_values: dict[str, Any]) -> None:
                selected = str(raw_values.get("model_name", "")).strip()
                weights_path = model_by_name.get(selected)
                if weights_path is None:
                    raise ValueError("Select a segmenter first.")
                passport = load_detector_passport(weights_path)
                if passport is None:
                    raise ValueError(f"No model passport found for {weights_path.name}.")
                show_passport_window(parent, detector_passport_path(weights_path).name, passport)

            extra_buttons.append(("View Model Passport", _view_passport))

        dialog = ToolFormDialog(
            parent,
            title=self.title,
            fields=fields,
            description=self.description,
            submit_label="Segment",
            extra_buttons=extra_buttons,
        )
        if dialog.result is None:
            return None

        mask_text = str(dialog.result["mask_path"]).strip()
        return {
            "weights_path": model_by_name[dialog.result["model_name"]],
            "threshold": float(dialog.result["threshold"]),
            "mask_path": Path(mask_text) if mask_text else None,
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        if document.current is None:
            return ToolResult(
                message="Open an image before running segmentation.",
                output_kind="overlay",
            )

        weights_path = Path(params["weights_path"])
        threshold = float(params["threshold"])
        raw_mask = params.get("mask_path")
        mask_path = Path(raw_mask) if raw_mask else None

        if progress:
            progress("Loading segmenter passport…", 0.15)
        passport = load_detector_passport(weights_path)
        passport_data = passport or {}
        passport_name = detector_passport_path(weights_path).name if passport is not None else None
        input_size = tuple(int(value) for value in passport_data.get("input_size", DEFAULT_INPUT_SIZE))
        first_food_class = int(passport_data.get("first_food_class", DEFAULT_FIRST_FOOD_CLASS))

        if progress:
            progress(f"Loading {weights_path.name}…", 0.35)
        model = MODEL_CACHE.get_or_load(
            ("unet_segmenter", str(weights_path)),
            lambda: load_segmenter(weights_path),
        )

        if progress:
            progress("Running U-Net segmentation…", 0.65)
        image = document.current.convert("RGB")
        probability = predict_food_probability(model, image, input_size)
        prediction = probability > threshold

        if progress:
            progress("Rendering segmentation overlay…", 0.85)
        ground_truth = read_food_mask(mask_path, image.size, first_food_class) if mask_path else None
        output = draw_overlay(image, prediction, ground_truth)

        details: dict[str, Any] = {
            "Segmenter": weights_path.name,
            "Network input (H x W)": f"{input_size[0]} x {input_size[1]}",
            "Threshold": threshold,
            "Predicted food pixels": f"{prediction.mean():.1%}",
        }
        metrics = passport_data.get("test_metrics")
        if isinstance(metrics, dict) and "dice_mean" in metrics:
            details["Segmenter test Dice"] = f"{float(metrics['dice_mean']):.3f}"

        if ground_truth is None:
            if progress:
                progress("Segmentation complete.", 1.0)
            return ToolResult(
                image=output,
                message=(
                    f"Predicted food (orange) covers {prediction.mean():.1%} of the image. "
                    "No ground-truth mask selected."
                ),
                details=details,
                output_kind="overlay",
                highlights={
                    "Food Area": f"{prediction.mean():.1%}",
                    "Threshold": f"{threshold:g}",
                },
                legend=(LegendItem("Predicted food", "#FF8C00"),),
                passport=passport,
                passport_name=passport_name,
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

        if progress:
            progress("Segmentation complete.", 1.0)
        return ToolResult(
            image=output,
            message=(
                f"Dice {scores.dice:.3f}, IoU {scores.iou:.3f}. Green: food found; red: predicted food "
                "that is not food; blue: food the network missed."
            ),
            details=details,
            output_kind="overlay",
            highlights={
                "Dice": f"{scores.dice:.3f}",
                "IoU": f"{scores.iou:.3f}",
                "Food Area": f"{prediction.mean():.1%}",
                "GT Area": f"{ground_truth.mean():.1%}",
            },
            legend=(
                LegendItem("True positive", "#00AA00"),
                LegendItem("False positive", "#DC1E1E"),
                LegendItem("False negative", "#143CDC"),
            ),
            passport=passport,
            passport_name=passport_name,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
