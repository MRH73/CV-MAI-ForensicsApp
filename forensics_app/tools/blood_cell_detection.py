"""Tool that runs a YOLO detector trained on blood cells and compares it with ground-truth labels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tkinter as tk
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.passport_viewer import show_passport_window
from .base import ForensicsTool, LegendItem, ToolResult
from .model_classification import MODEL_FOLDER

DETECTOR_SUFFIX = ".pt"
PASSPORT_SUFFIX = "_passport.json"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.5
GROUND_TRUTH_COLOR = (0, 170, 0)
PREDICTION_COLOR = (20, 60, 220)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates of the original image."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None


def detector_passport_path(weights_path: Path) -> Path:
    return weights_path.with_name(f"{weights_path.stem}{PASSPORT_SUFFIX}")


def load_detector_passport(weights_path: Path) -> dict | None:
    """Passport saved by the training notebook, or None if it is missing or unreadable."""
    try:
        with detector_passport_path(weights_path).open(encoding="utf-8") as stream:
            passport = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None
    return passport if isinstance(passport, dict) else None


def available_detectors() -> list[Path]:
    """YOLO weights in models/, listing those with a detection passport first.

    Weights whose passport declares another task (e.g. the U-Net segmenter) are left out.
    """
    if not MODEL_FOLDER.is_dir():
        return []
    weights = sorted(
        path for path in MODEL_FOLDER.iterdir()
        if path.is_file() and path.suffix == DETECTOR_SUFFIX
        and (load_detector_passport(path) or {}).get("task", "detection") == "detection"
    )

    def has_detection_passport(path: Path) -> bool:
        passport = load_detector_passport(path)
        return passport is not None and passport.get("task") == "detection"

    return sorted(weights, key=lambda path: not has_detection_passport(path))


def default_label_path(image_path: Path | None) -> Path | None:
    """Find the YOLO label file of an image from a dataset split (split/images -> split/labels)."""
    if image_path is None:
        return None
    candidates = [image_path.with_suffix(".txt")]
    if image_path.parent.name == "images":
        candidates.insert(0, image_path.parent.parent / "labels" / f"{image_path.stem}.txt")
    return next((path for path in candidates if path.is_file()), None)


def read_yolo_labels(path: Path, width: int, height: int) -> list[Box]:
    """Read 'class x_center y_center width height' lines (normalized 0-1) as pixel boxes."""
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{path.name}, line {number}: expected 5 values, found {len(values)}.")
        try:
            class_id = int(float(values[0]))
            x_center, y_center, box_width, box_height = (float(value) for value in values[1:])
        except ValueError as error:
            raise ValueError(f"{path.name}, line {number}: values must be numeric.") from error
        if class_id < 0 or box_width <= 0 or box_height <= 0:
            raise ValueError(f"{path.name}, line {number}: invalid class id or box size.")
        boxes.append(Box(
            class_id=class_id,
            x1=(x_center - box_width / 2) * width,
            y1=(y_center - box_height / 2) * height,
            x2=(x_center + box_width / 2) * width,
            y2=(y_center + box_height / 2) * height,
        ))
    return boxes


def box_iou(first: Box, second: Box) -> float:
    """Intersection over union of two boxes."""
    inter_width = min(first.x2, second.x2) - max(first.x1, second.x1)
    inter_height = min(first.y2, second.y2) - max(first.y1, second.y1)
    if inter_width <= 0 or inter_height <= 0:
        return 0.0
    intersection = inter_width * inter_height
    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    return intersection / (first_area + second_area - intersection)


def match_detections(
    ground_truth: list[Box], predictions: list[Box], iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Greedy matching, most confident prediction first, same class and IoU >= threshold.

    Returns (prediction index, ground-truth index, IoU) for every true positive.
    """
    order = sorted(
        range(len(predictions)),
        key=lambda index: predictions[index].confidence or 0.0,
        reverse=True,
    )
    used: set[int] = set()
    matches = []
    for prediction_index in order:
        prediction = predictions[prediction_index]
        best_index, best_iou = -1, iou_threshold
        for truth_index, truth in enumerate(ground_truth):
            if truth_index in used or truth.class_id != prediction.class_id:
                continue
            iou = box_iou(prediction, truth)
            if iou >= best_iou:
                best_index, best_iou = truth_index, iou
        if best_index >= 0:
            used.add(best_index)
            matches.append((prediction_index, best_index, best_iou))
    return matches


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _class_name(class_names: dict[int, str], class_id: int) -> str:
    return class_names.get(class_id, f"class {class_id}")


def draw_comparison(
    image: Image.Image,
    ground_truth: list[Box],
    predictions: list[Box],
    class_names: dict[int, str],
) -> Image.Image:
    """Ground truth in green (label above the box) and predictions in blue (label inside)."""
    output = image.convert("RGB")
    draw = ImageDraw.Draw(output)
    line_width = max(2, round(min(output.size) / 320))
    font = _font(max(11, round(min(output.size) / 45)))

    def label(text: str, x: float, y: float, color: tuple[int, int, int]) -> None:
        left, top, right, bottom = draw.textbbox((x, y), text, font=font)
        draw.rectangle((left - 1, top - 1, right + 1, bottom + 1), fill=color)
        draw.text((x, y), text, fill=(255, 255, 255), font=font)

    for box in ground_truth:
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline=GROUND_TRUTH_COLOR, width=line_width)
        text_height = draw.textbbox((0, 0), "Ag", font=font)[3]
        label(_class_name(class_names, box.class_id), box.x1, max(0, box.y1 - text_height - 2), GROUND_TRUTH_COLOR)

    for box in predictions:
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline=PREDICTION_COLOR, width=line_width)
        text = f"{_class_name(class_names, box.class_id)} {box.confidence or 0.0:.2f}"
        label(text, box.x1 + line_width, box.y1 + line_width, PREDICTION_COLOR)
    return output


def _load_custom_yolo(weights_path: Path):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required. Install it with: pip install ultralytics"
        ) from error
    return YOLO(str(weights_path))


def _to_numpy(array_like: Any) -> np.ndarray:
    if hasattr(array_like, "cpu"):
        return array_like.cpu().numpy()
    return np.asarray(array_like)


class BloodCellDetectionTool(ForensicsTool):
    tool_id = "blood_cell_detection"
    title = "Blood cell detection (YOLO vs GT)"
    category = "Deep Learning & Vision-Language"
    description = (
        "Run the YOLO detector trained on blood cells (models/*.pt) and draw ground-truth "
        "boxes (green) next to predicted boxes (blue)."
    )
    requires_image = True
    tool_kind = "overlay"
    keywords = (
        "blood cell",
        "yolo",
        "detection",
        "ground truth",
        "iou",
        "precision",
        "recall",
        "rbc",
        "wbc",
        "deep learning",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        models = available_detectors()
        if not models:
            raise RuntimeError(
                f"No trained YOLO weights (*.pt) found in {MODEL_FOLDER}. "
                "Train them with notebooks/train_yolo_blood_cells.ipynb."
            )

        model_by_name = {path.name: path for path in models}
        first_passport = load_detector_passport(models[0]) or {}
        default_conf = float(first_passport.get("recommended_confidence", DEFAULT_CONFIDENCE))
        initial_labels = default_label_path(document.path)

        fields = [
            FieldSpec(
                "model_name",
                "Detector from models/",
                "choice",
                default=models[0].name,
                choices=tuple(path.name for path in models),
                width=40,
            ),
            FieldSpec(
                "confidence",
                "Confidence threshold",
                "float",
                default=default_conf,
                min_val=0.0,
                max_val=1.0,
                hint="Minimum box confidence in [0.0, 1.0].",
            ),
            FieldSpec(
                "iou_threshold",
                "IoU match threshold",
                "float",
                default=DEFAULT_IOU,
                min_val=0.0,
                max_val=1.0,
                exclusive_min=True,
                hint="Minimum IoU in (0.0, 1.0] to count a true positive.",
            ),
            FieldSpec(
                "label_path",
                "Ground-truth labels (.txt)",
                "file",
                default=str(initial_labels) if initial_labels else "",
                required=False,
                must_exist=True,
                filetypes=[("YOLO labels", "*.txt"), ("All files", "*.*")],
                hint="Leave empty to show predictions only.",
            ),
        ]

        extra_buttons: list[tuple[str, Callable[[dict[str, Any]], None]]] = []
        if any(load_detector_passport(path) is not None for path in models):
            def _view_passport(raw_values: dict[str, Any]) -> None:
                selected = str(raw_values.get("model_name", "")).strip()
                weights_path = model_by_name.get(selected)
                if weights_path is None:
                    raise ValueError("Select a detector first.")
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
            submit_label="Detect",
            extra_buttons=extra_buttons,
        )
        if dialog.result is None:
            return None

        label_text = str(dialog.result["label_path"]).strip()
        return {
            "weights_path": model_by_name[dialog.result["model_name"]],
            "confidence": float(dialog.result["confidence"]),
            "iou_threshold": float(dialog.result["iou_threshold"]),
            "label_path": Path(label_text) if label_text else None,
        }

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        if document.current is None:
            return ToolResult(
                message="Open an image before running detection.",
                output_kind="overlay",
            )

        weights_path = Path(params["weights_path"])
        confidence = float(params["confidence"])
        iou_threshold = float(params["iou_threshold"])
        raw_label = params.get("label_path")
        label_path = Path(raw_label) if raw_label else None

        if progress:
            progress("Loading detector passport…", 0.15)
        passport = load_detector_passport(weights_path)
        passport_data = passport or {}
        passport_name = detector_passport_path(weights_path).name if passport is not None else None
        input_size = passport_data.get("input_size", [640, 640])

        if progress:
            progress(f"Loading {weights_path.name}…", 0.35)
        model = MODEL_CACHE.get_or_load(
            ("yolo_custom", str(weights_path)),
            lambda: _load_custom_yolo(weights_path),
        )

        if progress:
            progress("Running blood cell detection…", 0.65)
        image = document.current.convert("RGB")
        # A PIL image is read as RGB by Ultralytics, so colours are not swapped.
        results = model.predict(source=image, conf=confidence, imgsz=int(input_size[0]), verbose=False)
        class_names = {int(key): str(value) for key, value in model.names.items()}

        predictions: list[Box] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for (x1, y1, x2, y2), class_id, score in zip(
                _to_numpy(boxes.xyxy), _to_numpy(boxes.cls), _to_numpy(boxes.conf),
            ):
                predictions.append(Box(int(class_id), float(x1), float(y1), float(x2), float(y2), float(score)))

        if progress:
            progress("Rendering comparison overlay…", 0.85)
        ground_truth = read_yolo_labels(label_path, *image.size) if label_path else []
        output = draw_comparison(image, ground_truth, predictions, class_names)

        details: dict[str, Any] = {
            "Detector": weights_path.name,
            "Confidence threshold": confidence,
            "Predicted boxes": len(predictions),
        }
        metrics = passport_data.get("test_metrics")
        if isinstance(metrics, dict) and "mAP50" in metrics:
            details["Detector test mAP@0.5"] = f"{float(metrics['mAP50']):.3f}"
        if isinstance(metrics, dict) and "mAP50-95" in metrics:
            details["Detector test mAP@0.5:0.95"] = f"{float(metrics['mAP50-95']):.3f}"

        if label_path is None:
            details.update(self._per_class_counts(class_names, None, predictions))
            if progress:
                progress("Detection complete.", 1.0)
            return ToolResult(
                image=output,
                message=f"Predicted {len(predictions)} cell(s) (blue). No ground-truth labels selected.",
                details=details,
                output_kind="overlay",
                highlights={"Predicted": str(len(predictions))},
                legend=(LegendItem("Prediction", "#143CDC"),),
                passport=passport,
                passport_name=passport_name,
            )

        matches = match_detections(ground_truth, predictions, iou_threshold)
        true_positives = len(matches)
        false_positives = len(predictions) - true_positives
        false_negatives = len(ground_truth) - true_positives
        precision = true_positives / len(predictions) if predictions else 0.0
        recall = true_positives / len(ground_truth) if ground_truth else 0.0
        details.update({
            "Ground-truth labels": label_path.name,
            "Ground-truth boxes": len(ground_truth),
            "IoU threshold": iou_threshold,
            "True positives": true_positives,
            "False positives": false_positives,
            "False negatives": false_negatives,
            "Precision": f"{precision:.3f}",
            "Recall": f"{recall:.3f}",
        })
        if matches:
            details["Mean IoU of matches"] = f"{sum(iou for *_, iou in matches) / len(matches):.3f}"
        details.update(self._per_class_counts(class_names, ground_truth, predictions))

        if progress:
            progress("Detection complete.", 1.0)
        return ToolResult(
            image=output,
            message=(
                f"Ground truth (green): {len(ground_truth)} boxes; prediction (blue): {len(predictions)} boxes. "
                f"Precision {precision:.2f}, recall {recall:.2f} at IoU {iou_threshold:g}."
            ),
            details=details,
            output_kind="overlay",
            highlights={
                "Predicted": str(len(predictions)),
                "Ground Truth": str(len(ground_truth)),
                "Precision": f"{precision:.1%}",
                "Recall": f"{recall:.1%}",
            },
            legend=(
                LegendItem("Ground truth", "#00AA00"),
                LegendItem("Prediction", "#143CDC"),
            ),
            passport=passport,
            passport_name=passport_name,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    @staticmethod
    def _per_class_counts(
        class_names: dict[int, str], ground_truth: list[Box] | None, predictions: list[Box],
    ) -> dict[str, str]:
        """Boxes per class; ground_truth is None when no label file was selected."""
        truth_boxes = ground_truth or []
        class_ids = sorted({*class_names, *(box.class_id for box in truth_boxes)})
        counts = {}
        for class_id in class_ids:
            truth = sum(box.class_id == class_id for box in truth_boxes)
            predicted = sum(box.class_id == class_id for box in predictions)
            if not (truth or predicted):
                continue
            name = _class_name(class_names, class_id)
            if ground_truth is None:
                counts[f"{name} predicted"] = str(predicted)
            else:
                counts[f"{name} (GT / predicted)"] = f"{truth} / {predicted}"
        return counts
