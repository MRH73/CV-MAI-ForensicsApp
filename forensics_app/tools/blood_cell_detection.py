"""Tool that runs a YOLO detector trained on blood cells and compares it with ground-truth labels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageDraw, ImageFont

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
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


class _BloodCellDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, models: list[Path], label_path: Path | None) -> None:
        self.models = models
        self.label_path = label_path
        self.result: tuple[Path, float, float, Path | None] | None = None
        super().__init__(parent, title="Blood cell detection (trained YOLO)")

    def body(self, master: tk.Misc) -> tk.Widget:
        passport = load_detector_passport(self.models[0]) or {}
        confidence = passport.get("recommended_confidence", DEFAULT_CONFIDENCE)
        self.model_name = tk.StringVar(value=self.models[0].name)
        self.confidence = tk.StringVar(value=str(confidence))
        self.iou = tk.StringVar(value=str(DEFAULT_IOU))
        self.labels = tk.StringVar(value=str(self.label_path) if self.label_path else "")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Detector from models/:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        model = ttk.Combobox(
            frame, textvariable=self.model_name, values=[path.name for path in self.models],
            state="readonly", width=38,
        )
        model.grid(row=0, column=1, columnspan=2, sticky="we", pady=(0, 8))

        ttk.Label(frame, text="Confidence threshold (0-1):").grid(row=1, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.confidence, width=10).grid(row=1, column=1, sticky="w", pady=(0, 8))

        ttk.Label(frame, text="IoU to count a match (0-1):").grid(row=2, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.iou, width=10).grid(row=2, column=1, sticky="w", pady=(0, 8))

        ttk.Label(frame, text="Ground-truth labels (.txt):").grid(row=3, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.labels, width=38).grid(row=3, column=1, sticky="we")
        ttk.Button(frame, text="Browse...", command=self._browse).grid(row=3, column=2, padx=(6, 0))
        ttk.Label(
            frame, text="Leave empty to show predictions only.", foreground="gray",
        ).grid(row=4, column=1, columnspan=2, sticky="w")
        return model

    def _browse(self) -> None:
        initial = Path(self.labels.get()).parent if self.labels.get() else None
        path = filedialog.askopenfilename(
            parent=self, title="YOLO label file",
            initialdir=str(initial) if initial and initial.is_dir() else None,
            filetypes=[("YOLO labels", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.labels.set(path)

    def validate(self) -> bool:
        try:
            confidence, iou = float(self.confidence.get()), float(self.iou.get())
            if not (0 <= confidence <= 1 and 0 < iou <= 1):
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input", "Confidence must be in [0, 1] and IoU in (0, 1].", parent=self,
            )
            return False
        labels = self.labels.get().strip()
        if labels and not Path(labels).is_file():
            messagebox.showinfo("Invalid input", f"Label file not found:\n{labels}", parent=self)
            return False
        return True

    def apply(self) -> None:
        labels = self.labels.get().strip()
        self.result = (
            next(path for path in self.models if path.name == self.model_name.get()),
            float(self.confidence.get()),
            float(self.iou.get()),
            Path(labels) if labels else None,
        )


class BloodCellDetectionTool(ForensicsTool):
    tool_id = "blood_cell_detection"
    title = "Trained YOLO: ground truth vs prediction"
    category = "Deep learning"
    description = (
        "Run the YOLO detector trained on blood cells (models/*.pt) and draw ground-truth "
        "boxes (green) next to predicted boxes (blue)."
    )
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if document.current is None:
            return ToolResult(message="Open an image before running detection.")

        models = available_detectors()
        if not models:
            return ToolResult(message=(
                f"No trained YOLO weights (*.pt) found in {MODEL_FOLDER}. "
                "Train them with notebooks/train_yolo_blood_cells.ipynb."
            ))

        dialog = _BloodCellDialog(parent, models, default_label_path(document.path))
        if dialog.result is None:
            return None
        weights_path, confidence, iou_threshold, label_path = dialog.result

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Ultralytics is required. Install it with: pip install ultralytics") from error

        passport = load_detector_passport(weights_path) or {}
        input_size = passport.get("input_size", [640, 640])
        image = document.current.convert("RGB")

        model = YOLO(str(weights_path))
        # A PIL image is read as RGB by Ultralytics, so colours are not swapped.
        results = model.predict(source=image, conf=confidence, imgsz=int(input_size[0]), verbose=False)
        class_names = {int(key): str(value) for key, value in model.names.items()}

        predictions: list[Box] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for (x1, y1, x2, y2), class_id, score in zip(
                boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(),
            ):
                predictions.append(Box(int(class_id), float(x1), float(y1), float(x2), float(y2), float(score)))

        ground_truth = read_yolo_labels(label_path, *image.size) if label_path else []
        output = draw_comparison(image, ground_truth, predictions, class_names)

        details: dict[str, object] = {
            "Detector": weights_path.name,
            "Confidence threshold": confidence,
            "Predicted boxes": len(predictions),
        }
        metrics = passport.get("test_metrics")
        if isinstance(metrics, dict) and "mAP50" in metrics:
            details["Detector test mAP@0.5"] = f"{float(metrics['mAP50']):.3f}"
        if isinstance(metrics, dict) and "mAP50-95" in metrics:
            details["Detector test mAP@0.5:0.95"] = f"{float(metrics['mAP50-95']):.3f}"

        if label_path is None:
            details.update(self._per_class_counts(class_names, None, predictions))
            return ToolResult(
                image=output,
                message=f"Predicted {len(predictions)} cell(s) (blue). No ground-truth labels selected.",
                details=details,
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
        return ToolResult(
            image=output,
            message=(
                f"Ground truth (green): {len(ground_truth)} boxes; prediction (blue): {len(predictions)} boxes. "
                f"Precision {precision:.2f}, recall {recall:.2f} at IoU {iou_threshold:g}."
            ),
            details=details,
        )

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
