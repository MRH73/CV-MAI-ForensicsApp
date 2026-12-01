"""Tool that runs a pretrained Ultralytics YOLO model on the current image."""

from __future__ import annotations

import tkinter as tk
from typing import Any, Callable

import numpy as np
from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from .base import ForensicsTool, ToolResult

PRETRAINED_YOLO_MODELS: tuple[str, ...] = (
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolov8n.pt",
)


def _load_yolo_model(model_name: str):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required. Install it with: pip install ultralytics"
        ) from error
    return YOLO(model_name)


class UltralyticsDetectionTool(ForensicsTool):
    tool_id = "ultralytics_detection"
    title = "YOLO object detection"
    category = "Deep Learning & Vision-Language"
    description = (
        "Run a pretrained Ultralytics YOLO model and visualize detected bounding boxes "
        "on the current image."
    )
    requires_image = True
    tool_kind = "overlay"
    keywords = (
        "yolo",
        "ultralytics",
        "object detection",
        "bounding boxes",
        "coco",
        "deep learning",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        fields = [
            FieldSpec(
                "model_name",
                "Pretrained model",
                "choice",
                default="yolo11n.pt",
                choices=PRETRAINED_YOLO_MODELS,
                readonly=False,
                width=32,
                hint="Choose a preset or type any Ultralytics model name / weights file.",
            ),
            FieldSpec(
                "confidence",
                "Confidence threshold",
                "float",
                default=0.25,
                min_val=0.0,
                max_val=1.0,
                hint="Minimum detection confidence in [0.0, 1.0].",
            ),
        ]
        dialog = ToolFormDialog(
            parent,
            title=self.title,
            fields=fields,
            description=self.description,
            submit_label="Detect",
        )
        if dialog.result is None:
            return None
        return {
            "model_name": dialog.result["model_name"],
            "confidence": dialog.result["confidence"],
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

        model_name = str(params["model_name"]).strip()
        confidence = float(params["confidence"])

        if progress:
            progress(f"Loading {model_name}…", 0.25)
        model = MODEL_CACHE.get_or_load(
            ("yolo_pretrained", model_name),
            lambda: _load_yolo_model(model_name),
        )

        if progress:
            progress("Running YOLO inference…", 0.65)
        image = document.current.convert("RGB")
        results = model.predict(source=image, conf=confidence, verbose=False)
        if not results:
            return ToolResult(
                message="The model returned no detection results.",
                output_kind="overlay",
            )

        if progress:
            progress("Rendering detections…", 0.9)
        result = results[0]
        # Ultralytics returns the annotated image as BGR; convert it for Pillow.
        output = Image.fromarray(result.plot()[:, :, ::-1].copy())
        boxes = result.boxes
        names = result.names
        counts: dict[str, int] = {}
        if boxes is not None and getattr(boxes, "cls", None) is not None:
            cls_values = boxes.cls
            if hasattr(cls_values, "cpu"):
                cls_values = cls_values.cpu().numpy()
            for class_id in np.asarray(cls_values, dtype=int).ravel():
                name = str(names[int(class_id)])
                counts[name] = counts.get(name, 0) + 1

        total = sum(counts.values())
        details: dict[str, Any] = {
            "Model": model_name,
            "Confidence threshold": confidence,
            "Detections": total,
            "Classes detected": len(counts),
        }
        details.update({f"{name} detections": count for name, count in counts.items()})

        if progress:
            progress("Detection complete.", 1.0)
        return ToolResult(
            image=output,
            message=f"Detected {total} object(s) across {len(counts)} class(es).",
            details=details,
            output_kind="overlay",
            highlights={
                "Detections": str(total),
                "Classes": str(len(counts)),
            },
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
