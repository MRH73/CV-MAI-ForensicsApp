"""Tool that runs a pretrained Ultralytics YOLO model on the current image."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _UltralyticsDetectionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, float] | None = None
        super().__init__(parent, title="Pretrained YOLO detection")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.model_name = tk.StringVar(value="yolo11n.pt")
        self.confidence = tk.StringVar(value="0.25")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Pretrained model:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(frame, textvariable=self.model_name, width=28).grid(row=0, column=1, pady=(0, 10))
        ttk.Label(frame, text="Confidence threshold (0-1):").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.confidence).grid(row=1, column=1)
        return frame

    def validate(self) -> bool:
        try:
            if not self.model_name.get().strip() or not 0 <= float(self.confidence.get()) <= 1:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input", "Enter a model name and a confidence threshold from 0 to 1.",
                parent=self,
            )
            return False
        return True

    def apply(self) -> None:
        self.result = (self.model_name.get().strip(), float(self.confidence.get()))


class UltralyticsDetectionTool(ForensicsTool):
    tool_id = "ultralytics_detection"
    title = "Pretrained YOLO detection"
    category = "Deep learning"
    description = "Run a pretrained Ultralytics YOLO model and visualize detections on the current image."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None
        dialog = _UltralyticsDetectionDialog(parent)
        if dialog.result is None:
            return None
        model_name, confidence = dialog.result

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Ultralytics is required. Install it with: pip install ultralytics") from error

        # Ultralytics downloads the pretrained weights the first time they are used.
        model = YOLO(model_name)
        image = document.current.convert("RGB")
        results = model.predict(source=image, conf=confidence, verbose=False)
        if not results:
            return ToolResult(message="The model returned no detection results.")

        result = results[0]
        # Ultralytics returns the annotated image as BGR; convert it for Pillow.
        output = Image.fromarray(result.plot()[:, :, ::-1].copy())
        boxes = result.boxes
        names = result.names
        counts: dict[str, int] = {}
        if boxes is not None:
            for class_id in boxes.cls.cpu().numpy().astype(int):
                name = str(names[class_id])
                counts[name] = counts.get(name, 0) + 1

        details = {"Model": model_name, "Confidence threshold": confidence, "Detections": sum(counts.values())}
        details.update({f"{name} detections": count for name, count in counts.items()})
        return ToolResult(
            image=output,
            message=f"Detected {sum(counts.values())} object(s).",
            details=details,
        )
