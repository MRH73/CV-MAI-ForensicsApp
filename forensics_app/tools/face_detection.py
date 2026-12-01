"""
Tool that detects faces with YuNet in an image or webcam stream
and draws the face boxes, confidence scores and five landmarks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import Any
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageTk

from forensics_app.core import ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import COLORS, apply_theme
from .base import ForensicsTool, LegendItem, ToolResult

MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# Save YuNet here so the next run can use the same file.
MODEL_PATH = Path.home() / ".cache" / "forensics_app" / "face_detection_yunet_2023mar.onnx"

# BGR colors matching the overlay legend swatches (#22C55E and #3B82F6).
_BOX_COLOR_BGR = (94, 197, 34)
_LANDMARK_COLOR_BGR = (246, 130, 59)


class FaceDetectionTool(ForensicsTool):
    tool_id = "face_detection"
    title = "Face detection (YuNet)"
    category = "Faces & Biometrics"
    description = "Detect face boxes and 5-point landmarks using YuNet on the current image or live webcam."
    requires_image = False
    tool_kind = "overlay"
    supports_async = False
    keywords = ("face", "yunet", "webcam", "landmarks", "biometrics", "detection")

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        dialog = ToolFormDialog(
            parent,
            self.title,
            fields=[
                FieldSpec(
                    name="source",
                    label="Source",
                    kind="choice",
                    default="Current image",
                    choices=("Current image", "Webcam"),
                    hint="Run YuNet on the active working image or start a live webcam preview.",
                ),
                FieldSpec(
                    name="threshold",
                    label="Confidence threshold",
                    kind="float",
                    default=0.9,
                    min_val=0.0,
                    max_val=1.0,
                    hint="Minimum YuNet detection confidence between 0.0 and 1.0.",
                ),
            ],
            description=self.description,
            submit_label="Detect Faces",
        )
        return dialog.result

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None

        source = str(params["source"])
        threshold = float(params["threshold"])
        if source == "Current image" and document.current is None:
            return ToolResult(
                message="Open an image first, or select Webcam.",
                output_kind="analysis",
            )

        # detector is the OpenCV object that runs the trained YuNet model.
        detector = self._load_detector(threshold)
        if source == "Webcam":
            return self._show_webcam(parent, detector, threshold)

        assert document.current is not None
        # OpenCV detector expects BGR.
        rgb = np.asarray(document.current.convert("RGB"))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        output, count = self._detect(detector, frame)
        return ToolResult(
            image=output,
            message=f"Detected {count} face(s).",
            output_kind="overlay",
            legend=(
                LegendItem("Face box", "#22C55E"),
                LegendItem("5-point landmarks", "#3B82F6"),
            ),
            highlights={"Faces": str(count)},
            details={
                "Detector": "YuNet",
                "Faces": count,
                "Confidence threshold": threshold,
            },
        )

    def _ensure_model_file(self) -> None:
        # Keep the small pretrained model outside the project and reuse it.
        if MODEL_PATH.exists():
            return
        try:
            with urlopen(MODEL_URL, timeout=30) as response:
                model_data = response.read()
        except OSError as error:
            raise RuntimeError("Could not download YuNet. Check the connection and retry.") from error
        # Check that the downloaded bytes match the expected model file.
        if hashlib.sha256(model_data).hexdigest() != MODEL_SHA256:
            raise ValueError("The downloaded YuNet model is invalid. Please retry.")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_bytes(model_data)

    def _load_detector(self, threshold: float) -> Any:
        cache_key = ("yunet", round(float(threshold), 4))

        def _create() -> Any:
            self._ensure_model_file()
            return cv2.FaceDetectorYN.create(
                str(MODEL_PATH),
                "",
                (320, 320),
                score_threshold=float(threshold),
            )

        detector = MODEL_CACHE.get_or_load(cache_key, _create)
        if hasattr(detector, "setScoreThreshold"):
            detector.setScoreThreshold(float(threshold))
        return detector

    def _detect(self, detector: Any, frame: np.ndarray) -> tuple[Image.Image, int]:
        # Each row contains a box, five landmark positions and a confidence score.
        height, width = frame.shape[:2]
        # Use the actual image size rather than the initial 320 x 320 size.
        detector.setInputSize((width, height))
        # Run the model on this image and get the detected face positions.
        _, faces = detector.detect(frame)
        # Draw on a copy so the input image is not modified in place.
        output = frame.copy()
        if faces is not None:
            for face in faces:
                # The first four numbers describe the top-left corner, width and height.
                x, y, w, h = np.rint(face[:4]).astype(int)
                cv2.rectangle(output, (x, y), (x + w, y + h), _BOX_COLOR_BGR, 2)
                # The next ten numbers are five (x, y) landmark positions.
                for px, py in face[4:14].reshape(5, 2):
                    cv2.circle(
                        output,
                        (round(float(px)), round(float(py))),
                        3,
                        _LANDMARK_COLOR_BGR,
                        -1,
                        lineType=cv2.LINE_AA,
                    )
                # The last number is the confidence score, between 0 and 1.
                cv2.putText(
                    output,
                    f"Face: {face[14]:.2f}",
                    (max(0, x), max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    _BOX_COLOR_BGR,
                    1,
                    lineType=cv2.LINE_AA,
                )
        # Convert OpenCV's BGR channel order back to RGB.
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), 0 if faces is None else len(faces)

    def _show_webcam(self, parent: tk.Misc, detector: Any, threshold: float = 0.9) -> ToolResult:
        # Open the camera only after the user chooses this source.
        capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            capture.release()
            return ToolResult(
                message="Could not open the webcam. Check camera permissions.",
                output_kind="analysis",
            )

        window = tk.Toplevel(parent)
        window.title("YuNet Webcam — Close to Stop")
        apply_theme(window)
        window.configure(background=COLORS["bg_canvas"])
        window.transient(parent.winfo_toplevel())

        outer = ttk.Frame(window, style="Surface.TFrame", padding=(14, 12))
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer, style="Surface.TFrame")
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="YuNet Live Face Detection", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Green boxes mark detected faces; blue points mark 5-point landmarks.",
            style="Caption.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        preview_holder = tk.Frame(
            outer,
            background=COLORS["bg_canvas"],
            highlightthickness=1,
            highlightbackground=COLORS["border_subtle"],
            padx=6,
            pady=6,
        )
        preview_holder.pack(fill="both", expand=True, pady=(0, 10))

        preview = tk.Label(
            preview_holder,
            background=COLORS["bg_canvas"],
            foreground=COLORS["text_muted"],
            text="Starting camera…",
        )
        preview.pack(expand=True)

        footer = ttk.Frame(outer, style="Surface.TFrame")
        footer.pack(fill="x")
        status = tk.StringVar(window, value="Starting camera…")
        ttk.Label(footer, textvariable=status, style="Body.TLabel").pack(side="left")

        closed = False
        pending: str | None = None

        def close() -> None:
            nonlocal closed, pending
            if closed:
                return
            closed = True
            if pending is not None:
                try:
                    window.after_cancel(pending)
                except tk.TclError:
                    pass
                pending = None
            capture.release()
            preview.image = None
            try:
                if window.winfo_exists():
                    window.destroy()
            except tk.TclError:
                pass

        def update() -> None:
            nonlocal pending
            pending = None
            if closed:
                return
            try:
                if not window.winfo_exists():
                    close()
                    return
            except tk.TclError:
                close()
                return

            ok, frame = capture.read()
            if not ok:
                capture.release()
                status.set("Could not read a camera frame. Close the preview to finish.")
                return
            try:
                # Limit the live preview size to keep detection responsive.
                height, width = frame.shape[:2]
                if max(height, width) > 640:
                    scale = 640 / max(height, width)
                    frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
                output, count = self._detect(detector, frame)
                photo = ImageTk.PhotoImage(output, master=window)
                preview.configure(image=photo, text="")
                preview.image = photo
                status.set(f"Faces detected: {count}")
            except cv2.error as error:
                capture.release()
                status.set(f"Detection failed: {error}")
                return
            except tk.TclError:
                close()
                return

            if not closed:
                pending = window.after(30, update)

        ttk.Button(footer, text="Stop", style="Secondary.TButton", command=close).pack(side="right")
        window.protocol("WM_DELETE_WINDOW", close)
        window.bind("<Escape>", lambda _event: close())
        pending = window.after(0, update)
        try:
            parent.wait_window(window)
        finally:
            close()
            capture.release()

        return ToolResult(
            message="Webcam preview closed.",
            output_kind="analysis",
            details={
                "Detector": "YuNet",
                "Source": "Webcam",
                "Confidence threshold": threshold,
            },
        )
