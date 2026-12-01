"""
Tool that detects faces with YuNet in an image or webcam stream
and draws the face boxes, confidence scores and five landmarks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageTk

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# Save YuNet here so the next run can use the same file.
MODEL_PATH = Path.home() / ".cache" / "forensics_app" / "face_detection_yunet_2023mar.onnx"


class _FaceDetectionDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: tuple[str, float] | None = None
        super().__init__(parent, title="Face detection (YuNet)")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.source = tk.StringVar(value="Current image")
        self.threshold = tk.StringVar(value="0.9")
        # This frame is a container for the dialog fields.
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Row 1: Use the loaded image or start the webcam preview.
        ttk.Label(frame, text="Source:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        source = ttk.Combobox(
            frame, textvariable=self.source, values=("Current image", "Webcam"), state="readonly"
        )
        source.grid(row=0, column=1, pady=(0, 10))
        # Row 2: Minimum score required to keep a detected face.
        ttk.Label(frame, text="Confidence threshold (0-1):").grid(
            row=1, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.threshold).grid(row=1, column=1)
        return source

    def validate(self) -> bool:
        try:
            if self.source.get() not in ("Current image", "Webcam"):
                raise ValueError
            if not 0 <= float(self.threshold.get()) <= 1:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input", "Select a source and a confidence threshold from 0 to 1.",
                parent=self,
            )
            return False
        return True

    def apply(self) -> None:
        self.result = (self.source.get(), float(self.threshold.get()))


class FaceDetectionTool(ForensicsTool):
    tool_id = "face_detection"
    title = "Face detection (YuNet)"
    category = "Faces"
    description = "Detect face boxes and landmarks using YuNet."
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # Read the selected source and threshold before loading the detector.
        dialog = _FaceDetectionDialog(parent)
        if dialog.result is None:
            return None
        source, threshold = dialog.result
        if source == "Current image" and document.current is None:
            return ToolResult(message="Open an image first, or select Webcam.")

        # detector is the OpenCV object that runs the trained YuNet model.
        detector = self._load_detector(threshold)
        if source == "Webcam":
            return self._show_webcam(parent, detector)

        # OpenCV detector expects BGR.
        rgb = np.asarray(document.current.convert("RGB"))
        # Here frame means one image stored as pixel values.
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) # Frame color, in open cv is bgr
        output, count = self._detect(detector, frame)
        return ToolResult(
            image=output, message=f"Detected {count} face(s).",
            details={"Detector": "YuNet", "Faces": count, "Confidence threshold": threshold},
        )

    def _load_detector(self, threshold: float):
        # Keep the small pretrained model outside the project and reuse it.
        if not MODEL_PATH.exists():
            try:
                with urlopen(MODEL_URL, timeout=30) as response:
                    model_data = response.read()
            except OSError as error:
                raise RuntimeError("Could not download YuNet. Check the connection and retry.") from error
            # Check that the downloaded bytes match the expected model file.
            if hashlib.sha256(model_data).hexdigest() != MODEL_SHA256:
                raise ValueError("The downloaded YuNet model is invalid. Please retry.")
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            # Write the downloaded model to disk only on the first run.
            MODEL_PATH.write_bytes(model_data)

        # Create the detector object from the saved network and its learned weights.
        return cv2.FaceDetectorYN.create(
            str(MODEL_PATH), "", (320, 320), score_threshold=threshold,) # initialized with a 320 x 320

    def _detect(self, detector, frame: np.ndarray) -> tuple[Image.Image, int]:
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
                cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
                # The next ten numbers are five (x, y) landmark positions.
                for px, py in face[4:14].reshape(5, 2):
                    cv2.circle(output, (round(float(px)), round(float(py))), 3, (255, 0, 0), -1)
                # The last number is the confidence score, between 0 and 1.
                cv2.putText(
                    output, f"Face: {face[14]:.2f}", (max(0, x), max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                )
        # Convert OpenCV's BGR channel order back to the RGB
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), 0 if faces is None else len(faces)

    def _show_webcam(self, parent: tk.Misc, detector) -> ToolResult:
        # Open the camera only after the user chooses this source.
        capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            capture.release()
            return ToolResult(message="Could not open the webcam. Check camera permissions.")

        window = tk.Toplevel(parent)
        window.title("YuNet webcam - close to stop")
        preview = ttk.Label(window)
        preview.pack(padx=10, pady=10)
        status = tk.StringVar(value="Starting camera...")
        ttk.Label(window, textvariable=status).pack(pady=(0, 10))
        pending = None

        def close() -> None:
            # Stop the scheduled update and release the webcam before closing.
            if pending is not None:
                window.after_cancel(pending)
            capture.release()
            window.destroy()

        def update() -> None:
            nonlocal pending
            pending = None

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
                preview.configure(image=photo)
                preview.image = photo
                status.set(f"Faces: {count}")
            except cv2.error as error:
                capture.release()
                status.set(f"Detection failed: {error}")
                return
            pending = window.after(30, update)

        window.protocol("WM_DELETE_WINDOW", close)
        window.bind("<Escape>", lambda event: close())
        ttk.Button(window, text="Stop", command=close).pack(pady=(0, 10))
        pending = window.after(0, update)
        try:
            parent.wait_window(window)
        finally:
            capture.release()
        return ToolResult(message="Webcam preview closed.", details={"Detector": "YuNet"})
