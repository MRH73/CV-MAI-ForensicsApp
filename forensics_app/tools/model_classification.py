"""Tool that loads trained CNN weights from models/ and classifies the current image."""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

MODEL_FOLDER = Path(__file__).resolve().parents[2] / "models"
WEIGHTS_SUFFIX = ".weights.h5"
PASSPORT_SUFFIX = "_passport.json"


def available_weights() -> list[Path]:
    """Prefer models marked as the application's default in their passport."""
    if not MODEL_FOLDER.is_dir():
        return []
    weights = sorted(
        path for path in MODEL_FOLDER.iterdir()
        if path.is_file() and path.name.endswith(WEIGHTS_SUFFIX)
    )
    preferred = []
    other_models = []
    for weights_path in weights:
        try:
            with passport_path(weights_path).open(encoding="utf-8") as stream:
                passport = json.load(stream)
        except (OSError, json.JSONDecodeError):
            other_models.append(weights_path)
            continue
        if passport.get("application_default") is True:
            preferred.append(weights_path)
        else:
            other_models.append(weights_path)
    return preferred + other_models


def passport_path(weights_path: Path) -> Path:
    model_name = weights_path.name.removesuffix(WEIGHTS_SUFFIX)
    return weights_path.with_name(f"{model_name}{PASSPORT_SUFFIX}")


def load_passport(weights_path: Path) -> tuple[Path, dict]:
    """Read and check the model passport saved next to the weights."""
    path = passport_path(weights_path)
    if not path.is_file():
        raise ValueError(f"No model passport found for {weights_path.name}.")
    with path.open(encoding="utf-8") as stream:
        passport = json.load(stream)
    validate_passport(passport)
    return path, passport


def validate_passport(passport: dict) -> None:
    if not isinstance(passport, dict):
        raise ValueError("The model passport must contain a JSON object.")
    if passport.get("architecture") not in {
        "small_cnn_cifar10_aug_v2",
        "cifar10_vgg_bn_gap_v1",
        "inception_v3_imagenet_transfer_cifar10_v1",
    }:
        raise ValueError("The model passport describes an unsupported CNN architecture.")
    if not isinstance(passport.get("class_names"), list) or not passport["class_names"]:
        raise ValueError("The model passport must include a non-empty class_names list.")
    if len(passport["class_names"]) != 10:
        raise ValueError("The CIFAR-10 CNN expects ten class names in the model passport.")
    architecture = passport["architecture"]
    input_size = [299, 299] if architecture == "inception_v3_imagenet_transfer_cifar10_v1" else [32, 32]
    preprocessing_mode = (
        "inception_v3_preprocess_input"
        if architecture == "inception_v3_imagenet_transfer_cifar10_v1"
        else "rescale_1_255"
    )
    if passport.get("input_size") != input_size:
        raise ValueError(f"This CNN expects {input_size[0]}x{input_size[1]} images, as recorded in the passport.")
    if passport.get("color_mode") != "RGB":
        raise ValueError("This CNN expects RGB images, as recorded by color_mode in the passport.")
    preprocessing = passport.get("preprocessing")
    if not isinstance(preprocessing, dict) or preprocessing.get("mode") != preprocessing_mode:
        raise ValueError("The model passport contains an unsupported preprocessing mode.")


def build_cnn(weights_path: Path, num_classes: int, architecture: str = "small_cnn_cifar10_aug_v2"):
    """Rebuild a supported CIFAR-10 CNN and load its weights."""
    try:
        from tensorflow.keras import Sequential
        from tensorflow.keras import Model
        from tensorflow.keras.applications import InceptionV3
        from tensorflow.keras.layers import (
            Activation, BatchNormalization, Conv2D, Dense, Dropout,
            Flatten, GlobalAveragePooling2D, Input, MaxPooling2D,
            RandomFlip, RandomRotation, RandomTranslation,
        )
        from tensorflow.keras.regularizers import l2
    except ImportError as error:
        raise RuntimeError("TensorFlow is required to load the CNN weights.") from error

    if architecture == "small_cnn_cifar10_aug_v2":
        model = Sequential([
            Input(shape=(32, 32, 3)),
            RandomFlip("horizontal"),
            Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_uniform"),
            MaxPooling2D((2, 2)),
            Dropout(0.2),
            Flatten(),
            Dense(100, activation="relu", kernel_initializer="he_uniform"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ])
    elif architecture == "cifar10_vgg_bn_gap_v1":
        weight_decay = 1e-4
        model = Sequential([
            Input(shape=(32, 32, 3)),
            RandomFlip("horizontal"),
            RandomTranslation(0.08, 0.08, fill_mode="reflect"),
            RandomRotation(0.04, fill_mode="reflect"),
            Conv2D(32, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            Conv2D(32, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            MaxPooling2D(2), Dropout(0.15),
            Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            MaxPooling2D(2), Dropout(0.2),
            Conv2D(128, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            Conv2D(128, 3, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"),
            MaxPooling2D(2), Dropout(0.25),
            GlobalAveragePooling2D(),
            Dense(128, use_bias=False, kernel_initializer="he_normal", kernel_regularizer=l2(weight_decay)),
            BatchNormalization(), Activation("relu"), Dropout(0.4),
            Dense(num_classes, activation="softmax"),
        ])
    elif architecture == "inception_v3_imagenet_transfer_cifar10_v1":
        # Rebuild the transfer-learning model saved by the InceptionV3 notebook.
        inputs = Input(shape=(299, 299, 3), name="image")
        base_model = InceptionV3(include_top=False, weights=None, input_tensor=inputs)
        features = GlobalAveragePooling2D(name="global_average_pooling")(base_model.output)
        features = Dropout(0.3, name="head_dropout")(features)
        outputs = Dense(num_classes, activation="softmax", name="class_probabilities")(features)
        model = Model(inputs=inputs, outputs=outputs, name="cifar10_inceptionv3_transfer_v1")
    else:
        raise ValueError(f"Unsupported CNN architecture: {architecture}")

    model.load_weights(weights_path)
    return model


class _ModelDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc, models: list[Path]) -> None:
        self.models = models
        self.result: Path | None = None
        super().__init__(parent, title="Load trained CNN")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.model_name = tk.StringVar(value=self.models[0].name)
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Weights from models/:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        model = ttk.Combobox(
            frame,
            textvariable=self.model_name,
            values=[path.name for path in self.models],
            state="readonly",
            width=35,
        )
        model.grid(row=0, column=1, pady=(0, 10))
        return model

    def apply(self) -> None:
        self.result = next(path for path in self.models if path.name == self.model_name.get())


class ModelClassificationTool(ForensicsTool):
    tool_id = "model_classification"
    title = "Load trained CNN and classify"
    category = "Deep learning"
    description = "Load CNN weights from models/, display their model passport and classify the current image."
    requires_image = True

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if document.current is None:
            return ToolResult(message="Open an image before running classification.")

        models = available_weights()
        if not models:
            return ToolResult(
                message=f"No trained CNN weights found in {MODEL_FOLDER}."
            )

        dialog = _ModelDialog(parent, models)
        if dialog.result is None:
            return None

        weights_path = dialog.result
        if not passport_path(weights_path).is_file():
            return ToolResult(
                message=f"No model passport found for {weights_path.name}."
            )
        passport_file, passport = load_passport(weights_path)
        self._display_passport(parent, passport_file, passport)

        model = build_cnn(weights_path, len(passport["class_names"]), passport["architecture"])

        # Apply the same RGB resize and preprocessing used during training.
        input_size = passport["input_size"]
        image = document.current.convert("RGB").resize((input_size[1], input_size[0]))
        values = np.asarray(image, dtype=np.float32)
        if passport["preprocessing"]["mode"] == "inception_v3_preprocess_input":
            from tensorflow.keras.applications.inception_v3 import preprocess_input

            values = preprocess_input(values)
        else:
            values /= 255.0
        scores = np.asarray(model.predict(np.expand_dims(values, axis=0), verbose=0))[0]
        if scores.ndim != 1 or len(scores) != len(passport["class_names"]):
            raise ValueError("The model output size must match class_names in the model passport.")
        if not np.isfinite(scores).all():
            raise ValueError("The model returned a non-finite classification score.")

        order = np.argsort(scores)[::-1]
        class_names = passport["class_names"]
        details = {
            "Weights": weights_path.name,
            "Model passport": passport_file.name,
            "Predicted class": str(class_names[int(order[0])]),
            "Top probability": f"{float(scores[order[0]]):.4f}",
        }
        details.update({
            f"p({class_names[int(index)]})": f"{float(scores[index]):.4f}"
            for index in order
        })
        return ToolResult(
            message=f"Predicted {class_names[int(order[0])]}.",
            details=details,
        )

    def _display_passport(self, parent: tk.Misc, path: Path, passport: dict) -> None:
        window = tk.Toplevel(parent)
        window.title("Model passport")
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)

        text = tk.Text(frame, width=80, height=28, wrap="word")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        text.insert("1.0", f"{path.name}\n\n{json.dumps(passport, indent=2, ensure_ascii=False)}")
        text.configure(state="disabled")
        text.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        ttk.Button(window, text="Close", command=window.destroy).pack(pady=(0, 10))
        window.transient(parent)
        window.grab_set()
        parent.wait_window(window)
