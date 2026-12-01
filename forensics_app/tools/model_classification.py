"""Tool that loads trained CNN weights from models/ and classifies the current image."""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from typing import Any, Callable

import numpy as np

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.passport_viewer import show_passport_window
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


class ModelClassificationTool(ForensicsTool):
    tool_id = "model_classification"
    title = "CNN image classification"
    category = "Deep Learning & Vision-Language"
    description = (
        "Load trained CNN weights from models/, classify the current image, "
        "and inspect class probabilities alongside the model passport."
    )
    requires_image = True
    tool_kind = "analysis"
    keywords = (
        "cnn",
        "deep learning",
        "classification",
        "cifar-10",
        "keras",
        "tensorflow",
        "vgg",
        "inception",
        "passport",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        models = available_weights()
        if not models:
            raise RuntimeError(f"No trained CNN weights found in {MODEL_FOLDER}.")

        model_by_name = {path.name: path for path in models}

        def _view_passport(raw_values: dict[str, Any]) -> None:
            selected = str(raw_values.get("model_name", "")).strip()
            weights_path = model_by_name.get(selected)
            if weights_path is None:
                raise ValueError("Select a CNN weights file first.")
            passport_file, passport = load_passport(weights_path)
            show_passport_window(parent, passport_file.name, passport)

        fields = [
            FieldSpec(
                "model_name",
                "Weights from models/",
                "choice",
                default=models[0].name,
                choices=tuple(path.name for path in models),
                width=40,
                hint="Models marked as application default are listed first.",
            ),
        ]

        dialog = ToolFormDialog(
            parent,
            title=self.title,
            fields=fields,
            description=self.description,
            submit_label="Classify",
            extra_buttons=[("View Model Passport", _view_passport)],
        )
        if dialog.result is None:
            return None
        return {"weights_path": model_by_name[dialog.result["model_name"]]}

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        if document.current is None:
            return ToolResult(
                message="Open an image before running classification.",
                output_kind="analysis",
            )

        weights_path = params if isinstance(params, Path) else Path(params["weights_path"])

        if progress:
            progress("Loading passport…", 0.15)
        passport_file, passport = load_passport(weights_path)
        class_names = passport["class_names"]
        architecture = passport["architecture"]

        if progress:
            progress("Loading CNN weights…", 0.45)
        model = MODEL_CACHE.get_or_load(
            ("cnn", str(weights_path), architecture),
            lambda: build_cnn(weights_path, len(class_names), architecture),
        )

        if progress:
            progress("Running inference…", 0.75)
        # Apply the same RGB resize and preprocessing used during training.
        input_size = passport["input_size"]
        image = document.current.convert("RGB").resize((input_size[1], input_size[0]))
        values = np.asarray(image, dtype=np.float32)
        if passport["preprocessing"]["mode"] == "inception_v3_preprocess_input":
            from tensorflow.keras.applications.inception_v3 import preprocess_input

            values = preprocess_input(values)
        else:
            values /= 255.0

        raw_scores = np.asarray(model.predict(np.expand_dims(values, axis=0), verbose=0))[0]
        if raw_scores.ndim != 1 or len(raw_scores) != len(class_names):
            raise ValueError("The model output size must match class_names in the model passport.")
        if not np.isfinite(raw_scores).all():
            raise ValueError("The model returned a non-finite classification score.")

        order = np.argsort(raw_scores)[::-1]
        top_index = int(order[0])
        top_class = str(class_names[top_index])
        top_score = float(raw_scores[top_index])

        scores = {str(class_names[int(idx)]): float(raw_scores[idx]) for idx in order}
        highlights = {
            "Predicted": top_class,
            "Confidence": f"{top_score:.1%}",
        }
        details: dict[str, Any] = {
            "Weights": weights_path.name,
            "Model passport": passport_file.name,
            "Architecture": str(architecture),
            "Predicted class": top_class,
            "Top probability": f"{top_score:.4f}",
        }
        details.update({
            f"p({class_names[int(index)]})": f"{float(raw_scores[index]):.4f}"
            for index in order
        })

        if progress:
            progress("Classification complete.", 1.0)
        return ToolResult(
            message=f"Predicted {top_class} ({top_score:.1%}).",
            details=details,
            output_kind="analysis",
            scores=scores,
            highlights=highlights,
            passport=passport,
            passport_name=passport_file.name,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)
