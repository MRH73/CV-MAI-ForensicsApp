"""Tool that classifies the current image with arbitrary CLIP text prompts."""

from __future__ import annotations

import tkinter as tk
from typing import Any, Callable

import numpy as np

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from .base import ForensicsTool, ToolResult

MODEL_NAME = "openai/clip-vit-base-patch32"
DEFAULT_PROMPTS = "a photo of a cat.\na photo of a dog."


def parse_prompts(raw_text: str) -> list[str]:
    """Split multiline prompt text into trimmed non-empty candidate descriptions."""
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _validate_prompts(values: dict[str, Any]) -> str | None:
    prompts = parse_prompts(str(values.get("prompts", "")))
    if len(prompts) < 2:
        return "Enter at least two non-empty descriptions, one per line."
    return None


def _load_clip_bundle(model_name: str = MODEL_NAME):
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as error:
        raise RuntimeError(
            "CLIP requires PyTorch and Transformers. Install them with: pip install torch transformers"
        ) from error

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)
    return model, processor, device, torch


class CLIPZeroShotTool(ForensicsTool):
    tool_id = "clip_zero_shot"
    title = "CLIP zero-shot classification"
    category = "Deep Learning & Vision-Language"
    description = "Compare the current image with any list of text descriptions using pretrained CLIP."
    requires_image = True
    tool_kind = "analysis"
    keywords = (
        "clip",
        "zero-shot",
        "vision-language",
        "vlm",
        "prompt",
        "text",
        "classification",
        "transformers",
        "deep learning",
    )
    is_heavy = True
    supports_async = True

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> dict[str, Any] | None:
        fields = [
            FieldSpec(
                "prompts",
                "Candidate descriptions (one per line)",
                "multiline",
                default=DEFAULT_PROMPTS,
                width=52,
                height=10,
                hint="Press Enter for a new line; Ctrl/Cmd+Enter or Apply to classify.",
                validator=_validate_prompts,
            ),
        ]
        dialog = ToolFormDialog(
            parent,
            title=self.title,
            fields=fields,
            description=self.description,
            submit_label="Apply",
        )
        if dialog.result is None:
            return None
        return {"prompts": parse_prompts(str(dialog.result["prompts"]))}

    def execute(
        self,
        document: DocumentSnapshot | ImageDocument,
        params: Any,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> ToolResult | None:
        if document.current is None:
            return ToolResult(
                message="Open an image before running CLIP classification.",
                output_kind="analysis",
            )

        raw_prompts = params["prompts"] if isinstance(params, dict) else params
        prompts = parse_prompts(raw_prompts) if isinstance(raw_prompts, str) else [
            str(item).strip() for item in raw_prompts if str(item).strip()
        ]
        if len(prompts) < 2:
            raise ValueError("Enter at least two non-empty descriptions, one per line.")

        if progress:
            progress("Loading CLIP model…", 0.25)
        model, processor, device, torch = MODEL_CACHE.get_or_load(
            ("clip", MODEL_NAME),
            lambda: _load_clip_bundle(MODEL_NAME),
        )

        if progress:
            progress("Encoding image and prompts…", 0.65)
        # Encode the image and candidate descriptions in CLIP's shared embedding space.
        image_inputs = processor(images=document.current.convert("RGB"), return_tensors="pt")
        image_inputs = image_inputs.to(device)
        text_inputs = processor(text=prompts, return_tensors="pt", padding=True)
        text_inputs = text_inputs.to(device)
        with torch.inference_mode():
            image_embedding = self._as_tensor(model.get_image_features(**image_inputs), torch)
            text_embedding = self._as_tensor(model.get_text_features(**text_inputs), torch)
            image_embedding = torch.nn.functional.normalize(image_embedding, dim=-1)
            text_embedding = torch.nn.functional.normalize(text_embedding, dim=-1)

            # Scaled cosine similarities become a probability distribution over the prompts.
            logits = model.logit_scale.exp() * image_embedding @ text_embedding.T
            probabilities = logits.softmax(dim=-1)[0].cpu().numpy()

        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        best_prob = float(probabilities[best])

        scores = {prompts[int(idx)]: float(probabilities[idx]) for idx in order}
        highlights = {
            "Best Match": prompts[best],
            "Confidence": f"{best_prob:.1%}",
        }
        details: dict[str, Any] = {
            "Model": MODEL_NAME,
            "Predicted description": prompts[best],
            "Top probability": f"{best_prob:.4f}",
        }
        details.update({
            f"p({prompts[int(index)]})": f"{float(probabilities[index]):.4f}"
            for index in order
        })

        if progress:
            progress("Classification complete.", 1.0)
        return ToolResult(
            message=f"Best match: {prompts[best]} ({best_prob:.1%}).",
            details=details,
            output_kind="analysis",
            scores=scores,
            highlights=highlights,
        )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        params = self.collect_params(parent, document)
        if params is None:
            return None
        return self.execute(document, params)

    @staticmethod
    def _as_tensor(output, torch_module):
        # Newer Transformers versions may wrap pooled features in an output object.
        return output if torch_module.is_tensor(output) else output.pooler_output
