"""Tool that classifies the current image with arbitrary CLIP text prompts."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

MODEL_NAME = "openai/clip-vit-base-patch32"


class _CLIPPromptDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.result: list[str] | None = None
        super().__init__(parent, title="CLIP zero-shot classification")

    def body(self, master: tk.Misc) -> tk.Widget:
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text="Enter one candidate description per line:",
        ).pack(anchor="w", pady=(0, 6))
        self.prompts = tk.Text(frame, width=52, height=10, wrap="word")
        self.prompts.pack(fill="both", expand=True)
        self.prompts.insert("1.0", "a photo of a cat.\na photo of a dog.")
        return self.prompts

    def validate(self) -> bool:
        prompts = [line.strip() for line in self.prompts.get("1.0", "end").splitlines() if line.strip()]
        if len(prompts) < 2:
            messagebox.showinfo(
                "More descriptions needed",
                "Enter at least two non-empty descriptions, one per line.",
                parent=self,
            )
            return False
        return True

    def apply(self) -> None:
        self.result = [line.strip() for line in self.prompts.get("1.0", "end").splitlines() if line.strip()]


class CLIPZeroShotTool(ForensicsTool):
    tool_id = "clip_zero_shot"
    title = "CLIP zero-shot classification"
    category = "Vision-language"
    description = "Compare the current image with any list of text descriptions using pretrained CLIP."

    def __init__(self) -> None:
        self.model = None
        self.processor = None
        self.torch = None
        self.device = None

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        dialog = _CLIPPromptDialog(parent)
        if dialog.result is None:
            return None

        self._load_model()
        torch = self.torch
        prompts = dialog.result

        # Encode the image and candidate descriptions in CLIP's shared embedding space.
        image_inputs = self.processor(images=document.current.convert("RGB"), return_tensors="pt")
        image_inputs = image_inputs.to(self.device)
        text_inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        text_inputs = text_inputs.to(self.device)
        with torch.inference_mode():
            image_embedding = self._as_tensor(self.model.get_image_features(**image_inputs))
            text_embedding = self._as_tensor(self.model.get_text_features(**text_inputs))
            image_embedding = torch.nn.functional.normalize(image_embedding, dim=-1)
            text_embedding = torch.nn.functional.normalize(text_embedding, dim=-1)

            # Scaled cosine similarities become a probability distribution over the prompts.
            logits = self.model.logit_scale.exp() * image_embedding @ text_embedding.T
            probabilities = logits.softmax(dim=-1)[0].cpu().numpy()

        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        details = {
            "Model": MODEL_NAME,
            "Predicted description": prompts[best],
            "Top probability": f"{float(probabilities[best]):.4f}",
        }
        details.update({
            f"p({prompts[int(index)]})": f"{float(probabilities[index]):.4f}"
            for index in order
        })
        return ToolResult(
            message=f"Best match: {prompts[best]} ({probabilities[best]:.2f}).",
            details=details,
        )

    def _load_model(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as error:
            raise RuntimeError(
                "CLIP requires PyTorch and Transformers. Install them with: pip install torch transformers"
            ) from error

        # Use the same pretrained CLIP model as the class notebook and reuse it between runs.
        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.model = CLIPModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        self.torch = torch

    def _as_tensor(self, output):
        # Newer Transformers versions may wrap pooled features in an output object.
        return output if self.torch.is_tensor(output) else output.pooler_output
