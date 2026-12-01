"""Contract implemented by every feature shown in the sidebar."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import tkinter as tk
from typing import Any, Callable, Literal

from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument

OutputKind = Literal["transform", "overlay", "artifact", "analysis"]


@dataclass(frozen=True)
class LegendItem:
    label: str
    color: str


@dataclass(frozen=True)
class ResultArtifact:
    title: str
    image: Image.Image
    kind: str = "figure"
    subtitle: str = ""
    promotable: bool = False


@dataclass(frozen=True)
class ToolResult:
    """A tool may produce an image, textual measurements, or both."""

    message: str
    image: Image.Image | None = None
    details: dict[str, Any] = field(default_factory=dict)
    output_kind: OutputKind = "transform"
    artifacts: tuple[ResultArtifact, ...] = ()
    scores: dict[str, float] | None = None
    highlights: dict[str, str] = field(default_factory=dict)
    legend: tuple[LegendItem, ...] = ()
    passport: dict[str, Any] | None = None
    passport_name: str | None = None


class ForensicsTool(ABC):
    """Base class for a functionality/module in the application."""

    tool_id = "tool"
    title = "Unnamed tool"
    category = "Other"
    description = ""
    requires_image = True
    tool_kind: OutputKind = "transform"
    keywords: tuple[str, ...] = ()
    is_heavy: bool = False
    supports_async: bool = False

    @abstractmethod
    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        """Run the feature; return ``None`` when the user cancels."""

    def collect_params(self, parent: tk.Misc, document: ImageDocument) -> Any:
        return None

    def execute(self, document: DocumentSnapshot | ImageDocument, params: Any, progress: Callable[[str, float | None], None] | None = None) -> ToolResult | None:
        raise NotImplementedError("This tool does not implement execute().")
