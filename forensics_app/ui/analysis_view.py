"""Non-destructive viewer for analysis result artifacts."""
from __future__ import annotations

import tkinter as tk
import re
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Callable, Sequence

from forensics_app.ui.image_view import ImageView

if TYPE_CHECKING:
    from forensics_app.tools.base import ResultArtifact


class AnalysisView(ttk.Frame):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, padding=8)
        self._artifacts: tuple[ResultArtifact, ...] = ()
        self._on_promote: Callable[[ResultArtifact], None] | None = None
        self._index = 0
        self.style = ttk.Style(self)
        self.tabs = ttk.Frame(self); self.tabs.pack(fill="x")
        self.heading = ttk.Label(self, text="", font=("TkDefaultFont", 14, "bold")); self.heading.pack(anchor="w", pady=(6, 0))
        self.subtitle = ttk.Label(self, text=""); self.subtitle.pack(anchor="w")
        self.viewer = ImageView(self)
        self.actions = ttk.Frame(self); self.actions.pack(side="bottom", fill="x")
        self.save_button = ttk.Button(self.actions, text="Save PNG…", command=self._save); self.save_button.pack(side="left")
        self.promote_button = ttk.Button(self.actions, text="Promote to Working Image", command=self._promote); self.promote_button.pack(side="right")
        for widget, style_name in ((self.tabs, "Toolbar.TFrame"), (self.heading, "Title.TLabel"),
                                   (self.subtitle, "Muted.TLabel"), (self.actions, "Surface.TFrame"),
                                   (self.save_button, "Ghost.TButton"), (self.promote_button, "Primary.TButton")):
            self._apply_style(widget, style_name)
        self.empty = ttk.Label(self, text="Run an analysis, visualization, or matching tool to view outputs here.", anchor="center", wraplength=480)
        self.clear()

    def _apply_style(self, widget: ttk.Widget, style_name: str) -> None:
        """Use configured darkroom styles when available; ttk falls back otherwise."""
        try:
            if self.style.lookup(style_name, "background") or self.style.lookup(style_name, "foreground"):
                widget.configure(style=style_name)
        except tk.TclError:
            pass

    def show_artifacts(self, artifacts: Sequence[ResultArtifact], *, on_promote: Callable[[ResultArtifact], None] | None = None) -> None:
        self._artifacts = tuple(artifacts); self._on_promote = on_promote; self._index = 0
        for child in self.tabs.winfo_children(): child.destroy()
        self.empty.pack_forget()
        if not self._artifacts:
            self.clear(); return
        if len(self._artifacts) > 1:
            for i, artifact in enumerate(self._artifacts):
                ttk.Button(self.tabs, text=artifact.title, command=lambda i=i:self._select(i)).pack(side="left", padx=2)
        self.viewer.pack(fill="both", expand=True, pady=6)
        self.save_button.pack(side="left", in_=self.actions)
        self._select(0)

    def _select(self, index: int) -> None:
        self._index = index
        artifact = self._artifacts[index]
        self.heading.configure(text=artifact.title); self.subtitle.configure(text=artifact.subtitle)
        self.viewer.show(artifact.image)
        if artifact.promotable and self._on_promote:
            self.promote_button.pack(side="right"); self.promote_button.state(["!disabled"])
        else: self.promote_button.pack_forget()

    def _save(self) -> None:
        if not self._artifacts: return
        artifact=self._artifacts[self._index]
        initialfile=re.sub(r"[^A-Za-z0-9._ -]+", "", artifact.title).strip(" .") or "analysis"
        path=filedialog.asksaveasfilename(parent=self, initialfile=f"{initialfile}.png", defaultextension=".png",filetypes=(("PNG image","*.png"),("All files","*.*")))
        if path: self._artifacts[self._index].image.save(path, format="PNG")

    def _promote(self) -> None:
        if self._artifacts and self._on_promote: self._on_promote(self._artifacts[self._index])

    def clear(self) -> None:
        self._artifacts=(); self._on_promote=None
        for child in self.tabs.winfo_children(): child.destroy()
        self.heading.configure(text=""); self.subtitle.configure(text="")
        self.viewer.show(None); self.viewer.pack_forget()
        self.save_button.pack_forget(); self.promote_button.pack_forget()
        self.empty.pack(fill="both", expand=True)
