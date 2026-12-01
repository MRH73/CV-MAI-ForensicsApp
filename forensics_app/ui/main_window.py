"""The Precision Forensic Darkroom main window and event coordination."""

from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from PIL import UnidentifiedImageError

from forensics_app.core import ImageDocument, OPEN_TYPES, SAVE_TYPES
from forensics_app.tools import TOOL_DOMAINS
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.tools.registry import ToolRegistry
from .analysis_view import AnalysisView
from .image_view import ImageView
from .inspector import Inspector
from .task_runner import TaskRunner
from .theme import COLORS, apply_theme, get_fonts
from .tool_sidebar import ToolSidebar
from .tooltips import attach_tooltip

_TEXT_INPUT_WIDGETS = (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, tk.Spinbox, ttk.Spinbox)


def shortcut_spec(platform: str | None = None) -> dict[str, str]:
    """Return platform-appropriate keyboard modifier and menu accelerator labels."""
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return {
            "modifier": "Command",
            "open": "⌘O",
            "save": "⇧⌘S",
            "undo": "⌘Z",
            "redo": "⇧⌘Z",
            "search": "⌘K",
        }
    return {
        "modifier": "Control",
        "open": "Ctrl+O",
        "save": "Ctrl+Shift+S",
        "undo": "Ctrl+Z",
        "redo": "Ctrl+Y",
        "search": "Ctrl+K",
    }


class MainWindow:
    """Main darkroom application shell integrating sidebar, viewports, inspector, and async runner."""

    def __init__(self, root: tk.Tk, registry: ToolRegistry) -> None:
        self.root = root
        self.registry = registry
        self.document = ImageDocument()
        self.task_runner = TaskRunner(self.root)
        self.status = tk.StringVar(self.root, value="Ready. Open an image to begin.")

        self._is_busy = False
        self._artifact_count = 0
        self._state_legends: dict[int, tuple[LegendItem, ...]] = {}
        self._shortcuts = shortcut_spec()

        self._configure_window()
        self._build_menu()
        self._build_layout()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._refresh()

    # ------------------------------------------------------------------
    # Window setup, menu bar, layout, shortcuts
    # ------------------------------------------------------------------
    def _configure_window(self) -> None:
        self.theme = apply_theme(self.root)
        self._fonts = get_fonts(self.root)
        self.root.title("ForensicsApp")
        self.root.geometry("1280x800")
        self.root.minsize(920, 600)

    def _build_menu(self) -> None:
        sc = self._shortcuts
        menu_kwargs: dict[str, Any] = {
            "tearoff": False,
        }
        if sys.platform != "darwin":
            menu_kwargs.update(
                {
                    "background": COLORS["bg_elevated"],
                    "foreground": COLORS["text_primary"],
                    "activebackground": COLORS["accent_primary"],
                    "activeforeground": "#FFFFFF",
                }
            )

        menubar = tk.Menu(self.root)

        self.file_menu = tk.Menu(menubar, **menu_kwargs)
        self.file_menu.add_command(
            label="Open Image…",
            command=self.open_image,
            accelerator=sc["open"],
        )
        self.file_menu.add_command(
            label="Save Result…",
            command=self.save_image,
            accelerator=sc["save"],
        )
        self.file_menu.add_separator()
        self.file_menu.add_command(label="Exit", command=self.on_close)
        menubar.add_cascade(label="File", menu=self.file_menu)

        self.edit_menu = tk.Menu(menubar, **menu_kwargs)
        self.edit_menu.add_command(
            label="Undo",
            command=self.undo,
            accelerator=sc["undo"],
        )
        self.edit_menu.add_command(
            label="Redo",
            command=self.redo,
            accelerator=sc["redo"],
        )
        self.edit_menu.add_command(
            label="Reset to Original",
            command=self.reset,
        )
        self.edit_menu.add_separator()
        self.edit_menu.add_command(
            label="Search Tools…",
            command=self.focus_tool_search,
            accelerator=sc["search"],
        )
        menubar.add_cascade(label="Edit", menu=self.edit_menu)

        self.help_menu = tk.Menu(menubar, **menu_kwargs)
        self.help_menu.add_command(label="About ForensicsApp", command=self.show_about)
        menubar.add_cascade(label="Help", menu=self.help_menu)

        self.root.configure(menu=menubar)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, style="App.TFrame")
        container.pack(fill="both", expand=True)

        # Compact darkroom toolbar
        toolbar = ttk.Frame(container, style="Toolbar.TFrame", padding=(10, 6))
        toolbar.pack(fill="x")

        sc = self._shortcuts
        self.open_button = ttk.Button(
            toolbar,
            text="Open Image",
            style="Primary.TButton",
            command=self.open_image,
        )
        self.open_button.pack(side="left")
        attach_tooltip(self.open_button, f"Open an evidence image ({sc['open']})")

        self.save_button = ttk.Button(
            toolbar,
            text="Save Result",
            style="Secondary.TButton",
            command=self.save_image,
        )
        self.save_button.pack(side="left", padx=(6, 0))
        attach_tooltip(self.save_button, f"Save the processed working image ({sc['save']})")

        ttk.Separator(toolbar, orient="vertical", style="Dark.TSeparator").pack(
            side="left", fill="y", padx=10, pady=2
        )

        self.undo_button = ttk.Button(
            toolbar,
            text="Undo",
            style="Secondary.TButton",
            command=self.undo,
        )
        self.undo_button.pack(side="left")
        attach_tooltip(self.undo_button, f"Undo last image operation ({sc['undo']})")

        self.redo_button = ttk.Button(
            toolbar,
            text="Redo",
            style="Secondary.TButton",
            command=self.redo,
        )
        self.redo_button.pack(side="left", padx=(6, 0))
        attach_tooltip(self.redo_button, f"Redo image operation ({sc['redo']})")

        self.reset_button = ttk.Button(
            toolbar,
            text="Reset",
            style="Secondary.TButton",
            command=self.reset,
        )
        self.reset_button.pack(side="left", padx=(6, 0))
        attach_tooltip(self.reset_button, "Restore the original unopened evidence state")

        # Animated busy progressbar on the right side of the toolbar (packed when busy)
        self.progress_bar = ttk.Progressbar(
            toolbar,
            style="Dark.Horizontal.TProgressbar",
            mode="indeterminate",
            length=150,
            maximum=100.0,
        )

        ttk.Separator(container, orient="horizontal", style="Dark.TSeparator").pack(fill="x")

        # 3-pane workspace: ToolSidebar | Tabbed Viewport | Inspector
        self.paned = ttk.Panedwindow(container, orient="horizontal", style="Dark.TPanedwindow")
        self.paned.pack(fill="both", expand=True)

        self.sidebar = ToolSidebar(
            self.paned,
            self.registry,
            on_select=self.run_tool,
            has_image=self.document.is_loaded,
            width=285,
        )
        self.paned.add(self.sidebar, weight=0)

        # Center tabbed viewport
        viewport_container = ttk.Frame(self.paned, style="App.TFrame", padding=(4, 4, 4, 0))
        self.paned.add(viewport_container, weight=1)

        self.viewport_notebook = ttk.Notebook(viewport_container, style="Dark.TNotebook")
        self.viewport_notebook.pack(fill="both", expand=True)

        quick_actions = self._build_quick_actions()
        self.image_view = ImageView(
            self.viewport_notebook,
            on_open_request=self.open_image,
            quick_actions=quick_actions,
        )
        self.analysis_view = AnalysisView(self.viewport_notebook)

        self.viewport_notebook.add(self.image_view, text="Working Image")
        self.viewport_notebook.add(self.analysis_view, text="Analysis Output")

        # Right tabbed inspector
        self.inspector = Inspector(
            self.paned,
            on_history_jump=self.jump_to_history,
            width=320,
        )
        self.paned.add(self.inspector, weight=0)

        # Bottom status bar
        ttk.Separator(container, orient="horizontal", style="Dark.TSeparator").pack(fill="x")
        status_bar = ttk.Frame(container, style="Toolbar.TFrame", padding=(10, 5))
        status_bar.pack(fill="x")

        self.status_label = ttk.Label(
            status_bar,
            textvariable=self.status,
            style="Muted.TLabel",
            anchor="w",
        )
        self.status_label.pack(side="left", fill="x", expand=True)

    def _build_quick_actions(self) -> list[tuple[str, Any]]:
        """Expose up to two standalone (no-image) tools on the empty viewport."""
        actions: list[tuple[str, Any]] = []
        for tool in self.registry.all():
            if not tool.requires_image:
                actions.append((tool.title, lambda selected=tool: self.run_tool(selected)))
            if len(actions) >= 2:
                break
        return actions

    def _bind_shortcuts(self) -> None:
        mod = self._shortcuts["modifier"]

        def _is_text_focus(event: tk.Event | None) -> bool:
            widget = event.widget if event is not None else self.root.focus_get()
            return isinstance(widget, _TEXT_INPUT_WIDGETS)

        def _on_open(_event: tk.Event) -> str:
            self.open_image()
            return "break"

        def _on_save(_event: tk.Event) -> str:
            self.save_image()
            return "break"

        def _on_undo(event: tk.Event) -> str | None:
            if _is_text_focus(event):
                return None
            self.undo()
            return "break"

        def _on_redo(event: tk.Event) -> str | None:
            if _is_text_focus(event):
                return None
            self.redo()
            return "break"

        def _on_search(_event: tk.Event) -> str:
            self.focus_tool_search()
            return "break"

        for seq in (f"<{mod}-o>", f"<{mod}-O>"):
            self.root.bind(seq, _on_open)
        for seq in (f"<{mod}-Shift-S>", f"<{mod}-Shift-s>"):
            self.root.bind(seq, _on_save)
        for seq in (f"<{mod}-z>",):
            self.root.bind(seq, _on_undo)
        for seq in (f"<{mod}-y>", f"<{mod}-Y>", f"<{mod}-Shift-Z>", f"<{mod}-Shift-z>"):
            self.root.bind(seq, _on_redo)
        for seq in (f"<{mod}-k>", f"<{mod}-K>"):
            self.root.bind(seq, _on_search)

    # ------------------------------------------------------------------
    # Navigation & window lifecycle
    # ------------------------------------------------------------------
    def focus_tool_search(self) -> None:
        """Focus the sidebar search input."""
        self.sidebar.focus_search()

    def _confirm_discard_changes(self, action: str) -> bool:
        if not self.document.is_modified:
            return True
        choice = messagebox.askyesnocancel(
            "Unsaved changes",
            f"The current image has unsaved changes. Save before {action}?",
            parent=self.root,
        )
        if choice is None:
            return False
        if choice is True:
            return self.save_image()
        return True

    def on_close(self) -> None:
        """Confirm unsaved changes before closing the application window."""
        if not self._confirm_discard_changes("closing ForensicsApp"):
            return
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # Document actions
    # ------------------------------------------------------------------
    def open_image(self, path: str | Path | None = None) -> bool:
        """Open an evidence image, prompting if the current image has unsaved edits."""
        if self._is_busy:
            self.status.set("Please wait for the current operation to finish.")
            return False
        if not self._confirm_discard_changes("opening another image"):
            return False

        if path is None:
            filename = filedialog.askopenfilename(
                title="Open evidence image",
                filetypes=OPEN_TYPES,
                parent=self.root,
            )
            if not filename:
                return False
            chosen = Path(filename)
        else:
            chosen = Path(path)

        try:
            self.document.load(chosen)
        except (OSError, UnidentifiedImageError) as error:
            messagebox.showerror("Could not open image", str(error), parent=self.root)
            return False

        self._state_legends.clear()
        self._clear_analysis_output()
        self.viewport_notebook.select(self.image_view)
        self.status.set(f"Opened {chosen.name}")
        self._show_default_details()
        self._refresh()
        return True

    def save_image(self, path: str | Path | None = None) -> bool:
        """Save the current working image to disk. Returns ``True`` on success."""
        if self._is_busy:
            return False
        if not self._require_image():
            return False

        if path is None:
            source = self.document.path
            initial = f"{source.stem}_result.png" if source else "result.png"
            filename = filedialog.asksaveasfilename(
                title="Save processed image",
                defaultextension=".png",
                initialfile=initial,
                filetypes=SAVE_TYPES,
                parent=self.root,
            )
            if not filename:
                return False
            target = Path(filename)
        else:
            target = Path(path)

        try:
            self.document.save(target)
        except OSError as error:
            messagebox.showerror("Could not save image", str(error), parent=self.root)
            return False

        self.status.set(f"Saved result as {target.name}")
        self._refresh()
        return True

    def undo(self) -> None:
        if self._is_busy:
            return
        if self.document.undo():
            self.status.set(f"Undo — now at {self.document.current_label}.")
            self._refresh()

    def redo(self) -> None:
        if self._is_busy:
            return
        if self.document.redo():
            self.status.set(f"Redo — now at {self.document.current_label}.")
            self._refresh()

    def reset(self) -> None:
        if self._is_busy:
            return
        if self.document.reset():
            self.status.set("Restored the original image.")
            self._refresh()

    def jump_to_history(self, index: int) -> None:
        """Jump directly to a state in the document's undo/redo history."""
        if self._is_busy:
            return
        if self.document.jump_to(index):
            self.status.set(f"Jumped to history state: {self.document.current_label}.")
            self._refresh()

    # ------------------------------------------------------------------
    # Tool execution (sync + async via TaskRunner)
    # ------------------------------------------------------------------
    def run_tool(self, tool: ForensicsTool) -> None:
        """Run *tool* either asynchronously via :class:`TaskRunner` or synchronously."""
        if self._is_busy or self.task_runner.is_busy:
            self.status.set("Please wait for the current operation to finish.")
            return
        if tool.requires_image and not self._require_image():
            return

        if tool.supports_async:
            self._run_tool_async(tool)
        else:
            self._run_tool_sync(tool)

    def _run_tool_async(self, tool: ForensicsTool) -> None:
        overrides_collect = type(tool).collect_params is not ForensicsTool.collect_params
        try:
            params = tool.collect_params(self.root, self.document)
        except Exception as error:
            messagebox.showerror(f"{tool.title} failed", str(error), parent=self.root)
            self.status.set(f"Error in {tool.title}.")
            return

        if overrides_collect and params is None:
            self.status.set(f"Cancelled {tool.title}.")
            return

        snapshot = self.document.snapshot()
        self._set_busy(True, f"Running {tool.title}…")

        started = self.task_runner.run(
            lambda report: tool.execute(snapshot, params, progress=report),
            on_progress=self._on_task_progress,
            on_success=lambda result: self._on_async_success(tool, result),
            on_error=lambda error: self._on_async_error(tool, error),
            initial_message=f"Running {tool.title}…",
        )
        if not started:
            self._set_busy(False, "Could not start background operation.")

    def _run_tool_sync(self, tool: ForensicsTool) -> None:
        self._set_busy(True, f"Running {tool.title}…")
        try:
            self.root.update_idletasks()
        except tk.TclError:
            pass

        try:
            result = tool.run(self.root, self.document)
        except Exception as error:
            self._set_busy(False)
            messagebox.showerror(f"{tool.title} failed", str(error), parent=self.root)
            self.status.set(f"Error in {tool.title}.")
            return

        self._set_busy(False)
        self._apply_tool_result(tool, result)

    def _on_task_progress(self, message: str, fraction: float | None) -> None:
        if not self._root_alive():
            return
        self.status.set(message)
        self.image_view.set_busy(True, message)
        if fraction is None:
            if str(self.progress_bar.cget("mode")) != "indeterminate":
                self.progress_bar.configure(mode="indeterminate")
                self.progress_bar.start(12)
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate", value=fraction * 100.0)

    def _on_async_success(self, tool: ForensicsTool, result: ToolResult | None) -> None:
        if not self._root_alive():
            return
        self._set_busy(False)
        self._apply_tool_result(tool, result)

    def _on_async_error(self, tool: ForensicsTool, error: Exception) -> None:
        if not self._root_alive():
            return
        self._set_busy(False)
        messagebox.showerror(f"{tool.title} failed", str(error), parent=self.root)
        self.status.set(f"Error in {tool.title}.")

    def _apply_tool_result(self, tool: ForensicsTool, result: ToolResult | None) -> None:
        if result is None:
            self.status.set(f"Cancelled {tool.title}.")
            return

        # Determine how visual outputs should be routed.
        artifacts: tuple[ResultArtifact, ...] = tuple(result.artifacts)
        output_kind = getattr(result, "output_kind", "transform")
        should_apply_to_document = (
            result.image is not None
            and output_kind in ("transform", "overlay")
            and self.document.is_loaded
        )

        if should_apply_to_document and result.image is not None:
            self.document.apply(result.image, label=tool.title)
            if result.legend:
                self._state_legends[self.document._state_id] = tuple(result.legend)
            else:
                self._state_legends.pop(self.document._state_id, None)
        elif result.image is not None and not artifacts:
            # Artifact/analysis image or standalone tool output without loaded document:
            # present non-destructively in Analysis Output instead of overwriting document.
            artifacts = (
                ResultArtifact(
                    title=tool.title,
                    image=result.image,
                    kind="figure",
                    promotable=self.document.is_loaded,
                ),
            )

        if artifacts:
            self._show_analysis_artifacts(artifacts)
        elif should_apply_to_document:
            self.viewport_notebook.select(self.image_view)

        self.inspector.show_result(result, tool_title=tool.title)
        if result.highlights or result.scores or result.details or result.passport:
            self.inspector.select_tab("results")

        self.status.set(result.message)
        self._refresh()

    # ------------------------------------------------------------------
    # Analysis viewport & artifact promotion
    # ------------------------------------------------------------------
    def _show_analysis_artifacts(self, artifacts: tuple[ResultArtifact, ...]) -> None:
        self._artifact_count = len(artifacts)
        self.analysis_view.show_artifacts(artifacts, on_promote=self._promote_artifact)
        self.viewport_notebook.tab(
            self.analysis_view,
            text=f"Analysis Output ({self._artifact_count})",
        )
        self.viewport_notebook.select(self.analysis_view)

    def _clear_analysis_output(self) -> None:
        self._artifact_count = 0
        self.analysis_view.clear()
        self.viewport_notebook.tab(self.analysis_view, text="Analysis Output")

    def _promote_artifact(self, artifact: ResultArtifact) -> None:
        if self._is_busy:
            return
        if self.document.is_loaded:
            self.document.apply(artifact.image, label=f"Promote: {artifact.title}")
        else:
            self.document.original = artifact.image.copy()
            self.document.current = artifact.image.copy()
        self.viewport_notebook.select(self.image_view)
        self.status.set(f"Promoted '{artifact.title}' to working image.")
        self._refresh()

    # ------------------------------------------------------------------
    # UI state synchronization
    # ------------------------------------------------------------------
    def _root_alive(self) -> bool:
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._is_busy = bool(busy)
        if not self._root_alive():
            return

        try:
            self.root.configure(cursor="watch" if busy else "")
        except tk.TclError:
            pass

        if busy:
            if not self.progress_bar.winfo_manager():
                self.progress_bar.pack(side="right", padx=(8, 0))
            self.progress_bar.configure(mode="indeterminate", value=0.0)
            self.progress_bar.start(12)
            if message:
                self.status.set(message)
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(value=0.0)
            if self.progress_bar.winfo_manager():
                self.progress_bar.pack_forget()

        self.image_view.set_busy(busy, message)
        self._update_action_states()

    def _can_reset(self) -> bool:
        return (
            self.document.is_loaded
            and self.document.original is not None
            and self.document._state_id != self.document._original_state_id
        )

    def _update_action_states(self) -> None:
        busy = self._is_busy
        loaded = self.document.is_loaded
        can_undo = self.document.can_undo and not busy
        can_redo = self.document.can_redo and not busy
        can_reset = self._can_reset() and not busy
        can_open = not busy
        can_save = loaded and not busy

        self.open_button.configure(state="normal" if can_open else "disabled")
        self.save_button.configure(state="normal" if can_save else "disabled")
        self.undo_button.configure(state="normal" if can_undo else "disabled")
        self.redo_button.configure(state="normal" if can_redo else "disabled")
        self.reset_button.configure(state="normal" if can_reset else "disabled")

        self.file_menu.entryconfigure("Open Image…", state="normal" if can_open else "disabled")
        self.file_menu.entryconfigure("Save Result…", state="normal" if can_save else "disabled")
        self.edit_menu.entryconfigure("Undo", state="normal" if can_undo else "disabled")
        self.edit_menu.entryconfigure("Redo", state="normal" if can_redo else "disabled")
        self.edit_menu.entryconfigure(
            "Reset to Original", state="normal" if can_reset else "disabled"
        )

        self.sidebar.set_has_image(loaded)
        self.sidebar.set_busy(busy)

    def _require_image(self) -> bool:
        if self.document.is_loaded:
            return True
        messagebox.showinfo("No image loaded", "Open an image first.", parent=self.root)
        return False

    def _refresh(self) -> None:
        legend = self._state_legends.get(self.document._state_id, ()) if self.document.is_loaded else ()
        self.image_view.show(
            self.document.current,
            original=self.document.original,
            legend=legend,
        )
        self.inspector.update_document(self.document)
        self._update_action_states()

        if self.document.path is not None:
            name = self.document.path.name
        elif self.document.is_loaded:
            name = "Unsaved image"
        else:
            name = "No image"
        dirty = " *" if self.document.is_modified else ""
        self.root.title(f"ForensicsApp — {name}{dirty}")

    def _show_default_details(self) -> None:
        image = self.document.current
        if image is None:
            self.inspector.clear_results()
            return
        self.inspector.show_details(
            {
                "File": self.document.path.name if self.document.path else "—",
                "Size": f"{image.width} × {image.height}",
                "Mode": image.mode,
            },
            heading="Image Summary",
        )

    # ------------------------------------------------------------------
    # Portfolio About dialog
    # ------------------------------------------------------------------
    def show_about(self) -> tk.Toplevel:
        """Open a darkroom About dialog describing the ForensicsApp portfolio."""
        dialog = tk.Toplevel(self.root)
        dialog.title("About ForensicsApp")
        dialog.resizable(False, False)
        apply_theme(dialog)

        outer = ttk.Frame(dialog, style="Surface.TFrame", padding=(22, 18))
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="ForensicsApp", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Precision Forensic Darkroom — MSc Computer Vision Portfolio (2026–2027)",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        card = ttk.Frame(outer, style="Card.TFrame", padding=(14, 12))
        card.pack(fill="x", pady=(0, 12))

        total_tools = len(self.registry.all())
        ttk.Label(
            card,
            text=f"{total_tools} integrated forensic & computer vision tools across {len(TOOL_DOMAINS)} domains:",
            style="CardTitle.TLabel",
        ).pack(anchor="w", pady=(0, 6))

        domains_text = "\n".join(f"•  {domain}" for domain in TOOL_DOMAINS)
        ttk.Label(
            card,
            text=domains_text,
            style="CardBody.TLabel",
            justify="left",
        ).pack(anchor="w")

        ttk.Label(
            outer,
            text=(
                "Features non-destructive undo/redo history, interactive zoom/pan and "
                "split-screen comparison, background execution for deep learning models, "
                "and structured Model Passport inspection."
            ),
            style="Caption.TLabel",
            wraplength=430,
            justify="left",
        ).pack(anchor="w", pady=(0, 14))

        ttk.Separator(outer, orient="horizontal", style="Dark.TSeparator").pack(
            fill="x", pady=(0, 10)
        )
        ttk.Button(
            outer,
            text="Close",
            style="Primary.TButton",
            command=dialog.destroy,
        ).pack(side="right")

        dialog.bind("<Escape>", lambda _e: dialog.destroy())
        dialog.transient(self.root)
        return dialog
