"""Unit and real-Tk smoke tests for the WP4 darkroom shell, sidebar, and inspector."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument
from forensics_app.tools import (
    LEGACY_CATEGORY_MAP,
    TOOL_DOMAINS,
    build_tool_registry,
    resolve_tool_domain,
)
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.tools.registry import ToolRegistry
import forensics_app.ui as ui_pkg
from forensics_app.ui.inspector import Inspector, sort_scores
from forensics_app.ui.main_window import MainWindow, shortcut_spec
from forensics_app.ui.theme import COLORS, apply_theme
from forensics_app.ui.tool_sidebar import ToolSidebar, scroll_units_from_delta


class _LegacyTransformTool(ForensicsTool):
    tool_id = "test_legacy_transform"
    title = "Legacy Invert"
    category = "Starter tools"
    description = "Sync transform returning ToolResult(image=...)."
    tool_kind = "transform"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        assert document.current is not None
        out = Image.new("RGB", document.current.size, (10, 200, 30))
        return ToolResult(
            message="Applied legacy invert.",
            image=out,
            details={"Operation": "Legacy Invert", "Color": "(10, 200, 30)"},
        )


class _OverlayTool(ForensicsTool):
    tool_id = "test_overlay"
    title = "Overlay Boxes"
    category = "Deep learning"
    description = "Draws detection overlay with legend."
    tool_kind = "overlay"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        assert document.current is not None
        out = Image.new("RGB", document.current.size, (30, 40, 200))
        return ToolResult(
            message="Overlay complete.",
            image=out,
            output_kind="overlay",
            legend=(LegendItem("RBC", "#22C55E"), LegendItem("WBC", "#3B82F6")),
            highlights={"Detections": "4", "Top Conf": "96.4%"},
            scores={"RBC": 0.72, "WBC": 0.21, "Platelet": 0.07},
            details={"Model": "YOLO11n", "Count": 4},
            passport={"model_name": "test_yolo", "task": "detection"},
            passport_name="test_yolo_passport.json",
        )


class _ArtifactTool(ForensicsTool):
    tool_id = "test_artifact"
    title = "Spectral Chart"
    category = "Visualization"
    description = "Produces a non-destructive figure artifact."
    tool_kind = "artifact"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        fig = Image.new("RGB", (32, 24), (240, 180, 20))
        return ToolResult(
            message="Generated spectral chart.",
            output_kind="artifact",
            artifacts=(
                ResultArtifact(
                    title="Spectral Chart",
                    image=fig,
                    kind="figure",
                    subtitle="Frequency domain magnitude",
                    promotable=True,
                ),
            ),
            details={"Bands": 3},
        )


class _ImageArtifactKindTool(ForensicsTool):
    tool_id = "test_image_artifact_kind"
    title = "Single Artifact Image"
    category = "Visualization"
    description = "Returns image with output_kind='artifact' and empty artifacts tuple."
    tool_kind = "artifact"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        fig = Image.new("RGB", (20, 20), (120, 20, 220))
        return ToolResult(
            message="Generated standalone artifact.",
            image=fig,
            output_kind="artifact",
            details={"Kind": "artifact"},
        )


class _AsyncTool(ForensicsTool):
    tool_id = "test_async_tool"
    title = "Async Classifier"
    category = "Deep learning"
    description = "Runs classification on a background thread."
    tool_kind = "analysis"
    is_heavy = True
    supports_async = True

    def __init__(self, *, tool_id: str = "test_async_tool", cancel: bool = False, fail: bool = False) -> None:
        self.tool_id = tool_id
        self.cancel = cancel
        self.fail = fail
        self.collect_thread_id: int | None = None
        self.execute_thread_id: int | None = None
        self.received_snapshot: DocumentSnapshot | None = None
        self.execute_called = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        raise AssertionError("supports_async=True tools must execute via execute(), not run().")

    def collect_params(self, parent: tk.Misc, document: ImageDocument):
        self.collect_thread_id = threading.get_ident()
        if self.cancel:
            return None
        return {"top_k": 3}

    def execute(self, document, params, progress=None):
        self.execute_called = True
        self.execute_thread_id = threading.get_ident()
        self.received_snapshot = document
        if progress is not None:
            progress("Encoding image…", 0.4)
            time.sleep(0.02)
            progress("Scoring classes…", 0.9)
        if self.fail:
            raise RuntimeError("Synthetic async failure")
        return ToolResult(
            message=f"Classified top {params['top_k']} classes.",
            output_kind="analysis",
            highlights={"Predicted": "airplane", "Confidence": "91.5%"},
            scores={"cat": 0.03, "airplane": 0.915, "ship": 0.055},
            details={"Top-K": params["top_k"], "Predicted": "airplane"},
            passport={"model_name": "cifar10_vgg", "task": "classification"},
            passport_name="cifar10_vgg_passport.json",
        )


class _DefaultCollectAsyncTool(ForensicsTool):
    tool_id = "test_default_collect_async"
    title = "No-Dialog Async Tool"
    category = "Filters"
    description = "Uses default collect_params() and runs execute() asynchronously."
    tool_kind = "analysis"
    supports_async = True

    def __init__(self) -> None:
        self.executed = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        raise AssertionError("Should run asynchronously.")

    def execute(self, document, params, progress=None):
        self.executed = True
        return ToolResult(message="No-dialog async finished.", output_kind="analysis", details={"OK": "yes"})


class _FailingSyncTool(ForensicsTool):
    tool_id = "test_failing_sync"
    title = "Broken Sync Tool"
    category = "Filters"
    description = "Always raises an error."
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult:
        raise ValueError("Synthetic sync crash")


class ShellPureUnitTests(unittest.TestCase):
    def test_registry_has_all_37_tools_ordered_across_7_domains(self) -> None:
        registry = build_tool_registry()
        tools = registry.all()
        self.assertEqual(len(tools), 37)
        self.assertEqual(len(TOOL_DOMAINS), 7)

        # Verify resolved domains appear in exact TOOL_DOMAINS order without interleaving.
        seen_domains: list[str] = []
        for tool in tools:
            domain = resolve_tool_domain(tool.category)
            self.assertIn(domain, TOOL_DOMAINS)
            if not seen_domains or seen_domains[-1] != domain:
                seen_domains.append(domain)
        self.assertEqual(tuple(seen_domains), TOOL_DOMAINS)

        # Spot-check key preserved tool_ids across all 7 domains.
        expected_ids = {
            "image_info",
            "grayscale",
            "contrast_stretching",
            "clahe",
            "gaussian_blur",
            "canny_edge_detection",
            "hog_detection",
            "normalized_cross_correlation",
            "folder_feature_matching",
            "face_detection",
            "eigenfaces",
            "codebook_construction",
            "bovw_classification",
            "model_classification",
            "blood_cell_detection",
            "food_segmentation",
            "feature_projection",
            "clip_zero_shot",
        }
        actual_ids = {tool.tool_id for tool in tools}
        self.assertTrue(expected_ids.issubset(actual_ids))

    def test_resolve_tool_domain_maps_legacy_and_preserves_new(self) -> None:
        for legacy, canonical in LEGACY_CATEGORY_MAP.items():
            self.assertEqual(resolve_tool_domain(legacy), canonical)
        self.assertEqual(resolve_tool_domain("Custom Domain"), "Custom Domain")
        self.assertEqual(resolve_tool_domain("Filtering & Edges"), "Filtering & Edges")

    def test_scroll_units_from_delta_cross_platform(self) -> None:
        self.assertEqual(scroll_units_from_delta(0, "darwin"), 0)
        self.assertEqual(scroll_units_from_delta(3, "darwin"), -3)
        self.assertEqual(scroll_units_from_delta(-2, "darwin"), 2)
        self.assertEqual(scroll_units_from_delta(120, "win32"), -1)
        self.assertEqual(scroll_units_from_delta(-240, "win32"), 2)
        self.assertEqual(scroll_units_from_delta(30, "linux"), -1)
        self.assertEqual(scroll_units_from_delta(-30, "linux"), 1)

    def test_sort_scores_descending_and_formatting(self) -> None:
        sorted_probs = sort_scores({"dog": 0.25, "cat": 0.7, "bird": 0.05, "bad": float("nan")})
        self.assertEqual([item[0] for item in sorted_probs], ["cat", "dog", "bird"])
        self.assertEqual(sorted_probs[0][3], "70.0%")
        self.assertAlmostEqual(sorted_probs[0][2], 0.7)

        sorted_pct = sort_scores({"low": 15.0, "high": 85.5})
        self.assertEqual([item[0] for item in sorted_pct], ["high", "low"])
        self.assertEqual(sorted_pct[0][3], "85.5%")
        self.assertAlmostEqual(sorted_pct[0][2], 0.855)

        sorted_raw = sort_scores({"a": 50.0, "b": 200.0})
        self.assertEqual([item[0] for item in sorted_raw], ["b", "a"])
        self.assertAlmostEqual(sorted_raw[0][2], 1.0)
        self.assertAlmostEqual(sorted_raw[1][2], 0.25)

        self.assertEqual(sort_scores(None), [])
        self.assertEqual(sort_scores({}), [])

    def test_shortcut_spec_platform_aware(self) -> None:
        mac = shortcut_spec("darwin")
        self.assertEqual(mac["modifier"], "Command")
        self.assertIn("O", mac["open"])
        self.assertIn("K", mac["search"])

        win = shortcut_spec("win32")
        self.assertEqual(win["modifier"], "Control")
        self.assertEqual(win["open"], "Ctrl+O")
        self.assertEqual(win["save"], "Ctrl+Shift+S")
        self.assertEqual(win["search"], "Ctrl+K")

    def test_ui_package_exports(self) -> None:
        for name in ("MainWindow", "ToolSidebar", "Inspector", "ImageView", "AnalysisView", "TaskRunner"):
            self.assertTrue(hasattr(ui_pkg, name), f"Missing export: {name}")


class ShellTkSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")

    def tearDown(self) -> None:
        if hasattr(self, "root"):
            try:
                if self.root.winfo_exists():
                    self.root.destroy()
            except tk.TclError:
                pass

    def _pump_until(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_tool_sidebar_search_accordions_badges_and_disabled_state(self) -> None:
        apply_theme(self.root)
        registry = build_tool_registry()
        selected: list[str] = []

        sidebar = ToolSidebar(
            self.root,
            registry,
            on_select=lambda tool: selected.append(tool.tool_id),
            has_image=False,
        )
        sidebar.pack(fill="both", expand=True)
        self.root.update_idletasks()

        groups = sidebar.displayed_categories()
        self.assertEqual(len(groups), 7)
        self.assertEqual(tuple(name for name, _ in groups), TOOL_DOMAINS)
        self.assertEqual(len(sidebar.visible_tool_ids()), 37)

        # Disabled state when no image loaded: grayscale disabled, face_detection enabled.
        self.assertFalse(sidebar._tool_rows["grayscale"].enabled)
        self.assertTrue(sidebar._tool_rows["face_detection"].enabled)
        self.assertEqual(sidebar._tool_rows["grayscale"].badge_label.cget("text"), "transform")

        # Clicking a disabled row does not trigger on_select; clicking enabled row does.
        sidebar.set_has_image(False)
        sidebar._tool_rows["grayscale"].title_label.event_generate("<Button-1>")
        self.assertEqual(selected, [])
        sidebar._tool_rows["face_detection"].title_label.event_generate("<Button-1>")
        self.assertEqual(selected, ["face_detection"])

        # Enable image-requiring tools.
        sidebar.set_has_image(True)
        self.assertTrue(sidebar._tool_rows["grayscale"].enabled)
        sidebar._tool_rows["grayscale"].title_label.event_generate("<Button-1>")
        self.assertEqual(selected, ["face_detection", "grayscale"])

        # Collapsible accordion toggle.
        self.assertTrue(sidebar.is_category_expanded("Tone & Contrast"))
        sidebar.toggle_category("Tone & Contrast")
        self.assertFalse(sidebar.is_category_expanded("Tone & Contrast"))
        self.assertEqual(sidebar._sections["Tone & Contrast"].body.winfo_manager(), "")

        # Live search expands matching category and filters tools.
        sidebar.set_search_query("clahe")
        self.assertEqual(sidebar.visible_tool_ids(), ("clahe",))
        self.assertEqual(str(sidebar.clear_button.cget("state")), "normal")
        self.assertTrue(sidebar.is_category_expanded("Tone & Contrast"))

        # Domain-name search works too.
        sidebar.set_search_query("biometrics")
        self.assertEqual(
            set(sidebar.visible_tool_ids()),
            {"face_detection", "eigenfaces", "face_recognition"},
        )

        # Clearing search restores all 37 tools and previous manual collapse state.
        sidebar.clear_search()
        self.assertEqual(len(sidebar.visible_tool_ids()), 37)
        self.assertEqual(str(sidebar.clear_button.cget("state")), "disabled")
        self.assertFalse(sidebar.is_category_expanded("Tone & Contrast"))

    def test_inspector_results_passport_export_history_and_evidence(self) -> None:
        apply_theme(self.root)
        jumps: list[int] = []
        opened_passports: list[tuple[str, dict]] = []

        inspector = Inspector(
            self.root,
            on_history_jump=jumps.append,
            on_view_passport=lambda name, data: opened_passports.append((name, data)),
        )
        inspector.pack(fill="both", expand=True)
        self.root.update_idletasks()

        rich = ToolResult(
            message="Classified.",
            output_kind="analysis",
            highlights={"Class": "airplane", "Confidence": "91.5%"},
            scores={"dog": 0.085, "airplane": 0.915},
            details={"Model": "VGG-BN", "Top class": "airplane"},
            passport={"model_name": "cifar10_vgg", "task": "classification"},
            passport_name="cifar10_vgg_passport.json",
        )
        inspector.show_result(rich, tool_title="CNN Classifier")
        self.root.update_idletasks()

        self.assertEqual(inspector.passport_button.winfo_manager(), "pack")
        self.assertEqual(inspector.highlights_frame.winfo_manager(), "pack")
        self.assertEqual(inspector.scores_frame.winfo_manager(), "pack")

        # Verify passport button triggers callback.
        inspector.passport_button.invoke()
        self.assertEqual(len(opened_passports), 1)
        self.assertEqual(opened_passports[0][0], "cifar10_vgg_passport.json")

        # Verify Treeview selection copy and JSON export.
        children = inspector.results_tree.get_children()
        self.assertEqual(len(children), 2)
        inspector.results_tree.selection_set(children[0])
        self.assertEqual(inspector.copy_selected_value(), "VGG-BN")
        self.assertEqual(inspector.copy_selected_pair(), "Model: VGG-BN")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "results.json"
            written = inspector.export_results_json(out_json)
            self.assertEqual(written, out_json)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["details"]["Model"], "VGG-BN")
            self.assertEqual(list(parsed["scores"].keys()), ["airplane", "dog"])

        # Result without passport hides passport button.
        inspector.show_result(ToolResult(message="Plain", details={"Width": "10 px"}), tool_title="Info")
        self.assertEqual(inspector.passport_button.winfo_manager(), "")

        # Document History + Evidence Info tabs.
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "evidence.png"
            Image.new("RGB", (32, 16), (255, 0, 0)).save(img_path)
            doc = ImageDocument()
            doc.load(img_path)
            doc.apply(Image.new("L", (16, 8), 128), label="Grayscale")

            inspector.update_document(doc)
            self.assertEqual(inspector.evidence_vars["filename"].get(), "evidence.png")
            self.assertEqual(inspector.evidence_vars["full_path"].get(), str(img_path))
            self.assertEqual(inspector.evidence_vars["original_size"].get(), "32 × 16 px")
            self.assertEqual(inspector.evidence_vars["current_size"].get(), "16 × 8 px")
            self.assertIn("L", inspector.evidence_vars["color_mode"].get())
            self.assertIn("Modified", inspector.evidence_vars["modified"].get())
            self.assertEqual(len(inspector._history_entries), 2)
            self.assertTrue(inspector._history_entries[1][2])
            # Clicking the first history entry triggers on_history_jump(0).
            inspector.select_tab("history")
            self.root.update_idletasks()
            inspector._history_widgets[0].event_generate("<Button-1>", x=4, y=4)
            self.root.update_idletasks()
            self.assertEqual(jumps, [0])

    def test_main_window_shell_workflow_and_hover_does_not_overwrite_status(self) -> None:
        legacy_tool = _LegacyTransformTool()
        overlay_tool = _OverlayTool()
        artifact_tool = _ArtifactTool()
        image_artifact_tool = _ImageArtifactKindTool()
        registry = ToolRegistry([legacy_tool, overlay_tool, artifact_tool, image_artifact_tool])

        window = MainWindow(self.root, registry)
        self.root.update_idletasks()

        # Theme, geometry, minsize.
        self.assertEqual(self.root.cget("background"), COLORS["bg_canvas"])
        self.assertEqual(self.root.minsize(), (920, 600))

        # Initial button & menu disabled states.
        self.assertEqual(str(window.save_button.cget("state")), "disabled")
        self.assertEqual(str(window.undo_button.cget("state")), "disabled")
        self.assertEqual(str(window.redo_button.cget("state")), "disabled")
        self.assertEqual(str(window.reset_button.cget("state")), "disabled")
        self.assertEqual(window.file_menu.entrycget("Save Result…", "state"), "disabled")
        self.assertEqual(window.edit_menu.entrycget("Undo", "state"), "disabled")

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "sample.png"
            out = Path(tmpdir) / "saved.png"
            Image.new("RGB", (24, 18), (200, 30, 30)).save(src)

            self.assertTrue(window.open_image(src))
            self.assertEqual(str(window.save_button.cget("state")), "normal")
            self.assertEqual(str(window.undo_button.cget("state")), "disabled")
            self.assertEqual(window.file_menu.entrycget("Save Result…", "state"), "normal")

            # Hovering sidebar tool rows must NOT overwrite status bar on <Leave>.
            window.status.set("Custom persistent status")
            row_widgets = window.sidebar._tool_rows[legacy_tool.tool_id]
            row_widgets.row.event_generate("<Enter>")
            row_widgets.row.event_generate("<Leave>")
            self.root.update_idletasks()
            self.assertEqual(window.status.get(), "Custom persistent status")

            # Legacy transform tool mutates document and updates title & history.
            window.run_tool(legacy_tool)
            self.assertTrue(window.document.is_modified)
            self.assertIn("*", self.root.title())
            self.assertEqual(str(window.undo_button.cget("state")), "normal")
            self.assertEqual(str(window.reset_button.cget("state")), "normal")
            self.assertEqual(window.edit_menu.entrycget("Undo", "state"), "normal")
            self.assertEqual(window.document.current.getpixel((0, 0)), (10, 200, 30))

            # Overlay tool attaches legend and inspector passport.
            window.run_tool(overlay_tool)
            self.assertEqual(len(window.image_view._legend), 2)
            self.assertEqual(window.inspector.passport_button.winfo_manager(), "pack")

            # Artifact tool routes to Analysis Output with badge + tab switch without mutating document.
            before_pixel = window.document.current.getpixel((0, 0))
            window.run_tool(artifact_tool)
            self.assertEqual(window.document.current.getpixel((0, 0)), before_pixel)
            self.assertEqual(
                window.viewport_notebook.tab(window.analysis_view, "text"),
                "Analysis Output (1)",
            )
            self.assertEqual(
                window.viewport_notebook.select(),
                str(window.analysis_view),
            )

            # Promoting artifact applies it to working image and switches back.
            window.analysis_view.promote_button.invoke()
            self.assertEqual(window.document.current.getpixel((0, 0)), (240, 180, 20))
            self.assertEqual(
                window.viewport_notebook.select(),
                str(window.image_view),
            )

            # output_kind="artifact" with image only (empty artifacts tuple) stays non-destructive.
            window.run_tool(image_artifact_tool)
            self.assertEqual(window.document.current.getpixel((0, 0)), (240, 180, 20))
            self.assertEqual(window.viewport_notebook.select(), str(window.analysis_view))

            # History jump, undo, redo, reset, save.
            window.jump_to_history(0)
            self.assertEqual(window.document.current.getpixel((0, 0)), (200, 30, 30))
            self.assertEqual(str(window.redo_button.cget("state")), "normal")
            window.redo()
            self.assertEqual(window.document.current.getpixel((0, 0)), (10, 200, 30))
            window.reset()
            self.assertFalse(window.document.is_modified)
            window.undo()
            self.assertTrue(window.document.is_modified)
            self.assertTrue(window.save_image(out))
            self.assertTrue(out.is_file())
            self.assertFalse(window.document.is_modified)

        # About dialog opens and closes cleanly.
        about = window.show_about()
        self.assertIsInstance(about, tk.Toplevel)
        self.assertTrue(about.winfo_exists())
        about.destroy()

    def test_main_window_async_execution_cancel_and_error_handling(self) -> None:
        async_ok = _AsyncTool(tool_id="test_async_ok", cancel=False, fail=False)
        async_cancel = _AsyncTool(tool_id="test_async_cancel", cancel=True)
        async_fail = _AsyncTool(tool_id="test_async_fail", fail=True)
        async_default = _DefaultCollectAsyncTool()
        sync_fail = _FailingSyncTool()

        registry = ToolRegistry([async_ok, async_cancel, async_fail, async_default, sync_fail])
        window = MainWindow(self.root, registry)
        self.root.update_idletasks()

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "sample.png"
            Image.new("RGB", (16, 16), (40, 80, 120)).save(src)
            self.assertTrue(window.open_image(src))

            # 1. Cancelled async tool never runs execute().
            window.run_tool(async_cancel)
            self.assertFalse(async_cancel.execute_called)
            self.assertIn("Cancelled", window.status.get())

            # 2. Async tool with default collect_params() executes instead of cancelling.
            window.run_tool(async_default)
            finished = self._pump_until(lambda: not window._is_busy and not window.task_runner.is_busy)
            self.assertTrue(finished)
            self.assertTrue(async_default.executed)
            self.assertEqual(window.status.get(), "No-dialog async finished.")

            # 3. Successful async tool runs collect_params on UI thread, execute on worker thread.
            ui_tid = threading.get_ident()
            window.run_tool(async_ok)
            finished = self._pump_until(lambda: not window._is_busy and not window.task_runner.is_busy)
            self.assertTrue(finished)
            self.assertTrue(async_ok.execute_called)
            self.assertEqual(async_ok.collect_thread_id, ui_tid)
            self.assertNotEqual(async_ok.execute_thread_id, ui_tid)
            self.assertIsInstance(async_ok.received_snapshot, DocumentSnapshot)
            self.assertEqual(window.inspector.passport_button.winfo_manager(), "pack")
            self.assertEqual(window.status.get(), "Classified top 3 classes.")
            self.assertEqual(window.progress_bar.winfo_manager(), "")

            # 3. Async tool failure surfaces error dialog and clears busy state.
            with patch("forensics_app.ui.main_window.messagebox.showerror") as mock_err:
                window.run_tool(async_fail)
                finished = self._pump_until(lambda: not window._is_busy and not window.task_runner.is_busy)
                self.assertTrue(finished)
                mock_err.assert_called_once()
                self.assertIn("Error", window.status.get())

            # 4. Sync tool failure surfaces error dialog and clears busy state.
            with patch("forensics_app.ui.main_window.messagebox.showerror") as mock_err:
                window.run_tool(sync_fail)
                self.assertFalse(window._is_busy)
                mock_err.assert_called_once()
                self.assertIn("Error", window.status.get())

    def test_unsaved_changes_confirmation_on_open_and_close(self) -> None:
        legacy_tool = _LegacyTransformTool()
        window = MainWindow(self.root, ToolRegistry([legacy_tool]))
        self.root.update_idletasks()

        with tempfile.TemporaryDirectory() as tmpdir:
            img1 = Path(tmpdir) / "first.png"
            img2 = Path(tmpdir) / "second.png"
            Image.new("RGB", (12, 12), (255, 0, 0)).save(img1)
            Image.new("RGB", (12, 12), (0, 0, 255)).save(img2)

            self.assertTrue(window.open_image(img1))
            window.run_tool(legacy_tool)
            self.assertTrue(window.document.is_modified)

            # Cancel on open_image keeps first image.
            with patch("forensics_app.ui.main_window.messagebox.askyesnocancel", return_value=None):
                self.assertFalse(window.open_image(img2))
            self.assertEqual(window.document.path, img1)

            # Cancel on close keeps window alive.
            with patch("forensics_app.ui.main_window.messagebox.askyesnocancel", return_value=None):
                window.on_close()
            self.assertTrue(self.root.winfo_exists())

            # Discard (False) on open_image loads second image.
            with patch("forensics_app.ui.main_window.messagebox.askyesnocancel", return_value=False):
                self.assertTrue(window.open_image(img2))
            self.assertEqual(window.document.path, img2)
            self.assertFalse(window.document.is_modified)

            # Unmodified close destroys window without prompting.
            with patch("forensics_app.ui.main_window.messagebox.askyesnocancel") as mock_ask:
                window.on_close()
                mock_ask.assert_not_called()
            self.assertFalse(window._root_alive())

    def test_unsaved_changes_save_before_close(self) -> None:
        legacy_tool = _LegacyTransformTool()
        window = MainWindow(self.root, ToolRegistry([legacy_tool]))
        self.root.update_idletasks()

        with tempfile.TemporaryDirectory() as tmpdir:
            img1 = Path(tmpdir) / "first.png"
            saved = Path(tmpdir) / "saved_on_close.png"
            Image.new("RGB", (12, 12), (255, 0, 0)).save(img1)

            self.assertTrue(window.open_image(img1))
            window.run_tool(legacy_tool)
            self.assertTrue(window.document.is_modified)

            with (
                patch("forensics_app.ui.main_window.messagebox.askyesnocancel", return_value=True),
                patch("forensics_app.ui.main_window.filedialog.asksaveasfilename", return_value=str(saved)),
            ):
                window.on_close()

            self.assertTrue(saved.is_file())
            self.assertFalse(window._root_alive())


if __name__ == "__main__":
    unittest.main()
