"""Headless-safe unit tests for the WP2 Precision Forensic Darkroom UI foundation."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog, validate_field_values
from forensics_app.ui.passport_viewer import (
    PassportViewer,
    extract_passport_summary,
    extract_training_curves,
    show_passport_window,
)
from forensics_app.ui.task_runner import TaskRunner
from forensics_app.ui.theme import COLORS, apply_theme, get_fonts, style_matplotlib_figure
from forensics_app.ui.tooltips import HoverTooltip, attach_tooltip

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class _FakeRoot:
    """Headless stand-in for tk.Tk that records ``after(delay, fn)`` callbacks."""

    def __init__(self, *, fail_after: bool = False) -> None:
        self.fail_after = fail_after
        self.callbacks: queue.Queue = queue.Queue()
        self.after_delays: list[int] = []
        self.after_thread_ids: list[int] = []

    def after(self, delay_ms: int, callback) -> str:
        self.after_thread_ids.append(threading.get_ident())
        if self.fail_after:
            raise tk.TclError("application has been destroyed")
        self.after_delays.append(delay_ms)
        self.callbacks.put(callback)
        return f"after-{len(self.after_delays)}"

    def drain(self, timeout: float = 2.0, stop_when=None) -> int:
        executed = 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                cb = self.callbacks.get(timeout=0.02)
            except queue.Empty:
                if stop_when is not None and stop_when():
                    break
                continue
            cb()
            executed += 1
            if stop_when is not None and stop_when():
                break
        return executed


class ThemeTests(unittest.TestCase):
    def test_colors_exact_contract(self) -> None:
        expected = {
            "bg_canvas": "#171717",
            "bg_surface": "#202020",
            "bg_elevated": "#2A2A2A",
            "bg_hover": "#383838",
            "border_subtle": "#414141",
            "text_primary": "#E7E7E7",
            "text_secondary": "#B0B0B0",
            "text_muted": "#777777",
            "accent_primary": "#6F6F6F",
            "accent_hover": "#5A5A5A",
            "success": "#22C55E",
            "warning": "#F59E0B",
            "danger": "#EF4444",
            "info": "#B8B8B8",
        }
        self.assertEqual(COLORS, expected)

    def test_get_fonts_headless_and_platform_specific(self) -> None:
        expected_keys = {"title", "section", "body", "body_bold", "caption", "mono", "kpi"}
        platform_expectations = {
            "darwin": ("SF Pro Text", "SF Mono"),
            "win32": ("Segoe UI", "Consolas"),
            "linux": ("DejaVu Sans", "DejaVu Sans Mono"),
        }
        for platform_name, (sans, mono) in platform_expectations.items():
            with self.subTest(platform=platform_name), patch(
                "forensics_app.ui.theme.sys.platform", platform_name
            ):
                fonts = get_fonts(None)
                self.assertEqual(set(fonts.keys()), expected_keys)
                self.assertEqual(fonts["body"][0], sans)
                self.assertEqual(fonts["mono"][0], mono)
                for spec in fonts.values():
                    self.assertIn(len(spec), (2, 3))
                    self.assertIsInstance(spec[0], str)
                    self.assertIsInstance(spec[1], int)

    def test_style_matplotlib_figure_applies_darkroom_tokens(self) -> None:
        fig = Figure(figsize=(5, 3))
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        ax1.plot([1, 2, 3], [0.2, 0.5, 0.8], label="Train")
        ax1.set_title("Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Acc")
        ax1.legend()
        ax1.grid(True)
        ax2.plot([1, 2, 3], [1.2, 0.7, 0.4])

        style_matplotlib_figure(fig)

        self.assertEqual(to_hex(fig.patch.get_facecolor()).upper(), COLORS["bg_canvas"])
        for ax in (ax1, ax2):
            self.assertEqual(to_hex(ax.get_facecolor()).upper(), COLORS["bg_surface"])
            self.assertEqual(to_hex(ax.title.get_color()).upper(), COLORS["text_primary"])
            self.assertEqual(to_hex(ax.xaxis.label.get_color()).upper(), COLORS["text_primary"])
            self.assertEqual(to_hex(ax.yaxis.label.get_color()).upper(), COLORS["text_primary"])
            for spine in ax.spines.values():
                self.assertEqual(to_hex(spine.get_edgecolor()).upper(), COLORS["border_subtle"])
        legend = ax1.get_legend()
        self.assertIsNotNone(legend)
        self.assertEqual(to_hex(legend.get_frame().get_facecolor()).upper(), COLORS["bg_elevated"])


class FieldValidationTests(unittest.TestCase):
    def test_int_and_float_bounds_and_non_finite_rejection(self) -> None:
        fields = [
            FieldSpec(name="k", label="Kernel size", kind="int", min_val=1, max_val=9),
            FieldSpec(
                name="alpha",
                label="Alpha",
                kind="float",
                min_val=0.0,
                max_val=1.0,
                exclusive_min=True,
                exclusive_max=False,
            ),
        ]
        parsed, err = validate_field_values(fields, {"k": "3", "alpha": "0.5"})
        self.assertIsNone(err)
        self.assertEqual(parsed, {"k": 3, "alpha": 0.5})

        # Exclusive min rejects boundary 0.0
        parsed, err = validate_field_values(fields, {"k": "3", "alpha": "0.0"})
        self.assertIsNone(parsed)
        self.assertIn("greater than", err)

        # Inclusive max accepts boundary 1.0
        parsed, err = validate_field_values(fields, {"k": "9", "alpha": "1.0"})
        self.assertIsNone(err)
        self.assertEqual(parsed, {"k": 9, "alpha": 1.0})

        # Non-finite floats and non-integer strings rejected
        for bad_alpha in ("nan", "inf", "-inf", "abc", True):
            parsed, err = validate_field_values(fields, {"k": "3", "alpha": bad_alpha})
            self.assertIsNone(parsed)
            self.assertIsNotNone(err)

        for bad_k in ("3.5", "0", "10", "", False):
            parsed, err = validate_field_values(fields, {"k": bad_k, "alpha": "0.5"})
            self.assertIsNone(parsed)
            self.assertIsNotNone(err)

    def test_choice_bool_str_multiline_and_optional_fields(self) -> None:
        fields = [
            FieldSpec(name="method", label="Method", kind="choice", choices=("FAST", "Harris")),
            FieldSpec(
                name="custom_choice",
                label="Preset",
                kind="choice",
                choices=("A", "B"),
                readonly=False,
            ),
            FieldSpec(name="prompts", label="Prompts", kind="multiline"),
            FieldSpec(name="note", label="Note", kind="str", required=False),
            FieldSpec(name="enabled", label="Enable overlay", kind="bool", default=False),
        ]
        parsed, err = validate_field_values(
            fields,
            {
                "method": "Harris",
                "custom_choice": "CustomValue",
                "prompts": "line 1\nline 2",
                "note": "   ",
                "enabled": "true",
            },
        )
        self.assertIsNone(err)
        self.assertEqual(
            parsed,
            {
                "method": "Harris",
                "custom_choice": "CustomValue",
                "prompts": "line 1\nline 2",
                "note": "",
                "enabled": True,
            },
        )

        # Readonly choice rejects unknown option
        parsed, err = validate_field_values(
            fields,
            {"method": "SIFT", "custom_choice": "A", "prompts": "ok", "note": "", "enabled": False},
        )
        self.assertIsNone(parsed)
        self.assertIn("Method", err)

    def test_file_and_folder_must_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "sample.png"
            file_path.write_bytes(b"png")

            fields = [
                FieldSpec(name="img", label="Image", kind="file", must_exist=True),
                FieldSpec(name="out", label="Folder", kind="folder", must_exist=True),
                FieldSpec(
                    name="optional_mask",
                    label="Mask",
                    kind="file",
                    required=False,
                    must_exist=True,
                ),
            ]
            parsed, err = validate_field_values(
                fields,
                {"img": str(file_path), "out": tmpdir, "optional_mask": ""},
            )
            self.assertIsNone(err)
            self.assertEqual(parsed["img"], str(file_path))
            self.assertEqual(parsed["out"], tmpdir)
            self.assertEqual(parsed["optional_mask"], "")

            # Missing file rejected
            parsed, err = validate_field_values(
                fields,
                {"img": str(Path(tmpdir) / "missing.png"), "out": tmpdir},
            )
            self.assertIsNone(parsed)
            self.assertIn("file not found", err)

            # File passed where folder expected is rejected
            parsed, err = validate_field_values(
                fields,
                {"img": str(file_path), "out": str(file_path)},
            )
            self.assertIsNone(parsed)
            self.assertIn("folder not found", err)

    def test_enabled_when_and_cross_field_validator(self) -> None:
        fields = [
            FieldSpec(
                name="output",
                label="Output",
                kind="choice",
                choices=("Corners", "Response map"),
            ),
            FieldSpec(
                name="threshold",
                label="Threshold",
                kind="float",
                min_val=0.0,
                max_val=1.0,
                enabled_when=lambda values: values.get("output") == "Corners",
            ),
            FieldSpec(
                name="low",
                label="Low",
                kind="int",
                min_val=0,
            ),
            FieldSpec(
                name="high",
                label="High",
                kind="int",
                min_val=0,
                validator=lambda v: "High must exceed Low." if v["high"] <= v["low"] else None,
            ),
        ]

        # Disabled threshold ignores invalid input and yields None
        parsed, err = validate_field_values(
            fields,
            {"output": "Response map", "threshold": "not-a-number", "low": "10", "high": "20"},
        )
        self.assertIsNone(err)
        self.assertEqual(
            parsed,
            {"output": "Response map", "threshold": None, "low": 10, "high": 20},
        )

        # Cross-field validator catches low >= high
        parsed, err = validate_field_values(
            fields,
            {"output": "Corners", "threshold": "0.2", "low": "50", "high": "40"},
        )
        self.assertIsNone(parsed)
        self.assertEqual(err, "High must exceed Low.")


class TaskRunnerTests(unittest.TestCase):
    def test_runs_on_background_thread_and_marshals_callbacks_without_cross_thread_after(self) -> None:
        root = _FakeRoot()
        runner = TaskRunner(root)
        main_thread_id = threading.get_ident()
        worker_thread_ids: list[int] = []
        progress_events: list[tuple[str, float | None]] = []
        results: list[object] = []
        done = threading.Event()
        gate = threading.Event()

        def task(report_progress):
            worker_thread_ids.append(threading.get_ident())
            report_progress("Indeterminate")
            report_progress("Underflow", -0.25)
            report_progress("Halfway", 0.5)
            report_progress("Overflow", 1.75)
            report_progress("Non-finite", float("nan"))
            gate.wait(timeout=2.0)
            return {"count": 42}

        started = runner.run(
            task,
            on_progress=lambda msg, frac: progress_events.append((msg, frac)),
            on_success=lambda res: (results.append(res), done.set()),
            initial_message="Starting...",
        )
        self.assertTrue(started)
        self.assertTrue(runner.is_busy)

        # Second call rejected while busy
        self.assertFalse(runner.run(lambda _p: "second"))

        gate.set()
        root.drain(stop_when=done.is_set)

        self.assertTrue(done.is_set())
        self.assertFalse(runner.is_busy)
        self.assertEqual(len(worker_thread_ids), 1)
        self.assertNotEqual(worker_thread_ids[0], main_thread_id)
        self.assertEqual(
            progress_events,
            [
                ("Starting...", None),
                ("Indeterminate", None),
                ("Underflow", 0.0),
                ("Halfway", 0.5),
                ("Overflow", 1.0),
                ("Non-finite", None),
            ],
        )
        self.assertEqual(results, [{"count": 42}])
        self.assertGreaterEqual(len(root.after_delays), 1)
        self.assertEqual(root.after_delays[0], 0)
        # root.after must NEVER be called off the main thread
        self.assertTrue(all(tid == main_thread_id for tid in root.after_thread_ids))
        self.assertNotIn(worker_thread_ids[0], root.after_thread_ids)

    def test_error_resets_busy_and_invokes_on_error(self) -> None:
        root = _FakeRoot()
        runner = TaskRunner(root)
        errors: list[Exception] = []
        done = threading.Event()

        def failing_task(_report):
            raise RuntimeError("boom")

        self.assertTrue(
            runner.run(
                failing_task,
                on_error=lambda exc: (errors.append(exc), done.set()),
            )
        )
        root.drain(stop_when=done.is_set)

        self.assertTrue(done.is_set())
        self.assertFalse(runner.is_busy)
        self.assertEqual(len(errors), 1)
        self.assertEqual(str(errors[0]), "boom")

        # Subsequent run works cleanly after failure
        done2 = threading.Event()
        self.assertTrue(runner.run(lambda _p: 7, on_success=lambda _r: done2.set()))
        root.drain(stop_when=done2.is_set)
        self.assertTrue(done2.is_set())
        self.assertFalse(runner.is_busy)

    def test_destroyed_root_before_and_during_run_resets_busy(self) -> None:
        dead_root = _FakeRoot(fail_after=True)
        runner = TaskRunner(dead_root)
        self.assertFalse(runner.run(lambda _p: 1))
        self.assertFalse(runner.is_busy)

        # Root destroyed mid-task resets is_busy on next poll without error
        live_root = _FakeRoot()
        runner2 = TaskRunner(live_root)
        gate = threading.Event()
        started = runner2.run(lambda _p: gate.wait(timeout=2.0))
        self.assertTrue(started)
        self.assertTrue(runner2.is_busy)

        live_root.fail_after = True
        live_root.drain(timeout=0.5, stop_when=lambda: not runner2.is_busy)
        gate.set()
        self.assertFalse(runner2.is_busy)


class PassportExtractionTests(unittest.TestCase):
    def _load_passport(self, filename: str) -> dict:
        path = MODELS_DIR / filename
        self.assertTrue(path.is_file(), f"Missing model passport: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_vgg_passport_summary_and_curves(self) -> None:
        passport = self._load_passport("cifar10_vgg_bn_gap_v1_passport.json")
        summary = extract_passport_summary(passport)
        curves = extract_training_curves(passport)

        self.assertIn("VGG", summary["Model"])
        self.assertEqual(summary["Architecture"], "cifar10_vgg_bn_gap_v1")
        self.assertEqual(summary["Input"], "32 × 32 RGB")
        self.assertEqual(summary["Epochs"], "82 / 120")
        self.assertEqual(summary["Best val accuracy"], "88.24%")
        self.assertEqual(summary["Test accuracy"], "87.45%")
        self.assertEqual(len(curves["accuracy"]), 82)
        self.assertEqual(len(curves["val_accuracy"]), 82)
        self.assertEqual(len(curves["loss"]), 82)
        self.assertEqual(len(curves["val_loss"]), 82)

    def test_inceptionv3_two_phase_curves_combined(self) -> None:
        passport = self._load_passport("cifar10_inceptionv3_transfer_v1_passport.json")
        summary = extract_passport_summary(passport)
        curves = extract_training_curves(passport)

        self.assertEqual(summary["Backbone"], "InceptionV3")
        self.assertEqual(summary["Input"], "299 × 299 RGB")
        self.assertEqual(summary["Epochs"], "1 head + 1 fine-tune")
        self.assertEqual(summary["Test accuracy"], "75.20%")
        self.assertEqual(summary["Best val accuracy"], "81.50%")
        self.assertEqual(len(curves["accuracy"]), 2)
        self.assertEqual(len(curves["val_accuracy"]), 2)
        self.assertEqual(len(curves["loss"]), 2)
        self.assertEqual(len(curves["val_loss"]), 2)
        self.assertAlmostEqual(curves["val_accuracy"][0], 0.69, places=2)
        self.assertAlmostEqual(curves["val_accuracy"][1], 0.815, places=3)

    def test_yolo_passport_summary_and_no_curves(self) -> None:
        passport = self._load_passport("blood_cells_yolo11n_passport.json")
        summary = extract_passport_summary(passport)
        curves = extract_training_curves(passport)

        self.assertEqual(summary["Task"], "detection")
        self.assertEqual(summary["Architecture"], "yolo11n")
        self.assertEqual(summary["Input"], "640 × 640 RGB")
        self.assertEqual(summary["Classes"], "3 (PC, RBC, WBC)")
        self.assertEqual(summary["Epochs"], "50")
        self.assertEqual(curves, {})

    def test_unet_passport_summary_and_no_curves(self) -> None:
        passport = self._load_passport("unet_tray_traced_passport.json")
        summary = extract_passport_summary(passport)
        curves = extract_training_curves(passport)

        self.assertEqual(summary["Task"], "segmentation")
        self.assertEqual(summary["Input"], "128 × 208 RGB")
        self.assertEqual(summary["Preprocessing"], "RGB / 255")
        self.assertEqual(summary["Val Dice"], "0.959")
        self.assertEqual(summary["Test Dice"], "0.926 ± 0.059")
        self.assertEqual(summary["Threshold"], "0.5")
        self.assertEqual(curves, {})

    def test_empty_passport_is_safe(self) -> None:
        self.assertEqual(extract_passport_summary({}), {})
        self.assertEqual(extract_training_curves({}), {})


class TkWidgetsTests(unittest.TestCase):
    """Real Tk widget tests; automatically skipped when no display is available."""

    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()

    def tearDown(self) -> None:
        if getattr(self, "root", None) is not None:
            try:
                self.root.destroy()
            except tk.TclError:
                pass

    def test_apply_theme_registers_all_required_styles(self) -> None:
        info = apply_theme(self.root)
        self.assertEqual(self.root.cget("background"), COLORS["bg_canvas"])
        style = info["style"]
        if "clam" in style.theme_names():
            self.assertEqual(style.theme_use(), "clam")

        required_styles = [
            "App.TFrame",
            "Surface.TFrame",
            "Elevated.TFrame",
            "Card.TFrame",
            "Toolbar.TFrame",
            "Primary.TButton",
            "Secondary.TButton",
            "Ghost.TButton",
            "Tool.TButton",
            "Category.TButton",
            "Title.TLabel",
            "Section.TLabel",
            "Body.TLabel",
            "Muted.TLabel",
            "Caption.TLabel",
            "Mono.TLabel",
            "Kpi.TLabel",
            "Error.TLabel",
            "Dark.TEntry",
            "Dark.TCombobox",
            "Dark.TSpinbox",
            "Dark.TCheckbutton",
            "Dark.TRadiobutton",
            "Dark.Treeview",
            "Dark.Treeview.Heading",
            "Dark.TNotebook",
            "Dark.TNotebook.Tab",
            "Dark.TPanedwindow",
            "Dark.Vertical.TScrollbar",
            "Dark.Horizontal.TScrollbar",
            "Dark.Horizontal.TProgressbar",
            "Dark.TSeparator",
        ]
        for style_name in required_styles:
            with self.subTest(style=style_name):
                self.assertTrue(style.configure(style_name))

    def test_tooltip_show_hide_and_safe_destroy(self) -> None:
        apply_theme(self.root)
        btn = ttk.Button(self.root, text="Inspect")
        btn.pack()
        tip = attach_tooltip(btn, "Run forensic inspection", delay_ms=15)
        self.assertIsInstance(tip, HoverTooltip)

        tip.show()
        self.assertIsNotNone(tip._tip_window)
        tip.hide()
        self.assertIsNone(tip._tip_window)

        # Schedule tooltip then immediately destroy widget — must not raise.
        tip._on_enter()
        btn.destroy()
        self.root.update()
        tip.show()
        self.assertIsNone(tip._tip_window)

    def test_tool_form_dialog_validation_conditional_return_and_extra_buttons(self) -> None:
        extra_calls: list[dict] = []
        fields = [
            FieldSpec(name="mode", label="Mode", kind="choice", default="A", choices=("A", "B")),
            FieldSpec(
                name="sigma",
                label="Sigma",
                kind="float",
                default="1.5",
                min_val=0.1,
                enabled_when=lambda v: v.get("mode") == "A",
            ),
            FieldSpec(name="prompts", label="Prompts", kind="multiline", default="cat\ndog"),
            FieldSpec(name="flag", label="Overlay", kind="bool", default=True),
        ]
        dlg = ToolFormDialog(
            self.root,
            "Test Form",
            fields,
            extra_buttons=[("Inspect", lambda vals: extra_calls.append(vals))],
            modal=False,
        )
        self.root.update()

        # Conditional disabling when switching mode to B
        dlg._vars["mode"].set("B")
        self.root.update()
        sigma_entry = dlg._field_controls["sigma"][0]
        self.assertEqual(str(sigma_entry.cget("state")), "disabled")

        # Extra button receives live raw values
        dlg._run_extra_action(lambda vals: extra_calls.append(vals))
        self.assertEqual(len(extra_calls), 1)
        self.assertEqual(extra_calls[0]["mode"], "B")

        # Inline error banner on invalid float (switch back to A)
        dlg._vars["mode"].set("A")
        dlg._vars["sigma"].set("-5")
        dlg._on_submit()
        self.assertTrue(dlg.winfo_exists())
        self.assertIsNone(dlg.result)
        self.assertIn("Sigma", dlg._error_var.get())

        # <Return> inside multiline tk.Text must NOT submit
        text_widget = dlg._text_widgets["prompts"]
        dlg._vars["sigma"].set("2.0")
        with patch.object(dlg, "focus_get", return_value=text_widget):
            ret = dlg._on_return()
            self.assertIsNone(ret)
            self.assertTrue(dlg.winfo_exists())
            self.assertIsNone(dlg.result)

        # Force submit (<Control-Return> / <Command-Return>) DOES submit
        ret = dlg._on_force_submit()
        self.assertEqual(ret, "break")
        self.assertEqual(
            dlg.result,
            {"mode": "A", "sigma": 2.0, "prompts": "cat\ndog", "flag": True},
        )

    def test_passport_viewer_and_non_blocking_window(self) -> None:
        apply_theme(self.root)
        vgg_passport = json.loads(
            (MODELS_DIR / "cifar10_vgg_bn_gap_v1_passport.json").read_text(encoding="utf-8")
        )
        yolo_passport = json.loads(
            (MODELS_DIR / "blood_cells_yolo11n_passport.json").read_text(encoding="utf-8")
        )

        # VGG has Overview + Training Curves + Raw JSON
        win = show_passport_window(self.root, "cifar10_vgg_bn_gap_v1_passport.json", vgg_passport)
        self.root.update()
        self.assertIsInstance(win, tk.Toplevel)
        self.assertTrue(win.winfo_exists())
        viewers = [child for child in win.winfo_children() if isinstance(child, PassportViewer)]
        self.assertEqual(len(viewers), 1)
        tab_titles = [viewers[0].notebook.tab(tab_id, "text") for tab_id in viewers[0].notebook.tabs()]
        self.assertEqual(tab_titles, ["Overview", "Training Curves", "Raw JSON"])
        self.assertIsNotNone(viewers[0].figure)
        win.destroy()

        # YOLO has Overview + Raw JSON only
        yolo_viewer = PassportViewer(self.root, yolo_passport, passport_name="blood_cells_yolo11n_passport.json")
        yolo_tabs = [yolo_viewer.notebook.tab(tab_id, "text") for tab_id in yolo_viewer.notebook.tabs()]
        self.assertEqual(yolo_tabs, ["Overview", "Raw JSON"])
        self.assertIsNone(yolo_viewer.figure)
        yolo_viewer.destroy()

        # InceptionV3 renders two-phase combined training curves cleanly
        inc_passport = json.loads(
            (MODELS_DIR / "cifar10_inceptionv3_transfer_v1_passport.json").read_text(encoding="utf-8")
        )
        inc_viewer = PassportViewer(self.root, inc_passport, passport_name="inception.json")
        inc_tabs = [inc_viewer.notebook.tab(tab_id, "text") for tab_id in inc_viewer.notebook.tabs()]
        self.assertEqual(inc_tabs, ["Overview", "Training Curves", "Raw JSON"])
        self.assertIsNotNone(inc_viewer.figure)
        self.assertEqual(len(inc_viewer.figure.get_axes()), 2)
        inc_viewer.destroy()

    def test_dialog_escape_cancels_and_file_folder_fields_build(self) -> None:
        fields = [
            FieldSpec(name="src", label="Source file", kind="file", required=False, hint="Optional image"),
            FieldSpec(name="dst", label="Output folder", kind="folder", required=False),
        ]
        dlg = ToolFormDialog(self.root, "Paths", fields, description="Pick paths", modal=False)
        self.root.update()
        self.assertEqual(len(dlg._field_controls["src"]), 2)
        self.assertEqual(len(dlg._field_controls["dst"]), 2)
        dlg._on_cancel()
        self.assertIsNone(dlg.result)
        self.assertFalse(dlg.winfo_exists())

    def test_task_runner_with_real_tk_root(self) -> None:
        runner = TaskRunner(self.root)
        progress: list[tuple[str, float | None]] = []
        done: list[int] = []
        main_tid = threading.get_ident()
        callback_tids: list[int] = []

        def work(report):
            report("Running", 0.5)
            return 99

        def on_progress(msg, frac):
            callback_tids.append(threading.get_ident())
            progress.append((msg, frac))

        def on_done(val):
            callback_tids.append(threading.get_ident())
            done.append(val)

        self.assertTrue(runner.run(work, on_progress=on_progress, on_success=on_done))
        deadline = time.monotonic() + 3.0
        while not done and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)

        self.assertEqual(done, [99])
        self.assertTrue(all(tid == main_tid for tid in callback_tids))
        self.assertIn(("Working...", None), progress)
        self.assertIn(("Running", 0.5), progress)
        self.assertFalse(runner.is_busy)


if __name__ == "__main__":
    unittest.main()
