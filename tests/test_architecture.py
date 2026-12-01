"""Cross-package architectural invariants and integration tests.

These tests guard the contracts that keep ForensicsApp maintainable:

* the exact 37-tool registry and its canonical 7-domain taxonomy;
* the async execution contract (``supports_async`` tools implement a
  UI-free ``execute()``);
* strict layer isolation between ``core``, ``tools`` and ``ui``;
* integrity of the committed model passports and weight discovery;
* an end-to-end smoke test of the fully integrated ``MainWindow``.
"""

from __future__ import annotations

import ast
import inspect
import json
import tempfile
import textwrap
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from forensics_app.tools import TOOL_DOMAINS, build_tool_registry
from forensics_app.tools.base import ForensicsTool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "forensics_app"
MODELS_ROOT = PROJECT_ROOT / "models"

EXPECTED_TOOL_IDS: tuple[str, ...] = (
    "image_info",
    "grayscale",
    "channel_split",
    "channel_swap",
    "masking",
    "histogram_visualization",
    "contrast_stretching",
    "histogram_equalization",
    "clahe",
    "histogram_matching",
    "canny_edge_detection",
    "canny_edge_visualization",
    "gaussian_blur",
    "median_filter",
    "sobel_filter",
    "image_sharpening",
    "convolution",
    "hog_extraction_visualization",
    "hog_detection",
    "normalized_cross_correlation",
    "template_matching",
    "corner_detection",
    "descriptor_extraction",
    "feature_matching",
    "folder_feature_matching",
    "face_detection",
    "eigenfaces",
    "face_recognition",
    "codebook_construction",
    "word_histogram",
    "bovw_classification",
    "model_classification",
    "ultralytics_detection",
    "blood_cell_detection",
    "food_segmentation",
    "feature_projection",
    "clip_zero_shot",
)

EXPECTED_DOMAINS: tuple[str, ...] = (
    "Inspection & Color",
    "Tone & Contrast",
    "Filtering & Edges",
    "Features & Matching",
    "Faces & Biometrics",
    "Bag of Visual Words",
    "Deep Learning & Vision-Language",
)

LEGACY_CATEGORIES = {
    "Starter tools",
    "Color channels",
    "Image processing",
    "Visualization",
    "Contrast",
    "Filters",
    "Sharpening",
    "Convolution",
    "Edges",
    "HOG",
    "Other",
}


def _python_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, module)`` for every import in *path*, resolving relative imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package_parts = list(path.relative_to(PROJECT_ROOT).with_suffix("").parts)
    if package_parts[-1] == "__init__":
        package_parts = package_parts[:-1]
    else:
        package_parts = package_parts[:-1]

    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.append((node.lineno, module))
            # ``from forensics_app import ui`` style imports.
            found.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return found


def _matches(module: str, forbidden: str) -> bool:
    return module == forbidden or module.startswith(forbidden + ".")


def _find_execute_node(tool: ForensicsTool) -> tuple[type, ast.FunctionDef]:
    """Locate the AST of the ``execute`` method actually used by *tool*."""
    owner = next(klass for klass in type(tool).__mro__ if "execute" in vars(klass))
    source = textwrap.dedent(inspect.getsource(owner))
    class_node = ast.parse(source).body[0]
    assert isinstance(class_node, ast.ClassDef)
    for node in class_node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "execute":
            return owner, node
    raise AssertionError(f"execute() not found in {owner.__qualname__}")


def _ui_calls_in(node: ast.AST) -> list[str]:
    """Names of forbidden UI constructs (messagebox / Toplevel) referenced inside *node*."""
    offenders: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute):
            if child.attr == "Toplevel":
                offenders.append(f"line {child.lineno}: .Toplevel")
            if isinstance(child.value, ast.Name) and child.value.id == "messagebox":
                offenders.append(f"line {child.lineno}: messagebox.{child.attr}")
        elif isinstance(child, ast.Name) and child.id == "Toplevel":
            offenders.append(f"line {child.lineno}: Toplevel")
        elif isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id in {
            "showerror", "showinfo", "showwarning", "askyesno", "askyesnocancel", "askokcancel",
        }:
            offenders.append(f"line {child.lineno}: {child.func.id}()")
    return offenders


class RegistryInvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_tool_registry()
        self.tools = self.registry.all()

    def test_registry_contains_exactly_the_37_original_tool_ids(self) -> None:
        actual = tuple(tool.tool_id for tool in self.tools)
        self.assertEqual(len(actual), 37)
        self.assertEqual(len(set(actual)), 37, "tool_ids must be unique")
        self.assertEqual(set(actual), set(EXPECTED_TOOL_IDS))
        for tool_id in EXPECTED_TOOL_IDS:
            self.assertIsNotNone(self.registry.get(tool_id), tool_id)

    def test_tool_domains_are_the_canonical_seven(self) -> None:
        self.assertEqual(tuple(TOOL_DOMAINS), EXPECTED_DOMAINS)

    def test_every_tool_has_complete_canonical_metadata(self) -> None:
        for tool in self.tools:
            with self.subTest(tool=tool.tool_id):
                self.assertIsInstance(tool, ForensicsTool)
                self.assertTrue(tool.title.strip(), "title must be non-empty")
                self.assertNotEqual(tool.title, ForensicsTool.title)
                self.assertTrue(tool.description.strip(), "description must be non-empty")
                self.assertIn(tool.category, TOOL_DOMAINS)
                self.assertNotIn(tool.category, LEGACY_CATEGORIES)
                self.assertIn(tool.tool_kind, ("transform", "overlay", "artifact", "analysis"))
                self.assertIsInstance(tool.keywords, tuple)

    def test_registry_categories_follow_domain_order_and_cover_all_domains(self) -> None:
        names = tuple(name for name, _ in self.registry.categories())
        self.assertEqual(names, EXPECTED_DOMAINS)
        self.assertEqual(sum(len(tools) for _, tools in self.registry.categories()), 37)
        for name, tools in self.registry.categories():
            with self.subTest(domain=name):
                self.assertGreater(len(tools), 0)


class AsyncExecutionContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = build_tool_registry().all()

    def test_async_tools_override_execute(self) -> None:
        async_tools = [tool for tool in self.tools if tool.supports_async]
        self.assertGreater(len(async_tools), 0)
        for tool in async_tools:
            with self.subTest(tool=tool.tool_id):
                self.assertIsNot(type(tool).execute, ForensicsTool.execute)

    def test_execute_bodies_never_touch_tk_dialogs(self) -> None:
        checked = 0
        for tool in self.tools:
            if type(tool).execute is ForensicsTool.execute:
                continue
            owner, node = _find_execute_node(tool)
            checked += 1
            with self.subTest(tool=tool.tool_id, owner=owner.__qualname__):
                self.assertEqual(_ui_calls_in(node), [], "execute() runs on a worker thread")
        self.assertGreater(checked, 0)

    def test_ui_call_detector_catches_violations(self) -> None:
        bad = ast.parse(
            "def execute(self, d, p, progress=None):\n"
            "    messagebox.showinfo('x', 'y')\n"
            "    tk.Toplevel()\n"
            "    showerror('a', 'b')\n"
        )
        self.assertEqual(len(_ui_calls_in(bad)), 3)
        clean = ast.parse("def execute(self, d, p, progress=None):\n    return progress\n")
        self.assertEqual(_ui_calls_in(clean), [])


class LayerIsolationTests(unittest.TestCase):
    def _violations(self, root: Path, forbidden: tuple[str, ...]) -> list[str]:
        offenders: list[str] = []
        for path in _python_files(root):
            for lineno, module in _imported_modules(path):
                for banned in forbidden:
                    if _matches(module, banned):
                        offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{lineno} imports {module}")
        return sorted(set(offenders))

    def test_package_layers_exist(self) -> None:
        for layer in ("core", "tools", "ui"):
            self.assertTrue((PACKAGE_ROOT / layer / "__init__.py").is_file(), layer)

    def test_core_is_ui_and_tool_independent(self) -> None:
        offenders = self._violations(
            PACKAGE_ROOT / "core",
            ("tkinter", "forensics_app.ui", "forensics_app.tools"),
        )
        self.assertEqual(offenders, [])

    def test_tools_never_import_the_main_window(self) -> None:
        offenders = self._violations(PACKAGE_ROOT / "tools", ("forensics_app.ui.main_window",))
        self.assertEqual(offenders, [])

    def test_relative_import_resolution(self) -> None:
        # Sanity check of the scanner itself: tools/__init__.py uses relative imports.
        modules = {module for _, module in _imported_modules(PACKAGE_ROOT / "tools" / "__init__.py")}
        self.assertIn("forensics_app.tools.registry", modules)
        modules = {module for _, module in _imported_modules(PACKAGE_ROOT / "tools" / "hog" / "hog_detection.py")}
        self.assertTrue(any(_matches(m, "forensics_app.tools") for m in modules))

    def test_every_package_module_compiles(self) -> None:
        for path in _python_files(PACKAGE_ROOT):
            with self.subTest(path=str(path.relative_to(PROJECT_ROOT))):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")


class ModelIntegrityTests(unittest.TestCase):
    def test_all_passports_are_valid_json_objects(self) -> None:
        passports = sorted(MODELS_ROOT.glob("*_passport.json"))
        self.assertGreaterEqual(len(passports), 3)
        for path in passports:
            with self.subTest(passport=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsInstance(data, dict)
                self.assertTrue(str(data.get("model_name", "")).strip())
                self.assertIsInstance(data.get("class_names"), list)
                self.assertGreater(len(data["class_names"]), 0)

    def test_classification_weights_discovery(self) -> None:
        from forensics_app.tools.model_classification import available_weights, load_passport

        weights = available_weights()
        names = [path.name for path in weights]
        self.assertIn("cifar10_vgg_bn_gap_v1.weights.h5", names)
        # The passport marked application_default is listed first.
        self.assertEqual(names[0], "cifar10_vgg_bn_gap_v1.weights.h5")
        _, passport = load_passport(weights[0])
        self.assertTrue(passport.get("application_default"))
        self.assertEqual(len(passport["class_names"]), 10)

    def test_detector_discovery(self) -> None:
        from forensics_app.tools.blood_cell_detection import available_detectors, load_detector_passport

        detectors = available_detectors()
        names = [path.name for path in detectors]
        self.assertIn("blood_cells_yolo11n.pt", names)
        self.assertNotIn("unet_tray_traced.pt", names, "segmenters must not be offered as detectors")
        passport = load_detector_passport(detectors[0])
        self.assertIsNotNone(passport)
        self.assertEqual(passport["task"], "detection")
        self.assertEqual(passport["class_names"], ["PC", "RBC", "WBC"])

    def test_segmenter_discovery(self) -> None:
        from forensics_app.tools.food_segmentation import available_segmenters

        names = [path.name for path in available_segmenters()]
        self.assertIn("unet_tray_traced.pt", names)
        self.assertNotIn("blood_cells_yolo11n.pt", names)

    def test_cached_projection_features_are_committed(self) -> None:
        self.assertTrue((MODELS_ROOT / "cifar10_test_features.npz").is_file())


class IntegratedMainWindowSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:  # pragma: no cover - depends on the display
            self.skipTest(f"Tk display unavailable: {exc}")

    def tearDown(self) -> None:
        root = getattr(self, "root", None)
        if root is None:
            return
        try:
            if root.winfo_exists():
                root.destroy()
        except tk.TclError:
            pass

    def test_full_registry_main_window_workflow(self) -> None:
        from forensics_app.ui.main_window import MainWindow

        registry = build_tool_registry()
        window = MainWindow(self.root, registry)
        self.root.update_idletasks()

        # Sidebar shows all 7 domains and all 37 tools.
        groups = window.sidebar.displayed_categories()
        self.assertEqual(tuple(name for name, _ in groups), EXPECTED_DOMAINS)
        self.assertEqual(len(window.sidebar.visible_tool_ids()), 37)
        self.assertEqual(set(window.sidebar.visible_tool_ids()), set(EXPECTED_TOOL_IDS))

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "evidence.png"
            Image.new("RGB", (32, 24), (180, 60, 20)).save(src)
            self.assertTrue(window.open_image(src))
            self.assertEqual(window.document.current.mode, "RGB")
            self.assertEqual(window.document.history_entries(), ((0, "Original", True),))

            # Destructive transform: grayscale updates the working image + history.
            grayscale = registry.get("grayscale")
            window.run_tool(grayscale)
            self.assertEqual(window.document.current.mode, "L")
            self.assertTrue(window.document.is_modified)
            self.assertEqual(window.document.current_label, grayscale.title)
            self.assertEqual(
                window.document.history_entries(),
                ((0, "Original", False), (1, grayscale.title, True)),
            )
            self.assertEqual(window.inspector._history_entries, window.document.history_entries())
            self.assertEqual(str(window.undo_button.cget("state")), "normal")

            # Non-destructive artifact: histogram goes to Analysis Output only.
            histogram = registry.get("histogram_visualization")
            before = window.document.current.copy()
            window.run_tool(histogram)
            self.assertEqual(window.document.current.tobytes(), before.tobytes())
            self.assertEqual(len(window.document.history_entries()), 2)
            self.assertEqual(window.viewport_notebook.select(), str(window.analysis_view))
            self.assertEqual(
                window.viewport_notebook.tab(window.analysis_view, "text"),
                "Analysis Output (1)",
            )

            # Undo / redo walk the labeled history.
            window.undo()
            self.assertEqual(window.document.current.mode, "RGB")
            self.assertEqual(window.document.current_label, "Original")
            self.assertEqual(
                window.document.history_entries(),
                ((0, "Original", True), (1, grayscale.title, False)),
            )
            self.assertEqual(str(window.redo_button.cget("state")), "normal")
            window.redo()
            self.assertEqual(window.document.current.mode, "L")
            self.assertEqual(window.document.current_label, grayscale.title)
            self.assertEqual(window.inspector._history_entries, window.document.history_entries())

            # Clickable audit trail jump back to the original.
            window.jump_to_history(0)
            self.assertEqual(window.document.current_label, "Original")

            self.assertFalse(window.document.is_modified)

        # Unmodified document closes without prompting and tears Tk down cleanly.
        with patch("forensics_app.ui.main_window.messagebox.askyesnocancel") as mock_ask:
            window.on_close()
            mock_ask.assert_not_called()
        self.assertFalse(window._root_alive())


if __name__ == "__main__":
    unittest.main()
