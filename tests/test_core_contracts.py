from __future__ import annotations

import ast
import tempfile
import threading
import time
import unittest
from pathlib import Path

from PIL import Image

from forensics_app.core import (DocumentSnapshot, IMAGE_EXTENSIONS, MASK_EXTENSIONS,
                                MODEL_CACHE, ModelCache, OPEN_TYPES, SAVE_TYPES, ImageDocument)
from forensics_app.tools.base import ForensicsTool, LegendItem, ResultArtifact, ToolResult
from forensics_app.tools.registry import ToolRegistry


class CoreContractsTests(unittest.TestCase):
    def test_formats(self):
        self.assertIsInstance(IMAGE_EXTENSIONS, frozenset)
        self.assertEqual(IMAGE_EXTENSIONS, frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}))
        self.assertEqual(OPEN_TYPES[0][0], "Image files")
        self.assertEqual(SAVE_TYPES[0], ("PNG image", "*.png"))
        self.assertEqual(MASK_EXTENSIONS, (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"))
        self.assertIsInstance(MODEL_CACHE, ModelCache)

    def test_model_cache_and_single_loader(self):
        cache = ModelCache()
        self.assertIsNone(cache.get("x"))
        self.assertEqual(cache.set("x", 4), 4)
        self.assertEqual(cache.get("x"), 4)
        self.assertEqual(cache.keys(), ("x",))
        self.assertEqual(len(cache), 1)
        calls = []
        barrier = threading.Barrier(8)
        values = []
        def loader():
            calls.append(1)
            time.sleep(.02)
            return object()
        def run():
            barrier.wait()
            values.append(cache.get_or_load("shared", loader))
        threads = [threading.Thread(target=run) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(v is values[0] for v in values))
        self.assertTrue(cache.invalidate("x"))
        self.assertFalse(cache.invalidate("missing"))
        cache.clear()
        self.assertEqual(len(cache), 0)

    def document(self, cap=30):
        d = ImageDocument(max_history=cap)
        d.original = Image.new("RGB", (1, 1), "black")
        d.current = d.original.copy()
        return d

    def test_history_labels_cap_jump(self):
        d = self.document(2)
        for i in range(1, 4): d.apply(Image.new("RGB", (1, 1), (i, 0, 0)), f"step {i}")
        self.assertEqual(len(d._undo), 2)
        self.assertEqual(d.current_label, "step 3")
        entries = d.history_entries()
        self.assertEqual([x[1] for x in entries], ["step 1", "step 2", "step 3"])
        self.assertEqual([x[2] for x in entries], [False, False, True])
        self.assertTrue(d.jump_to(0))
        self.assertEqual(d.current_label, "step 1")
        self.assertTrue(d.jump_to(2))
        self.assertEqual(d.current_label, "step 3")
        self.assertFalse(d.jump_to(2))
        self.assertFalse(d.jump_to(99))

    def test_history_indices_drive_jump_after_trim_and_reset(self):
        trimmed = self.document(2)
        for i in range(1, 4):
            trimmed.apply(Image.new("RGB", (1, 1), (i, 0, 0)), f"step {i}")
        entries = trimmed.history_entries()
        self.assertEqual([entry[0] for entry in entries], list(range(len(entries))))
        self.assertNotEqual(trimmed._state_id, entries[-1][0])
        for entry in entries:
            if not entry[2]:
                self.assertTrue(trimmed.jump_to(entry[0]))
                self.assertEqual(trimmed.current_label, entry[1])

        reset = self.document()
        reset.apply(Image.new("RGB", (1, 1), "red"), "red")
        reset.apply(Image.new("RGB", (1, 1), "green"), "green")
        self.assertTrue(reset.reset())
        entries = reset.history_entries()
        self.assertEqual([entry[0] for entry in entries], list(range(len(entries))))
        for entry in entries:
            if not entry[2]:
                self.assertTrue(reset.jump_to(entry[0]))
                self.assertEqual(reset.current_label, entry[1])

    def test_reset_modified_save_snapshot_and_direct_current(self):
        d = self.document()
        d.apply(Image.new("RGB", (1, 1), "red"), "red")
        self.assertTrue(d.is_modified)
        self.assertTrue(d.reset())
        self.assertFalse(d.is_modified)
        self.assertEqual(d.current_label, "Reset to original")
        self.assertTrue(d.undo())
        self.assertTrue(d.is_modified)
        d.redo()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "saved.png"
            d.save(path)
            self.assertFalse(d.is_modified)
        snap = d.snapshot()
        snap.current.putpixel((0, 0), (1, 2, 3))
        self.assertNotEqual(snap.current.getpixel((0, 0)), d.current.getpixel((0, 0)))
        direct = ImageDocument()
        direct.current = Image.new("RGB", (1, 1), "black")
        direct.apply(Image.new("RGB", (1, 1), "white"))
        self.assertTrue(direct.is_modified)
        with self.assertRaises(ValueError): ImageDocument(0)

    def test_load_and_document_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.png"
            Image.new("RGB", (2, 2), "blue").save(p)
            d = ImageDocument()
            d.load(p)
            self.assertTrue(d.is_loaded)
            s = d.snapshot()
            self.assertIsInstance(s, DocumentSnapshot)
            self.assertEqual(s.path, p)
            self.assertFalse(s.is_loaded is False)
            self.assertEqual(d.history_entries(), ((0, "Original", True),))

    def test_tool_result_and_tool_defaults(self):
        image = Image.new("RGB", (1, 1))
        self.assertEqual(ToolResult("m", image, {"a": 1}).details, {"a": 1})
        result = ToolResult("rich", output_kind="analysis", artifacts=(ResultArtifact("fig", image),), scores={"x": .5}, highlights={"a": "b"}, legend=(LegendItem("x", "red"),), passport={"x": 1}, passport_name="name")
        self.assertEqual(result.output_kind, "analysis")
        class Dummy(ForensicsTool):
            def run(self, parent, document): return None
        tool = Dummy()
        self.assertIsNone(tool.collect_params(None, ImageDocument()))
        with self.assertRaises(NotImplementedError): tool.execute(ImageDocument(), None)
        self.assertEqual(tool.tool_kind, "transform")

    def test_registry_lookup_search(self):
        class Dummy(ForensicsTool):
            tool_id = "noise"
            title = "Noise Map"
            category = "Analysis"
            description = "Finds patterns"
            keywords = ("sensor", "forensic")
            def run(self, parent, document): return None
        tool = Dummy()
        registry = ToolRegistry([tool])
        self.assertIs(registry.get("noise"), tool)
        self.assertIsNone(registry.get("other"))
        self.assertEqual(registry.search("SENSOR"), (tool,))
        self.assertEqual(registry.search(" "), (tool,))

    def test_core_has_no_forbidden_imports(self):
        root = Path(__file__).parents[1] / "forensics_app" / "core"
        forbidden = {"tkinter", "forensics_app.ui", "forensics_app.tools"}
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertFalse(any(name == f or name.startswith(f + ".") for f in forbidden), f"{path} imports {name}")


if __name__ == "__main__":
    unittest.main()
