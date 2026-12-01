import unittest

from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools import build_tool_registry
from forensics_app.tools.grayscale import GrayscaleTool
from forensics_app.tools.registry import ToolRegistry


class ToolTests(unittest.TestCase):
    def test_grayscale_returns_image_without_mutating_document(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (4, 3), "red")
        result = GrayscaleTool().run(None, document)  # parent is unused by this tool
        self.assertEqual(result.image.mode, "L")
        self.assertEqual(document.current.mode, "RGB")

    def test_registry_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            ToolRegistry([GrayscaleTool(), GrayscaleTool()])


class RegistrySearchTests(unittest.TestCase):
    """``ToolRegistry.search`` across the real, fully integrated 37-tool registry."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = build_tool_registry()

    def ids(self, query: str) -> set[str]:
        return {tool.tool_id for tool in self.registry.search(query)}

    def test_empty_or_blank_query_returns_all_37_tools_in_order(self) -> None:
        self.assertEqual(len(self.registry.search("")), 37)
        self.assertEqual(self.registry.search("   "), self.registry.all())

    def test_yolo_matches_both_yolo_detectors(self) -> None:
        self.assertEqual(self.ids("yolo"), {"ultralytics_detection", "blood_cell_detection"})

    def test_canny_matches_detection_and_overlay(self) -> None:
        self.assertEqual(self.ids("canny"), {"canny_edge_detection", "canny_edge_visualization"})

    def test_clip_matches_zero_shot_classifier(self) -> None:
        # "clip" also matches CLAHE's clip-limit wording, so only require membership.
        self.assertIn("clip_zero_shot", self.ids("clip"))

    def test_clahe_matches_only_clahe(self) -> None:
        self.assertEqual(self.ids("clahe"), {"clahe"})

    def test_eigenface_matches_builder_and_recognition(self) -> None:
        self.assertEqual(self.ids("eigenface"), {"eigenfaces", "face_recognition"})

    def test_search_is_case_insensitive_and_trims_whitespace(self) -> None:
        self.assertEqual(self.ids("  YOLO "), self.ids("yolo"))
        self.assertEqual(self.ids("CLAHE"), {"clahe"})

    def test_search_matches_domain_names(self) -> None:
        self.assertEqual(
            self.ids("bag of visual words"),
            {"codebook_construction", "word_histogram", "bovw_classification"},
        )

    def test_search_preserves_registry_order(self) -> None:
        order = [tool.tool_id for tool in self.registry.all()]
        found = [tool.tool_id for tool in self.registry.search("canny")]
        self.assertEqual(found, sorted(found, key=order.index))

    def test_unmatched_query_returns_empty(self) -> None:
        self.assertEqual(self.registry.search("definitely-not-a-tool-xyz"), ())


if __name__ == "__main__":
    unittest.main()
