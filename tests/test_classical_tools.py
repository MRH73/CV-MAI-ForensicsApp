"""Contract tests for the classical processing tools and their UI adapters."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool
from forensics_app.tools.image_info import ImageInfoTool
from forensics_app.tools.grayscale import GrayscaleTool
from forensics_app.tools.channel_split import ChannelSplitTool
from forensics_app.tools.channel_swap import ChannelSwapTool
from forensics_app.tools.masking import MaskingTool
from forensics_app.tools.histogram_visualization import HistogramTool
from forensics_app.tools.contrast.contrast_stretching import ContrastStretchingTool
from forensics_app.tools.contrast.histogram_equalization import HistogramEqualizationTool
from forensics_app.tools.contrast.clahe import CLAHETool
from forensics_app.tools.contrast.histogram_matching import HistogramMatchingTool
from forensics_app.tools.canny.canny_edge_detection import CannyEdgeDetectionTool
from forensics_app.tools.canny.canny_edge_visualization import CannyEdgeVisualizationTool
from forensics_app.tools.filters.gaussian_blur import GaussianBlurTool
from forensics_app.tools.filters.median_filter import MedianFilterTool
from forensics_app.tools.filters.sobel_filter import SobelFilterTool
from forensics_app.tools.image_sharpening import ImageSharpeningTool
from forensics_app.tools.convolution import ConvolutionTool
from forensics_app.ui.dialogs import FieldSpec, validate_field_values


class ClassicalToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.target_path = Path(self.tempdir.name) / "target.png"
        Image.new("RGB", (8, 8), (20, 40, 60)).save(self.target_path)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_all_tools_execute_without_mutating_current_for_rgb_l_rgba(self) -> None:
        import forensics_app.tools.channel_split as split
        import forensics_app.tools.channel_swap as swap
        import forensics_app.tools.contrast.clahe as clahe
        import forensics_app.tools.contrast.contrast_stretching as stretch
        import forensics_app.tools.contrast.histogram_matching as matching
        import forensics_app.tools.filters.gaussian_blur as gaussian
        import forensics_app.tools.filters.median_filter as median
        import forensics_app.tools.image_sharpening as sharpening
        import forensics_app.tools.masking as masking
        import forensics_app.tools.convolution as convolution
        tools: list[tuple[ForensicsTool, object | None]] = [
            (ImageInfoTool(), None), (GrayscaleTool(), None),
            (ChannelSplitTool(), (split, "_ChannelSplitDialog", "Red")),
            (ChannelSwapTool(), (swap, "_ChannelSwapDialog", "RGB")),
            (MaskingTool(), (masking, "_MaskingDialog", (0, str(self.target_path), None))),
            (HistogramTool(), None),
            (ContrastStretchingTool(), (stretch, "_ContrastStretchingDialog", (5.0, 95.0))),
            (HistogramEqualizationTool(), None),
            (CLAHETool(), (clahe, "_CLAHEDialog", 0.01)),
            (HistogramMatchingTool(), (matching, "_HistogramMatchingDialog", str(self.target_path))),
            (CannyEdgeDetectionTool(), "canny"), (CannyEdgeVisualizationTool(), "canny"),
            (GaussianBlurTool(), (gaussian, "_GaussianBlurDialog", 1.0)),
            (MedianFilterTool(), (median, "_MedianFilterDialog", 3)),
            (SobelFilterTool(), None),
            (ImageSharpeningTool(), (sharpening, "_ImageSharpeningDialog", (1.0, 1.0))),
            (ConvolutionTool(), (convolution, "_ConvolutionDialog", (1, 3))),
        ]
        for mode, color in (("RGB", (10, 80, 160)), ("L", 80), ("RGBA", (10, 80, 160, 200))):
            for tool, dialog in tools:
                with self.subTest(mode=mode, tool=tool.tool_id):
                    source = Image.new(mode, (8, 8), color)
                    document = ImageDocument()
                    document.current = source.copy()
                    original = document.current.copy()
                    with patch("forensics_app.tools.canny.canny_edge_detection.CannyDialog", return_value=type("D", (), {"result": (50.0, 150.0, 1.0)})()), patch("forensics_app.tools.canny.canny_edge_visualization.CannyDialog", return_value=type("D", (), {"result": (50.0, 150.0, 1.0)})()):
                        if dialog == "canny":
                            result = tool.run(None, document)
                        elif dialog:
                            module, dialog_name, values = dialog
                            mock_result = type("D", (), {"result": values})()
                            with patch.object(module, dialog_name, return_value=mock_result):
                                result = tool.run(None, document)
                        else:
                            result = tool.run(None, document)
                    self.assertIsNotNone(result)
                    self.assertEqual(document.current.tobytes(), original.tobytes())

    def test_histogram_is_non_destructive_promotable_artifact(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (8, 6), "navy")
        result = HistogramTool().run(None, document)
        self.assertEqual(result.output_kind, "artifact")
        self.assertIsNone(result.image)
        self.assertTrue(result.artifacts)
        self.assertTrue(result.artifacts[0].promotable)

    def test_canny_overlay_has_legend_and_overlay_kind(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (8, 8), "white")
        with patch("forensics_app.tools.canny.canny_edge_visualization.CannyDialog", return_value=type("D", (), {"result": (50, 150, 1.0)})()):
            result = CannyEdgeVisualizationTool().run(None, document)
        self.assertEqual(result.output_kind, "overlay")
        self.assertEqual(result.legend[0].label, "Detected edges")
        self.assertEqual(result.legend[0].color, "#EF4444")

    def test_dialog_cancel_and_validation(self) -> None:
        import forensics_app.tools.channel_split as split
        with patch.object(split, "ToolFormDialog", return_value=type("D", (), {"result": None})()):
            self.assertIsNone(split._ChannelSplitDialog(None).result)
        document = ImageDocument()
        document.current = Image.new("RGB", (4, 4), "red")
        with patch.object(split, "_ChannelSplitDialog", return_value=type("D", (), {"result": None})()):
            self.assertIsNone(ChannelSplitTool().run(None, document))
        fields = [
            FieldSpec("low", "Low", "float", default="5"),
            FieldSpec(
                "high", "High", "float", default="95",
                validator=lambda values: None if values["low"] < values["high"] else "High must exceed low.",
            ),
        ]
        good, error = validate_field_values(fields, {"low": "5", "high": "95"})
        self.assertIsNone(error)
        self.assertEqual((good["low"], good["high"]), (5.0, 95.0))
        bad, error = validate_field_values(fields, {"low": "95", "high": "5"})
        self.assertIsNone(bad)
        self.assertEqual(error, "High must exceed low.")
        bad, error = validate_field_values([FieldSpec("target", "Target", "file", must_exist=True)], {"target": "/definitely/missing.png"})
        self.assertIsNone(bad)
        self.assertIn("file not found", error)

    def test_assigned_files_do_not_import_main_window(self) -> None:
        files = [
            "forensics_app/tools/image_info.py", "forensics_app/tools/grayscale.py",
            "forensics_app/tools/channel_split.py", "forensics_app/tools/channel_swap.py",
            "forensics_app/tools/masking.py", "forensics_app/tools/histogram_visualization.py",
            "forensics_app/tools/contrast/contrast_stretching.py", "forensics_app/tools/contrast/histogram_equalization.py",
            "forensics_app/tools/contrast/clahe.py", "forensics_app/tools/contrast/histogram_matching.py",
            "forensics_app/tools/canny/canny_ui.py", "forensics_app/tools/canny/canny_edge_detection.py",
            "forensics_app/tools/canny/canny_edge_visualization.py", "forensics_app/tools/filters/gaussian_blur.py",
            "forensics_app/tools/filters/median_filter.py", "forensics_app/tools/filters/sobel_filter.py",
            "forensics_app/tools/image_sharpening.py", "forensics_app/tools/convolution.py", "tests/test_classical_tools.py",
        ]
        for filename in files:
            tree = ast.parse(Path(filename).read_text(), filename=filename)
            imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            self.assertNotIn("forensics_app.ui.main_window", imported, filename)


if __name__ == "__main__":
    unittest.main()
