"""Tests for the WP5B modernized HOG / template / corner / matching tools."""

from __future__ import annotations

import ast
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from forensics_app.tools.corner_detection import CornerDetectionTool
from forensics_app.tools.descriptor_extraction import DescriptorExtractionTool
from forensics_app.tools.folder_matching import FolderMatchingTool
from forensics_app.tools.hog.hog_detection import HOGDetectionTool
from forensics_app.tools.hog.hog_extraction_visualization import HOGExtractionVisualizationTool
from forensics_app.tools.matching import FeatureMatchingTool
from forensics_app.tools.norm_cross_corr import NormCrossCorrelationTool
from forensics_app.tools.template_matching import TemplateMatchingTool

REPO_ROOT = Path(__file__).parents[1]

# The 8 modernized tool files.
TOOL_FILES = (
    REPO_ROOT / "forensics_app" / "tools" / "hog" / "hog_extraction_visualization.py",
    REPO_ROOT / "forensics_app" / "tools" / "hog" / "hog_detection.py",
    REPO_ROOT / "forensics_app" / "tools" / "norm_cross_corr.py",
    REPO_ROOT / "forensics_app" / "tools" / "template_matching.py",
    REPO_ROOT / "forensics_app" / "tools" / "corner_detection.py",
    REPO_ROOT / "forensics_app" / "tools" / "descriptor_extraction.py",
    REPO_ROOT / "forensics_app" / "tools" / "matching.py",
    REPO_ROOT / "forensics_app" / "tools" / "folder_matching.py",
)

ALL_TOOLS = (
    HOGExtractionVisualizationTool,
    HOGDetectionTool,
    NormCrossCorrelationTool,
    TemplateMatchingTool,
    CornerDetectionTool,
    DescriptorExtractionTool,
    FeatureMatchingTool,
    FolderMatchingTool,
)


def noise_image(size: int, seed: int = 7) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def make_document(image: Image.Image, path: Path | None = None) -> ImageDocument:
    document = ImageDocument()
    document.current = image
    document.path = path
    return document


class HOGExtractionTests(unittest.TestCase):
    def test_hog_extraction_artifact(self):
        tool = HOGExtractionVisualizationTool()
        self.assertEqual(tool.tool_id, "hog_extraction_visualization")
        self.assertEqual(tool.title, "HOG descriptor visualization")
        self.assertEqual(tool.tool_kind, "artifact")
        self.assertEqual(tool.category, "Features & Matching")

        document = make_document(noise_image(64))
        original = document.current.tobytes()
        params = {
            "orientations": 9,
            "pixels_per_cell": (6, 6),
            "cells_per_block": (3, 3),
        }
        result = tool.execute(document, params)

        self.assertIsNotNone(result)
        self.assertEqual(result.output_kind, "artifact")
        self.assertIsNone(result.image)
        self.assertEqual(len(result.artifacts), 1)
        artifact = result.artifacts[0]
        self.assertEqual(artifact.title, "HOG Gradient Visualization")
        self.assertEqual(artifact.kind, "figure")
        self.assertTrue(artifact.promotable)
        self.assertIsNotNone(artifact.image)
        self.assertIn("9 orientations", artifact.subtitle)
        self.assertIn("descriptor len", artifact.subtitle)
        self.assertEqual(result.details["Orientations"], 9)
        self.assertEqual(result.details["Descriptor length"], int(artifact.subtitle.split("descriptor len")[1]))
        # Non-destructive: the source document is untouched.
        self.assertEqual(document.current.tobytes(), original)

    def test_hog_extraction_run_cancel(self):
        tool = HOGExtractionVisualizationTool()
        document = make_document(noise_image(64))
        with unittest.mock.patch(
            "forensics_app.tools.hog.hog_extraction_visualization.ToolFormDialog"
        ) as dialog:
            dialog.return_value.result = None
            self.assertIsNone(tool.run(None, document))


class HOGDetectionAsyncTests(unittest.TestCase):
    def test_async_contract_flags(self):
        tool = HOGDetectionTool()
        self.assertEqual(tool.tool_id, "hog_detection")
        self.assertEqual(tool.title, "HOG sliding-window search")
        self.assertEqual(tool.tool_kind, "artifact")
        self.assertTrue(tool.supports_async)
        self.assertTrue(tool.is_heavy)
        self.assertEqual(tool.category, "Features & Matching")
        self.assertTrue(hasattr(tool, "collect_params"))
        self.assertTrue(hasattr(tool, "execute"))
        self.assertTrue(hasattr(tool, "run"))

    def test_execute_sliding_window_artifact_and_progress(self):
        reference = noise_image(32, seed=3)
        target = noise_image(64, seed=11)
        document = make_document(reference)

        with tempfile.TemporaryDirectory() as tmp:
            target_path = Path(tmp) / "target.png"
            target.save(target_path)

            params = {
                "orientations": 9,
                "pixels_per_cell": (4, 4),
                "cells_per_block": (2, 2),
                "target_path": str(target_path),
                "step_size": 8,
                "method": "Euclidean distance",
            }

            events: list[tuple[str, float | None]] = []
            tool = HOGDetectionTool()
            original = document.current.tobytes()
            result = tool.execute(document, params, progress=lambda msg, frac: events.append((msg, frac)))

            self.assertIsNotNone(result)
            self.assertEqual(result.output_kind, "artifact")
            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertEqual(artifact.title, "HOG Match — target.png")
            self.assertEqual(artifact.kind, "figure")
            self.assertTrue(artifact.promotable)
            self.assertIsNotNone(artifact.image)

            # Score is formatted with 4 decimals in details + subtitle + highlights.
            score_text = result.details["Score"]
            self.assertRegex(score_text, r"^-?\d+\.\d{4}$")
            self.assertIn(score_text, artifact.subtitle)
            self.assertEqual(result.highlights["Score"], score_text)
            self.assertIn("Euclidean distance", artifact.subtitle)
            self.assertEqual(result.highlights["Method"], "Euclidean distance")
            self.assertRegex(result.highlights["Position"], r"^\(\d+, \d+\)$")

            # Legend
            self.assertEqual(len(result.legend), 1)
            self.assertEqual(result.legend[0].label, "Best HOG match")
            self.assertEqual(result.legend[0].color, "#EF4444")

            # Sliding-window progress reported as (i_idx / total_rows).
            row_events = [(m, f) for m, f in events if m.startswith("HOG sliding-window search: row")]
            self.assertGreater(len(row_events), 0)
            total_rows = len(row_events)
            for i_idx, (_, fraction) in enumerate(row_events):
                self.assertAlmostEqual(fraction, i_idx / total_rows)

            # Non-destructive
            self.assertEqual(document.current.tobytes(), original)

    def test_execute_no_tkinter_calls(self):
        # execute() must not touch Tkinter; run on a bare snapshot-like document.
        from forensics_app.core import DocumentSnapshot

        reference = noise_image(32, seed=3)
        snapshot = DocumentSnapshot(path=None, original=reference.copy(), current=reference.copy())
        with tempfile.TemporaryDirectory() as tmp:
            target_path = Path(tmp) / "target.png"
            noise_image(64, seed=11).save(target_path)
            params = {
                "orientations": 9,
                "pixels_per_cell": (4, 4),
                "cells_per_block": (2, 2),
                "target_path": str(target_path),
                "step_size": 8,
                "method": "Dot product",
            }
            result = HOGDetectionTool().execute(snapshot, params, progress=None)
            self.assertIsNotNone(result)
            self.assertEqual(result.highlights["Method"], "Dot product")


class NormCrossCorrelationTests(unittest.TestCase):
    def test_ncc_artifact_and_operation_key(self):
        tool = NormCrossCorrelationTool()
        self.assertEqual(tool.tool_id, "normalized_cross_correlation")
        self.assertEqual(tool.title, "Normalized cross-correlation")
        self.assertEqual(tool.tool_kind, "artifact")
        self.assertEqual(tool.category, "Features & Matching")

        document = make_document(noise_image(64))
        with tempfile.TemporaryDirectory() as tmp:
            template_path = Path(tmp) / "template.png"
            noise_image(16, seed=5).save(template_path)

            result = tool.execute(document, {"template_path": str(template_path)})

            self.assertEqual(result.output_kind, "artifact")
            # No trailing whitespace on the Operation key/value.
            self.assertIn("Operation", result.details)
            self.assertEqual(result.details["Operation"], "Normalized Cross-Correlation")
            self.assertNotIn("Operation ", result.details)
            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertEqual(artifact.title, "Normalized Cross-Correlation Map")
            self.assertEqual(artifact.kind, "figure")
            self.assertTrue(artifact.promotable)
            self.assertEqual(artifact.subtitle, "Template: template.png")
            self.assertIsNotNone(artifact.image)


class TemplateMatchingTests(unittest.TestCase):
    def test_template_matching_overlay_and_legend(self):
        tool = TemplateMatchingTool()
        self.assertEqual(tool.tool_id, "template_matching")
        self.assertEqual(tool.title, "Template matching")
        self.assertEqual(tool.tool_kind, "overlay")
        self.assertEqual(tool.category, "Features & Matching")

        document = make_document(noise_image(64))
        original = document.current.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            template_path = Path(tmp) / "template.png"
            noise_image(16, seed=5).save(template_path)

            result = tool.execute(
                document,
                {"angle": 0, "threshold": 100, "template_path": str(template_path)},
            )

            self.assertEqual(result.output_kind, "overlay")
            self.assertIsNotNone(result.image)
            self.assertEqual(result.image.mode, "RGB")
            self.assertEqual(result.image.size, document.current.size)
            self.assertEqual(len(result.legend), 1)
            self.assertEqual(result.legend[0].label, "Template match (> threshold)")
            self.assertEqual(result.legend[0].color, "#EF4444")
            self.assertEqual(result.details["Template"], "template.png")
            self.assertEqual(document.current.tobytes(), original)

    def test_copy_paste_wording_fixed(self):
        source = (REPO_ROOT / "forensics_app" / "tools" / "template_matching.py").read_text()
        self.assertIn("Select template image", source)
        self.assertIn("Missing template", source)
        self.assertNotIn("Select target image", source)
        self.assertNotIn("Missing target", source)


class FeatureMatchingTests(unittest.TestCase):
    def test_feature_matching_async_artifact(self):
        tool = FeatureMatchingTool()
        self.assertEqual(tool.tool_id, "feature_matching")
        self.assertEqual(tool.title, "Image feature matching")
        self.assertEqual(tool.tool_kind, "artifact")
        self.assertTrue(tool.supports_async)
        self.assertTrue(tool.is_heavy)
        self.assertEqual(tool.category, "Features & Matching")

        reference = noise_image(128, seed=13)
        document = make_document(reference)
        original = document.current.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            target_path = Path(tmp) / "target.png"
            reference.save(target_path)  # identical target -> guaranteed matches

            events: list[tuple[str, float | None]] = []
            result = tool.execute(
                document,
                {"target_path": str(target_path), "n_keypoints": 200, "max_ratio": 0.8},
                progress=lambda msg, frac: events.append((msg, frac)),
            )

            self.assertEqual(result.output_kind, "artifact")
            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertTrue(artifact.title.startswith("ORB Matches ("))
            self.assertEqual(artifact.kind, "comparison")
            self.assertEqual(artifact.subtitle, "Target: target.png · max ratio 0.8")
            self.assertTrue(artifact.promotable)
            self.assertIsNotNone(artifact.image)

            match_count = int(artifact.title[len("ORB Matches ("):-1])
            self.assertGreater(match_count, 0)
            self.assertEqual(result.highlights["Matches"], str(match_count))
            self.assertEqual(result.highlights["Keypoints"], "200")
            self.assertEqual(result.details["Matches"], match_count)

            legend_labels = {item.label: item.color for item in result.legend}
            self.assertEqual(legend_labels.get("Keypoints"), "#EF4444")
            self.assertEqual(legend_labels.get("Correspondences"), "#22C55E")

            self.assertEqual(document.current.tobytes(), original)

    def test_load_gray_preserved(self):
        from forensics_app.tools.matching import _load_gray

        gray = _load_gray(noise_image(32))
        self.assertEqual(gray.ndim, 2)
        self.assertEqual(max(gray.shape), 640)  # resized so longest side is WORK_SIZE


class FolderMatchingTests(unittest.TestCase):
    def make_tool(self):
        tool = FolderMatchingTool()
        self.assertEqual(tool.tool_id, "folder_feature_matching")
        self.assertEqual(tool.title, "Folder image search (RANSAC)")
        self.assertEqual(tool.tool_kind, "artifact")
        self.assertTrue(tool.supports_async)
        self.assertTrue(tool.is_heavy)
        self.assertEqual(tool.category, "Features & Matching")
        return tool

    def test_no_match_returns_analysis_without_messagebox(self):
        tool = self.make_tool()
        reference = noise_image(128, seed=17)
        document = make_document(reference)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # A flat-color candidate has no keypoints -> no match.
            Image.new("RGB", (128, 128), "white").save(tmp_path / "flat.png")

            with unittest.mock.patch("tkinter.messagebox.showinfo") as showinfo:
                events: list[tuple[str, float | None]] = []
                result = tool.execute(
                    document,
                    {
                        "target_dir": str(tmp_path),
                        "n_keypoints": 200,
                        "max_ratio": 0.8,
                        "min_inliers": 4,
                    },
                    progress=lambda msg, frac: events.append((msg, frac)),
                )

                self.assertEqual(result.output_kind, "analysis")
                self.assertIsNone(result.image)
                self.assertEqual(result.artifacts, ())
                self.assertIn("No similar image", result.message)
                showinfo.assert_not_called()

                # Progress reported per candidate file.
                scan_events = [(m, f) for m, f in events if m.startswith("Scanning ")]
                self.assertEqual(len(scan_events), 1)
                self.assertEqual(scan_events[0][0], "Scanning 1/1: flat.png")
                self.assertEqual(scan_events[0][1], 1.0)

    def test_synthetic_match_in_temporary_directory(self):
        tool = self.make_tool()
        reference = noise_image(256, seed=23)
        document = make_document(reference)
        original = document.current.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            match_path = tmp_path / "match.png"
            reference.save(match_path)  # synthetic copy of the reference
            # A distractor flat image that cannot match.
            Image.new("RGB", (256, 256), "black").save(tmp_path / "flat.png")

            events: list[tuple[str, float | None]] = []
            result = tool.execute(
                document,
                {
                    "target_dir": str(tmp_path),
                    "n_keypoints": 500,
                    "max_ratio": 0.8,
                    "min_inliers": 4,
                },
                progress=lambda msg, frac: events.append((msg, frac)),
            )

            self.assertEqual(result.output_kind, "artifact")
            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertEqual(artifact.title, "Closest Match: match.png")
            self.assertEqual(artifact.kind, "comparison")
            self.assertTrue(artifact.promotable)
            self.assertIn("RANSAC inliers", artifact.subtitle)
            self.assertIsNotNone(artifact.image)

            self.assertEqual(result.highlights["Best Match"], "match.png")
            inliers = int(result.highlights["Inliers"])
            self.assertGreaterEqual(inliers, 4)
            self.assertEqual(artifact.subtitle, f"{inliers} RANSAC inliers")

            legend_labels = {item.label: item.color for item in result.legend}
            self.assertEqual(legend_labels.get("RANSAC inliers"), "#22C55E")
            self.assertEqual(legend_labels.get("Outliers"), "#EF4444")

            # Progress per candidate file with exact Scanning format.
            scan_events = [(m, f) for m, f in events if m.startswith("Scanning ")]
            total = len(scan_events)
            self.assertGreaterEqual(total, 1)
            names = sorted(p.name for p in tmp_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
            self.assertEqual(total, len(names))
            for idx, (msg, frac) in enumerate(scan_events, start=1):
                self.assertRegex(msg, rf"^Scanning {idx}/{total}: .+$")
                self.assertAlmostEqual(frac, idx / total)

            self.assertEqual(document.current.tobytes(), original)

    def test_image_extensions_from_core_formats(self):
        source = (REPO_ROOT / "forensics_app" / "tools" / "folder_matching.py").read_text()
        self.assertIn("IMAGE_EXTENSIONS", source)
        self.assertIn("forensics_app.core.formats", source)


class SharedContractTests(unittest.TestCase):
    def test_all_tools_category_keywords_and_ids(self):
        expected_ids = {
            "hog_extraction_visualization",
            "hog_detection",
            "normalized_cross_correlation",
            "template_matching",
            "corner_detection",
            "descriptor_extraction",
            "feature_matching",
            "folder_feature_matching",
        }
        tools = [cls() for cls in ALL_TOOLS]
        self.assertEqual({t.tool_id for t in tools}, expected_ids)
        for tool in tools:
            with self.subTest(tool=tool.tool_id):
                self.assertEqual(tool.category, "Features & Matching")
                self.assertIsInstance(tool.keywords, tuple)
                self.assertGreater(len(tool.keywords), 0)
                self.assertTrue(all(isinstance(k, str) and k for k in tool.keywords))

    def test_no_ui_main_window_imports_ast(self):
        """AST check: zero `ui.main_window` imports across all 8 files."""
        self.assertEqual(len(TOOL_FILES), 8)
        for path in TOOL_FILES:
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    with self.subTest(file=path.name, name=name):
                        self.assertNotIn("ui.main_window", name)
                        self.assertFalse(name.endswith(".main_window"))
                        self.assertNotEqual(name, "main_window")

    def test_core_formats_used_for_file_types(self):
        # No legacy OPEN_TYPES re-export from the UI main window.
        for path in TOOL_FILES:
            source = path.read_text()
            self.assertNotIn("from forensics_app.ui.main_window import", source, path.name)
            self.assertNotIn("from forensics_app.ui.main_window", source, path.name)

    def test_async_tools_have_clean_execute(self):
        """execute() must contain no Tkinter / messagebox calls."""
        async_files = (
            REPO_ROOT / "forensics_app" / "tools" / "hog" / "hog_detection.py",
            REPO_ROOT / "forensics_app" / "tools" / "matching.py",
            REPO_ROOT / "forensics_app" / "tools" / "folder_matching.py",
        )
        forbidden = {"messagebox", "tk", "tkinter", "showinfo", "showerror", "showwarning"}
        for path in async_files:
            source = path.read_text()
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "execute":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            func = sub.func
                            name = None
                            if isinstance(func, ast.Name):
                                name = func.id
                            elif isinstance(func, ast.Attribute):
                                name = func.attr
                                root = func.value
                                if isinstance(root, ast.Name):
                                    self.assertNotIn(root.id, forbidden, path.name)
                            if name:
                                self.assertNotIn(name, forbidden, path.name)


if __name__ == "__main__":
    unittest.main()
