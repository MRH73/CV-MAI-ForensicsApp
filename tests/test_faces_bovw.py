"""Unit tests for modernized Faces & Biometrics and Bag of Visual Words tools."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument, MODEL_CACHE
from forensics_app.tools.base import LegendItem, ResultArtifact
from forensics_app.tools.bovw_classification import BoVWClassificationTool
from forensics_app.tools.codebook_construction import CodebookConstructionTool
from forensics_app.tools.eigenfaces import EigenfacesTool
from forensics_app.tools.face_detection import FaceDetectionTool
from forensics_app.tools.face_recognition import FaceRecognitionTool
from forensics_app.tools.word_histogram import WordHistogramTool
from forensics_app.ui.theme import COLORS


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    cleaned = value.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _make_face_dataset(root: Path, count: int = 6, size: tuple[int, int] = (24, 24)) -> Path:
    """Create a tiny synthetic train_data/faces/ dataset with distinct grayscale patterns."""
    faces_dir = root / "train_data" / "faces"
    faces_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    y_grid, x_grid = np.mgrid[0 : size[1], 0 : size[0]]
    for idx in range(count):
        base = (
            120.0
            + 50.0 * np.sin((x_grid + idx * 3.0) / 3.5)
            + 40.0 * np.cos((y_grid + idx * 2.0) / 4.0)
            + rng.normal(0.0, 12.0, size=(size[1], size[0]))
        )
        arr = np.clip(base, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(faces_dir / f"face_{idx:02d}.png")
    return root


def _make_bovw_dataset(root: Path, per_class: int = 5, size: int = 80) -> tuple[Path, Image.Image]:
    """Create a synthetic 2-class textured dataset with rich SIFT features."""
    rng = np.random.default_rng(2026)
    y_grid, x_grid = np.mgrid[0:size, 0:size]

    class_a = root / "class_checker"
    class_b = root / "class_rings"
    class_a.mkdir(parents=True, exist_ok=True)
    class_b.mkdir(parents=True, exist_ok=True)

    for idx in range(per_class):
        block = 6 + (idx % 3) * 2
        checker = (((x_grid + idx) // block + (y_grid + idx) // block) % 2) * 190 + 25
        noise = rng.integers(-25, 26, size=(size, size))
        img_a = np.clip(checker + noise, 0, 255).astype(np.uint8)
        Image.fromarray(img_a, mode="L").save(class_a / f"checker_{idx:02d}.png")

        cx = size / 2.0 + (idx - per_class / 2.0) * 2.0
        cy = size / 2.0 - (idx - per_class / 2.0) * 1.5
        radius = np.hypot(x_grid - cx, y_grid - cy)
        rings = (128 + 100 * np.sin(radius / 2.2) * np.cos((x_grid - cx) / 5.0))
        noise_b = rng.integers(-20, 21, size=(size, size))
        img_b = np.clip(rings + noise_b, 0, 255).astype(np.uint8)
        Image.fromarray(img_b, mode="L").save(class_b / f"rings_{idx:02d}.png")

    # Query image resembling class_checker with rich corner/blob structure.
    query_arr = np.clip(
        (((x_grid // 7) + (y_grid // 7)) % 2) * 200
        + 20
        + rng.integers(-20, 21, size=(size, size)),
        0,
        255,
    ).astype(np.uint8)
    query_image = Image.fromarray(query_arr, mode="L").convert("RGB")
    return root, query_image


class ToolMetadataTests(unittest.TestCase):
    def test_canonical_domains_async_and_metadata_contracts(self) -> None:
        face_det = FaceDetectionTool()
        eigen = EigenfacesTool()
        face_rec = FaceRecognitionTool()
        codebook = CodebookConstructionTool()
        word_hist = WordHistogramTool()
        bovw_cls = BoVWClassificationTool()

        self.assertEqual(face_det.tool_id, "face_detection")
        self.assertEqual(face_det.title, "Face detection (YuNet)")
        self.assertEqual(face_det.category, "Faces & Biometrics")
        self.assertEqual(face_det.tool_kind, "overlay")
        self.assertFalse(face_det.requires_image)
        self.assertFalse(face_det.supports_async)
        self.assertTrue(face_det.keywords)

        for tool, expected_id, expected_title, req_img in (
            (eigen, "eigenfaces", "Eigenface builder (PCA)", False),
            (face_rec, "face_recognition", "Face recognition (Eigenfaces)", True),
        ):
            with self.subTest(tool=expected_id):
                self.assertEqual(tool.tool_id, expected_id)
                self.assertEqual(tool.title, expected_title)
                self.assertEqual(tool.category, "Faces & Biometrics")
                self.assertEqual(tool.tool_kind, "artifact")
                self.assertEqual(tool.requires_image, req_img)
                self.assertTrue(tool.supports_async)
                self.assertTrue(tool.is_heavy)
                self.assertTrue(tool.keywords)
                self.assertFalse(hasattr(tool, "_show_gallery"))

        for tool, expected_id, expected_title, req_img in (
            (codebook, "codebook_construction", "Codebook construction", False),
            (word_hist, "word_histogram", "Histogram of visual words", True),
            (bovw_cls, "bovw_classification", "BoVW classification (SVM)", True),
        ):
            with self.subTest(tool=expected_id):
                self.assertEqual(tool.tool_id, expected_id)
                self.assertEqual(tool.title, expected_title)
                self.assertEqual(tool.category, "Bag of Visual Words")
                self.assertEqual(tool.tool_kind, "artifact")
                self.assertEqual(tool.requires_image, req_img)
                self.assertTrue(tool.supports_async)
                self.assertTrue(tool.is_heavy)
                self.assertTrue(tool.keywords)
                self.assertFalse(hasattr(tool, "_show_gallery"))
                self.assertFalse(hasattr(tool, "_show_window"))


class FaceDetectionToolTests(unittest.TestCase):
    def setUp(self) -> None:
        MODEL_CACHE.clear()

    def tearDown(self) -> None:
        MODEL_CACHE.clear()

    def test_current_image_detection_uses_model_cache_and_returns_legend_and_highlights(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (120, 90), (40, 50, 60))

        fake_face = np.array(
            [[20.0, 15.0, 50.0, 55.0, 35.0, 32.0, 55.0, 32.0, 45.0, 44.0, 37.0, 56.0, 53.0, 56.0, 0.96]],
            dtype=np.float32,
        )
        fake_detector = MagicMock()
        fake_detector.detect.return_value = (1, fake_face)

        tool = FaceDetectionTool()

        with TemporaryDirectory() as tmp:
            fake_model_path = Path(tmp) / "yunet.onnx"
            fake_model_path.write_bytes(b"fake-onnx")

            with (
                patch("forensics_app.tools.face_detection.MODEL_PATH", fake_model_path),
                patch("forensics_app.tools.face_detection.cv2.FaceDetectorYN.create", return_value=fake_detector) as create_mock,
                patch.object(tool, "collect_params", return_value={"source": "Current image", "threshold": 0.85}),
            ):
                result1 = tool.run(None, document)
                result2 = tool.run(None, document)

        self.assertIsNotNone(result1)
        self.assertIsNotNone(result2)
        assert result1 is not None
        # Second invocation reuses cached YuNet detector from MODEL_CACHE.
        create_mock.assert_called_once()
        self.assertIn(("yunet", 0.85), MODEL_CACHE.keys())
        self.assertEqual(fake_detector.setScoreThreshold.call_count, 2)

        self.assertEqual(result1.output_kind, "overlay")
        self.assertIsInstance(result1.image, Image.Image)
        self.assertEqual(result1.image.size, (120, 90))
        self.assertEqual(result1.highlights, {"Faces": "1"})
        self.assertEqual(
            result1.legend,
            (
                LegendItem("Face box", "#22C55E"),
                LegendItem("5-point landmarks", "#3B82F6"),
            ),
        )
        self.assertEqual(result1.details["Faces"], 1)
        self.assertEqual(result1.details["Detector"], "YuNet")

    def test_current_image_without_loaded_document_returns_message(self) -> None:
        document = ImageDocument()
        tool = FaceDetectionTool()
        with patch.object(tool, "collect_params", return_value={"source": "Current image", "threshold": 0.9}):
            result = tool.run(None, document)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsNone(result.image)
        self.assertIn("Open an image", result.message)

    def test_cancel_returns_none(self) -> None:
        document = ImageDocument()
        tool = FaceDetectionTool()
        with patch.object(tool, "collect_params", return_value=None):
            self.assertIsNone(tool.run(None, document))

    def test_webcam_unavailable_releases_capture_cleanly(self) -> None:
        document = ImageDocument()
        tool = FaceDetectionTool()
        fake_capture = MagicMock()
        fake_capture.isOpened.return_value = False
        fake_detector = MagicMock()

        with (
            patch.object(tool, "collect_params", return_value={"source": "Webcam", "threshold": 0.9}),
            patch.object(tool, "_load_detector", return_value=fake_detector),
            patch("forensics_app.tools.face_detection.cv2.VideoCapture", return_value=fake_capture),
        ):
            result = tool.run(None, document)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("Could not open the webcam", result.message)
        fake_capture.release.assert_called_once()


class EigenfacesAndRecognitionTests(unittest.TestCase):
    def setUp(self) -> None:
        MODEL_CACHE.clear()

    def tearDown(self) -> None:
        MODEL_CACHE.clear()

    def test_eigenfaces_build_load_and_face_recognition_pipeline(self) -> None:
        with TemporaryDirectory() as tmp:
            dataset = _make_face_dataset(Path(tmp), count=6, size=(24, 24))
            empty_doc = ImageDocument()
            progress_events: list[tuple[str, float | None]] = []

            # 1. Build PCA eigenface model via execute() without any Tk popup.
            eigen_tool = EigenfacesTool()
            build_result = eigen_tool.execute(
                empty_doc,
                {"folder": dataset, "k": 3, "mode": "Build and save model"},
                progress=lambda msg, frac: progress_events.append((msg, frac)),
            )

            self.assertEqual(build_result.output_kind, "artifact")
            self.assertIsNone(build_result.image)
            self.assertEqual(len(build_result.artifacts), 1)
            artifact = build_result.artifacts[0]
            self.assertIsInstance(artifact, ResultArtifact)
            self.assertEqual(artifact.title, "First 3 Eigenfaces")
            self.assertEqual(artifact.kind, "gallery")
            self.assertIn("6 faces", artifact.subtitle)
            self.assertEqual(build_result.highlights["Eigenfaces"], "3")
            self.assertIn("Variance", build_result.highlights)
            self.assertTrue((dataset / "eigenfaces_model.npz").is_file())
            self.assertTrue(progress_events)
            # Darkroom canvas corner check.
            self.assertEqual(artifact.image.getpixel((0, 0)), _hex_to_rgb(COLORS["bg_canvas"]))

            # 2. Reload saved model without retraining.
            load_result = eigen_tool.execute(
                empty_doc,
                {"folder": dataset, "k": 3, "mode": "Load saved model"},
            )
            self.assertIn("without retraining", load_result.message)
            self.assertEqual(len(load_result.artifacts), 1)

            # 3. Recognize a query face image using the saved model.
            query_path = dataset / "train_data" / "faces" / "face_02.png"
            query_doc = ImageDocument()
            query_doc.load(query_path)

            rec_progress: list[tuple[str, float | None]] = []
            rec_tool = FaceRecognitionTool()
            rec_result = rec_tool.execute(
                query_doc.snapshot(),
                {"folder": dataset, "mode": "Load saved model", "k": 3, "n": 2},
                progress=lambda msg, frac: rec_progress.append((msg, frac)),
            )

            self.assertEqual(rec_result.output_kind, "artifact")
            self.assertIsNone(rec_result.image)
            self.assertEqual(len(rec_result.artifacts), 1)
            rec_artifact = rec_result.artifacts[0]
            self.assertEqual(rec_artifact.title, "Closest Training Faces")
            self.assertEqual(rec_artifact.kind, "gallery")
            self.assertIn("Top 2 matches in 3D eigenface space", rec_artifact.subtitle)
            self.assertEqual(rec_result.highlights["Closest"], "face_02.png")
            self.assertAlmostEqual(float(rec_result.highlights["Distance"]), 0.0, places=2)
            self.assertEqual(rec_artifact.image.getpixel((0, 0)), _hex_to_rgb(COLORS["bg_canvas"]))
            self.assertTrue(rec_progress)


class BoVWPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        MODEL_CACHE.clear()

    def tearDown(self) -> None:
        MODEL_CACHE.clear()

    def test_codebook_histogram_and_svm_classification_pipeline(self) -> None:
        with TemporaryDirectory() as tmp:
            dataset, query_image = _make_bovw_dataset(Path(tmp), per_class=5, size=80)
            empty_doc = ImageDocument()
            query_doc = ImageDocument()
            query_doc.current = query_image

            # 1. Build visual words codebook (2 classes * 3 words/class = 6 visual words).
            cb_progress: list[tuple[str, float | None]] = []
            cb_tool = CodebookConstructionTool()
            cb_result = cb_tool.execute(
                empty_doc,
                {"folder": dataset, "mode": "Build and save model", "words_per_class": 3},
                progress=lambda msg, frac: cb_progress.append((msg, frac)),
            )

            self.assertEqual(cb_result.output_kind, "artifact")
            self.assertEqual(len(cb_result.artifacts), 1)
            cb_artifact = cb_result.artifacts[0]
            self.assertEqual(cb_artifact.title, "Visual Words Codebook (K=6)")
            self.assertEqual(cb_artifact.kind, "gallery")
            self.assertIn("2 classes", cb_artifact.subtitle)
            self.assertEqual(cb_result.highlights, {"Visual Words": "6", "Classes": "2"})
            self.assertTrue((dataset / "codebook_model.npz").is_file())
            self.assertEqual(cb_artifact.image.getpixel((0, 0)), _hex_to_rgb(COLORS["bg_canvas"]))
            self.assertTrue(cb_progress)

            # 2. Compute histogram of visual words on the query image.
            hist_progress: list[tuple[str, float | None]] = []
            hist_tool = WordHistogramTool()
            hist_result = hist_tool.execute(
                query_doc.snapshot(),
                {"folder": dataset, "mode": "Load saved model", "words_per_class": None},
                progress=lambda msg, frac: hist_progress.append((msg, frac)),
            )

            self.assertEqual(hist_result.output_kind, "artifact")
            self.assertEqual(len(hist_result.artifacts), 1)
            hist_artifact = hist_result.artifacts[0]
            self.assertEqual(hist_artifact.title, "Histogram of Visual Words")
            self.assertEqual(hist_artifact.kind, "chart")
            self.assertIn("K=6", hist_artifact.subtitle)
            self.assertEqual(hist_result.highlights["Visual Words"], "6")
            self.assertGreater(int(hist_result.highlights["Keypoints"]), 0)
            self.assertEqual(hist_artifact.image.getpixel((0, 0)), _hex_to_rgb(COLORS["bg_canvas"]))
            self.assertTrue(hist_progress)

            # 3. Direct SVM classification with zero modal popups, returning artifacts and scores.
            cls_progress: list[tuple[str, float | None]] = []
            cls_tool = BoVWClassificationTool()
            cls_result = cls_tool.execute(
                query_doc.snapshot(),
                {"folder": dataset, "mode": "Load saved model", "words_per_class": None},
                progress=lambda msg, frac: cls_progress.append((msg, frac)),
            )

            self.assertEqual(cls_result.output_kind, "artifact")
            self.assertIsNone(cls_result.image)
            self.assertEqual(len(cls_result.artifacts), 1)
            self.assertIsNotNone(cls_result.scores)
            assert cls_result.scores is not None
            self.assertEqual(set(cls_result.scores.keys()), {"class_checker", "class_rings"})
            self.assertAlmostEqual(sum(cls_result.scores.values()), 1.0, places=5)

            best_class = max(cls_result.scores, key=cls_result.scores.get)
            cls_artifact = cls_result.artifacts[0]
            self.assertEqual(cls_artifact.title, f"BoVW Histogram — Predicted: {best_class}")
            self.assertEqual(cls_artifact.kind, "chart")
            self.assertIn(f"p({best_class}) =", cls_artifact.subtitle)
            self.assertEqual(cls_result.highlights["Predicted"], best_class)
            self.assertIn("Confidence", cls_result.highlights)
            self.assertGreater(int(cls_result.highlights["Keypoints"]), 0)
            self.assertEqual(cls_artifact.image.getpixel((0, 0)), _hex_to_rgb(COLORS["bg_canvas"]))
            self.assertTrue(cls_progress)
            self.assertTrue((dataset / "bovw_histograms.npz").is_file())

            # 4. Second classification reuses cached codebook + SVM classifier without refitting.
            with patch(
                "forensics_app.tools.bovw_classification.CalibratedClassifierCV",
                side_effect=AssertionError("SVM should be reused from MODEL_CACHE"),
            ):
                cls_result_cached = cls_tool.execute(
                    query_doc.snapshot(),
                    {"folder": dataset, "mode": "Load saved model", "words_per_class": None},
                )
            self.assertEqual(cls_result_cached.scores, cls_result.scores)

            # 5. Async tool run() returns None when collect_params is cancelled.
            for tool in (cb_tool, hist_tool, cls_tool, EigenfacesTool(), FaceRecognitionTool()):
                with self.subTest(tool=tool.tool_id), patch.object(tool, "collect_params", return_value=None):
                    self.assertIsNone(tool.run(None, query_doc))


if __name__ == "__main__":
    unittest.main()
