"""Offline, deterministic unit tests for WP5D Deep Learning & Vision-Language tools."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import tempfile
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from forensics_app.core import DocumentSnapshot, ImageDocument, MODEL_CACHE
from forensics_app.tools.base import LegendItem, ResultArtifact
from forensics_app.tools.blood_cell_detection import (
    BloodCellDetectionTool,
    Box,
    box_iou,
    default_label_path,
    detector_passport_path,
    draw_comparison,
    load_detector_passport,
    match_detections,
    read_yolo_labels,
)
from forensics_app.tools.clip_zero_shot import (
    CLIPZeroShotTool,
    MODEL_NAME as CLIP_MODEL_NAME,
    _validate_prompts,
    parse_prompts,
)
from forensics_app.tools.feature_projection import (
    FEATURES_NAME,
    FeatureProjectionTool,
    MODES,
    features_path,
    load_features,
    plot_projections,
    sample_per_class,
    save_features,
)
from forensics_app.tools.food_segmentation import (
    FoodSegmentationTool,
    MaskScores,
    compare_masks,
    default_mask_path,
    draw_overlay,
    read_food_mask,
)
from forensics_app.tools.model_classification import (
    ModelClassificationTool,
    load_passport,
    passport_path,
    validate_passport,
)
from forensics_app.tools.ultralytics_detection import UltralyticsDetectionTool
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog
from forensics_app.ui.theme import COLORS


def _sample_cifar_passport(architecture: str = "cifar10_vgg_bn_gap_v1") -> dict:
    is_inception = architecture == "inception_v3_imagenet_transfer_cifar10_v1"
    return {
        "model_name": f"Test {architecture}",
        "architecture": architecture,
        "class_names": [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ],
        "input_size": [299, 299] if is_inception else [32, 32],
        "color_mode": "RGB",
        "preprocessing": {
            "mode": "inception_v3_preprocess_input" if is_inception else "rescale_1_255",
        },
    }


def _snapshot(width: int = 32, height: int = 32, color=(120, 140, 160), path: Path | None = None) -> DocumentSnapshot:
    image = Image.new("RGB", (width, height), color)
    return DocumentSnapshot(path=path, original=image.copy(), current=image)


class _FakeTensor:
    """Minimal pure-NumPy tensor stand-in for offline CLIP tests without PyTorch."""

    def __init__(self, data) -> None:
        self.arr = np.asarray(data, dtype=np.float32)

    def exp(self) -> _FakeTensor:
        return _FakeTensor(np.exp(self.arr))

    @property
    def T(self) -> _FakeTensor:
        return _FakeTensor(self.arr.T)

    def __mul__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.arr * other.arr)

    def __matmul__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.arr @ other.arr)

    def softmax(self, dim: int = -1) -> _FakeTensor:
        shifted = self.arr - np.max(self.arr, axis=dim, keepdims=True)
        exps = np.exp(shifted)
        return _FakeTensor(exps / np.sum(exps, axis=dim, keepdims=True))

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr.copy()

    def __getitem__(self, item) -> _FakeTensor:
        return _FakeTensor(self.arr[item])


class _FakeBatch(dict):
    def to(self, device: str) -> _FakeBatch:
        self["device"] = device
        return self


class _FakeTorch:
    class nn:
        class functional:
            @staticmethod
            def normalize(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
                norms = np.linalg.norm(tensor.arr, axis=dim, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                return _FakeTensor(tensor.arr / norms)

    @staticmethod
    def inference_mode():
        return contextlib.nullcontext()

    @staticmethod
    def is_tensor(obj) -> bool:
        return isinstance(obj, _FakeTensor)


class ToolMetadataContractTests(unittest.TestCase):
    def test_all_six_tools_match_wp5d_domain_and_async_contract(self) -> None:
        expected = [
            (ModelClassificationTool(), "model_classification", "CNN image classification", "analysis", True),
            (UltralyticsDetectionTool(), "ultralytics_detection", "YOLO object detection", "overlay", True),
            (BloodCellDetectionTool(), "blood_cell_detection", "Blood cell detection (YOLO vs GT)", "overlay", True),
            (FoodSegmentationTool(), "food_segmentation", "Food segmentation (U-Net vs GT)", "overlay", True),
            (FeatureProjectionTool(), "feature_projection", "Embedding projection (t-SNE / UMAP)", "artifact", False),
            (CLIPZeroShotTool(), "clip_zero_shot", "CLIP zero-shot classification", "analysis", True),
        ]
        for tool, tool_id, title, kind, requires_image in expected:
            with self.subTest(tool_id=tool_id):
                self.assertEqual(tool.tool_id, tool_id)
                self.assertEqual(tool.title, title)
                self.assertEqual(tool.category, "Deep Learning & Vision-Language")
                self.assertEqual(tool.tool_kind, kind)
                self.assertEqual(tool.requires_image, requires_image)
                self.assertTrue(tool.supports_async)
                self.assertTrue(tool.is_heavy)
                self.assertTrue(len(tool.keywords) >= 3)

    def test_run_returns_none_when_collect_params_cancels(self) -> None:
        doc = ImageDocument()
        doc.current = Image.new("RGB", (16, 16), "black")
        for tool in (
            ModelClassificationTool(),
            UltralyticsDetectionTool(),
            BloodCellDetectionTool(),
            FoodSegmentationTool(),
            FeatureProjectionTool(),
            CLIPZeroShotTool(),
        ):
            with (
                patch.object(tool, "collect_params", return_value=None),
                patch.object(tool, "execute") as mock_exec,
            ):
                self.assertIsNone(tool.run(None, doc))
                mock_exec.assert_not_called()


class PassportValidationTests(unittest.TestCase):
    def test_valid_passports_pass_validation(self) -> None:
        for arch in (
            "small_cnn_cifar10_aug_v2",
            "cifar10_vgg_bn_gap_v1",
            "inception_v3_imagenet_transfer_cifar10_v1",
        ):
            validate_passport(_sample_cifar_passport(arch))

    def test_malformed_passports_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_passport("not a dict")  # type: ignore[arg-type]

        bad_arch = _sample_cifar_passport()
        bad_arch["architecture"] = "unknown_arch"
        with self.assertRaises(ValueError):
            validate_passport(bad_arch)

        empty_classes = _sample_cifar_passport()
        empty_classes["class_names"] = []
        with self.assertRaises(ValueError):
            validate_passport(empty_classes)

        wrong_count = _sample_cifar_passport()
        wrong_count["class_names"] = ["cat", "dog"]
        with self.assertRaises(ValueError):
            validate_passport(wrong_count)

        wrong_size = _sample_cifar_passport("cifar10_vgg_bn_gap_v1")
        wrong_size["input_size"] = [64, 64]
        with self.assertRaises(ValueError):
            validate_passport(wrong_size)

        wrong_color = _sample_cifar_passport()
        wrong_color["color_mode"] = "BGR"
        with self.assertRaises(ValueError):
            validate_passport(wrong_color)

        wrong_prep = _sample_cifar_passport("inception_v3_imagenet_transfer_cifar10_v1")
        wrong_prep["preprocessing"] = {"mode": "rescale_1_255"}
        with self.assertRaises(ValueError):
            validate_passport(wrong_prep)

    def test_load_passport_missing_and_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights = Path(tmpdir) / "demo_cnn.weights.h5"
            weights.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                load_passport(weights)

            p_file = passport_path(weights)
            self.assertEqual(p_file.name, "demo_cnn_passport.json")
            p_file.write_text(json.dumps(_sample_cifar_passport()), encoding="utf-8")
            loaded_path, loaded = load_passport(weights)
            self.assertEqual(loaded_path, p_file)
            self.assertEqual(loaded["architecture"], "cifar10_vgg_bn_gap_v1")


class PureDetectionMathTests(unittest.TestCase):
    def test_read_yolo_labels_valid_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lbl = Path(tmpdir) / "sample.txt"
            lbl.write_text("0 0.5 0.5 0.2 0.4\n\n2 0.25 0.25 0.1 0.1\n", encoding="utf-8")
            boxes = read_yolo_labels(lbl, 100, 200)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(boxes[0].class_id, 0)
            self.assertAlmostEqual(boxes[0].x1, 40.0)
            self.assertAlmostEqual(boxes[0].y1, 60.0)
            self.assertAlmostEqual(boxes[0].x2, 60.0)
            self.assertAlmostEqual(boxes[0].y2, 140.0)

            bad_cols = Path(tmpdir) / "bad_cols.txt"
            bad_cols.write_text("0 0.5 0.5 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_yolo_labels(bad_cols, 100, 100)

            bad_num = Path(tmpdir) / "bad_num.txt"
            bad_num.write_text("0 abc 0.5 0.2 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_yolo_labels(bad_num, 100, 100)

            bad_size = Path(tmpdir) / "bad_size.txt"
            bad_size.write_text("0 0.5 0.5 0.0 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_yolo_labels(bad_size, 100, 100)

    def test_box_iou_and_greedy_match_detections(self) -> None:
        a = Box(0, 0, 0, 10, 10)
        b = Box(0, 0, 0, 10, 10)
        c = Box(0, 5, 0, 15, 10)
        disjoint = Box(0, 20, 20, 30, 30)

        self.assertAlmostEqual(box_iou(a, b), 1.0)
        self.assertAlmostEqual(box_iou(a, c), 50.0 / 150.0)
        self.assertAlmostEqual(box_iou(a, disjoint), 0.0)

        gt = [Box(0, 0, 0, 10, 10), Box(1, 20, 20, 30, 30)]
        preds = [
            Box(0, 1, 1, 10, 10, confidence=0.6),   # lower conf
            Box(0, 0, 0, 10, 10, confidence=0.95),  # higher conf, should win gt[0]
            Box(0, 20, 20, 30, 30, confidence=0.9),  # wrong class for gt[1]
            Box(1, 20, 20, 30, 30, confidence=0.8),  # matches gt[1]
        ]
        matches = match_detections(gt, preds, iou_threshold=0.5)
        self.assertEqual(len(matches), 2)
        self.assertEqual(matches[0][:2], (1, 0))
        self.assertAlmostEqual(matches[0][2], 1.0)
        self.assertEqual(matches[1][:2], (3, 1))

    def test_draw_comparison_and_default_label_path(self) -> None:
        img = Image.new("RGB", (64, 64), (240, 240, 240))
        out = draw_comparison(
            img,
            ground_truth=[Box(0, 4, 14, 24, 34)],
            predictions=[Box(0, 6, 16, 26, 36, confidence=0.88)],
            class_names={0: "RBC"},
        )
        self.assertEqual(out.size, (64, 64))
        self.assertEqual(out.mode, "RGB")
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            img_path = root / "images" / "cell_01.png"
            lbl_path = root / "labels" / "cell_01.txt"
            img_path.write_bytes(b"img")
            lbl_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            self.assertEqual(default_label_path(img_path), lbl_path)
            self.assertIsNone(default_label_path(None))


class PureSegmentationMathTests(unittest.TestCase):
    def test_mask_scores_and_compare_masks(self) -> None:
        pred = np.array([[True, True], [False, False]])
        gt = np.array([[True, False], [True, False]])
        scores = compare_masks(pred, gt)
        self.assertEqual(scores, MaskScores(1, 1, 1, 1))
        self.assertAlmostEqual(scores.dice, 0.5)
        self.assertAlmostEqual(scores.iou, 1.0 / 3.0)
        self.assertAlmostEqual(scores.precision, 0.5)
        self.assertAlmostEqual(scores.recall, 0.5)
        self.assertAlmostEqual(scores.pixel_accuracy, 0.5)

        empty = MaskScores(0, 0, 0, 4)
        self.assertAlmostEqual(empty.dice, 1.0)
        self.assertAlmostEqual(empty.iou, 1.0)
        self.assertAlmostEqual(empty.precision, 0.0)
        self.assertAlmostEqual(empty.recall, 0.0)

    def test_draw_overlay_and_default_mask_path_and_read_mask(self) -> None:
        base = Image.new("RGB", (4, 4), (100, 100, 100))
        pred = np.zeros((4, 4), dtype=bool)
        pred[:2, :2] = True
        gt = np.zeros((4, 4), dtype=bool)
        gt[1:3, :2] = True

        pred_only = draw_overlay(base, pred, None)
        self.assertEqual(pred_only.size, (4, 4))
        self.assertNotEqual(pred_only.getpixel((0, 0)), (100, 100, 100))
        self.assertEqual(pred_only.getpixel((3, 3)), (100, 100, 100))

        compared = draw_overlay(base, pred, gt)
        # PIL coordinates are (x=col, y=row): (0,0)=FP, (0,1)=TP, (0,2)=FN, (3,3)=TN.
        self.assertNotEqual(compared.getpixel((0, 0)), compared.getpixel((0, 1)))  # FP vs TP
        self.assertNotEqual(compared.getpixel((0, 2)), (100, 100, 100))  # FN tinted
        self.assertEqual(compared.getpixel((3, 3)), (100, 100, 100))  # TN untouched

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "XTest").mkdir()
            (root / "yTest").mkdir()
            img_path = root / "XTest" / "tray_1.jpg"
            mask_path = root / "yTest" / "tray_1.png"
            img_path.write_bytes(b"img")
            mask_arr = np.array([[0, 5], [4, 7]], dtype=np.uint8)
            Image.fromarray(mask_arr, mode="L").save(mask_path)

            self.assertEqual(default_mask_path(img_path), mask_path)
            self.assertIsNone(default_mask_path(None))
            loaded = read_food_mask(mask_path, (2, 2), first_food_class=5)
            np.testing.assert_array_equal(loaded, np.array([[False, True], [False, True]]))


class PureProjectionHelperTests(unittest.TestCase):
    def test_sample_per_class_is_stratified_and_deterministic(self) -> None:
        labels = np.repeat(np.arange(4), 10)
        idx1 = sample_per_class(labels, points=12, seed=42)
        idx2 = sample_per_class(labels, points=12, seed=42)
        np.testing.assert_array_equal(idx1, idx2)
        self.assertEqual(len(idx1), 12)
        counts = np.bincount(labels[idx1], minlength=4)
        np.testing.assert_array_equal(counts, np.array([3, 3, 3, 3]))

    def test_features_path_and_load_features_roundtrip_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            w1 = root / "model_a.weights.h5"
            w2 = root / "model_b.weights.h5"
            w1.write_bytes(b"a")
            w2.write_bytes(b"b")

            # Per-model path when shared file doesn't match.
            self.assertEqual(features_path(w1), root / "model_a_test_features.npz")

            feats = np.arange(20, dtype=np.float32).reshape(10, 2)
            labels = np.array([0, 1] * 5, dtype=np.int64)
            names = ["cat", "dog"]

            shared = root / FEATURES_NAME
            save_features(shared, feats, labels, names, w1.name)
            self.assertEqual(features_path(w1), shared)
            self.assertEqual(features_path(w2), root / "model_b_test_features.npz")

            loaded = load_features(shared, w1.name)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            np.testing.assert_array_equal(loaded[0], feats)
            np.testing.assert_array_equal(loaded[1], labels)
            self.assertEqual(loaded[2], names)

            # Different weights returns None.
            self.assertIsNone(load_features(shared, w2.name))

            # Non-finite values raise ValueError.
            bad_nan = root / "bad_nan.npz"
            bad_feats = feats.copy()
            bad_feats[0, 0] = np.nan
            save_features(bad_nan, bad_feats, labels, names, w1.name)
            with self.assertRaises(ValueError):
                load_features(bad_nan, w1.name)

            # Missing required arrays raises ValueError.
            missing_keys = root / "missing.npz"
            np.savez(missing_keys, features=feats)
            with self.assertRaises(ValueError):
                load_features(missing_keys, w1.name)

    def test_plot_projections_uses_darkroom_theme_colors(self) -> None:
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(20, 2)).astype(np.float32)
        labels = np.repeat(np.arange(2), 10)
        img = plot_projections({"t-SNE": pts}, labels, ["cat", "dog"])
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(img.mode, "RGB")
        # Top-left corner pixel should match the darkroom canvas background (#14171C -> (20, 23, 28)).
        hex_bg = COLORS["bg_canvas"].lstrip("#")
        expected_rgb = tuple(int(hex_bg[i:i + 2], 16) for i in (0, 2, 4))
        self.assertEqual(img.getpixel((0, 0)), expected_rgb)


class MockedExecutionAndCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        MODEL_CACHE.clear()

    def tearDown(self) -> None:
        MODEL_CACHE.clear()

    def test_cnn_classification_caches_model_and_returns_rich_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights = Path(tmpdir) / "cifar10_vgg_bn_gap_v1.weights.h5"
            weights.write_bytes(b"weights")
            p_file = passport_path(weights)
            passport = _sample_cifar_passport("cifar10_vgg_bn_gap_v1")
            p_file.write_text(json.dumps(passport), encoding="utf-8")

            probs = np.array([[0.05, 0.02, 0.03, 0.72, 0.02, 0.04, 0.03, 0.03, 0.03, 0.03]], dtype=np.float32)
            fake_model = SimpleNamespace(predict=lambda batch, verbose=0: probs)
            progress_events: list[tuple[str, float | None]] = []

            tool = ModelClassificationTool()
            snap = _snapshot(40, 40)
            with patch("forensics_app.tools.model_classification.build_cnn", return_value=fake_model) as mock_build:
                res1 = tool.execute(
                    snap,
                    {"weights_path": weights},
                    progress=lambda m, f: progress_events.append((m, f)),
                )
                res2 = tool.execute(snap, {"weights_path": weights})

            mock_build.assert_called_once()
            self.assertIn(("cnn", str(weights), "cifar10_vgg_bn_gap_v1"), MODEL_CACHE.keys())
            self.assertIsNotNone(res1)
            assert res1 is not None and res2 is not None
            self.assertEqual(res1.output_kind, "analysis")
            self.assertIsNone(res1.image)
            self.assertEqual(res1.highlights["Predicted"], "cat")
            self.assertEqual(res1.highlights["Confidence"], "72.0%")
            self.assertIsNotNone(res1.scores)
            assert res1.scores is not None
            self.assertEqual(list(res1.scores.keys())[0], "cat")
            self.assertAlmostEqual(res1.scores["cat"], 0.72, places=5)
            self.assertEqual(res1.passport, passport)
            self.assertEqual(res1.passport_name, p_file.name)
            self.assertTrue(any("Loading passport" in msg for msg, _ in progress_events))
            self.assertTrue(any("Loading CNN weights" in msg for msg, _ in progress_events))
            self.assertTrue(any("Running inference" in msg for msg, _ in progress_events))

    def test_ultralytics_detection_caches_model_and_returns_overlay(self) -> None:
        annotated_bgr = np.zeros((24, 32, 3), dtype=np.uint8)
        annotated_bgr[:, :, 0] = 200  # BGR blue -> RGB (0, 0, 200)
        fake_result = SimpleNamespace(
            plot=lambda: annotated_bgr,
            boxes=SimpleNamespace(cls=np.array([0, 2, 0])),
            names={0: "person", 2: "car"},
        )
        fake_yolo = SimpleNamespace(predict=lambda source, conf, verbose=False: [fake_result])
        progress_events: list[tuple[str, float | None]] = []

        tool = UltralyticsDetectionTool()
        snap = _snapshot(32, 24)
        with patch("forensics_app.tools.ultralytics_detection._load_yolo_model", return_value=fake_yolo) as mock_load:
            res1 = tool.execute(
                snap,
                {"model_name": "yolo11n.pt", "confidence": 0.3},
                progress=lambda m, f: progress_events.append((m, f)),
            )
            res2 = tool.execute(snap, {"model_name": "yolo11n.pt", "confidence": 0.3})

        mock_load.assert_called_once_with("yolo11n.pt")
        self.assertIn(("yolo_pretrained", "yolo11n.pt"), MODEL_CACHE.keys())
        assert res1 is not None and res2 is not None
        self.assertEqual(res1.output_kind, "overlay")
        self.assertIsNotNone(res1.image)
        assert res1.image is not None
        self.assertEqual(res1.image.getpixel((0, 0)), (0, 0, 200))
        self.assertEqual(res1.highlights, {"Detections": "3", "Classes": "2"})
        self.assertEqual(res1.details["person detections"], 2)
        self.assertEqual(res1.details["car detections"], 1)
        self.assertTrue(len(progress_events) >= 3)

    def test_blood_cell_detection_caches_model_with_and_without_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "blood_cells.pt"
            weights.write_bytes(b"pt")
            p_file = detector_passport_path(weights)
            passport = {
                "model_name": "Blood YOLO",
                "task": "detection",
                "input_size": [640, 640],
                "test_metrics": {"mAP50": 0.912, "mAP50-95": 0.654},
            }
            p_file.write_text(json.dumps(passport), encoding="utf-8")
            self.assertEqual(load_detector_passport(weights), passport)

            label_file = root / "sample.txt"
            # One RBC box centered at (50, 50) of size 20x20 on 100x100 image -> (40, 40, 60, 60).
            label_file.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            fake_boxes = SimpleNamespace(
                xyxy=np.array([[40.0, 40.0, 60.0, 60.0], [5.0, 5.0, 15.0, 15.0]]),
                cls=np.array([0, 1]),
                conf=np.array([0.92, 0.77]),
            )
            fake_yolo = SimpleNamespace(
                names={0: "RBC", 1: "WBC"},
                predict=lambda source, conf, imgsz, verbose=False: [SimpleNamespace(boxes=fake_boxes)],
            )

            tool = BloodCellDetectionTool()
            snap = _snapshot(100, 100)
            with patch("forensics_app.tools.blood_cell_detection._load_custom_yolo", return_value=fake_yolo) as mock_load:
                res_no_gt = tool.execute(
                    snap,
                    {"weights_path": weights, "confidence": 0.25, "iou_threshold": 0.5, "label_path": None},
                )
                res_gt = tool.execute(
                    snap,
                    {"weights_path": weights, "confidence": 0.25, "iou_threshold": 0.5, "label_path": label_file},
                )

            mock_load.assert_called_once_with(weights)
            self.assertIn(("yolo_custom", str(weights)), MODEL_CACHE.keys())

            assert res_no_gt is not None and res_gt is not None
            self.assertEqual(res_no_gt.output_kind, "overlay")
            self.assertEqual(res_no_gt.legend, (LegendItem("Prediction", "#143CDC"),))
            self.assertEqual(res_no_gt.highlights["Predicted"], "2")
            self.assertEqual(res_no_gt.passport, passport)
            self.assertEqual(res_no_gt.passport_name, p_file.name)

            self.assertEqual(res_gt.output_kind, "overlay")
            self.assertEqual(
                res_gt.legend,
                (LegendItem("Ground truth", "#00AA00"), LegendItem("Prediction", "#143CDC")),
            )
            self.assertEqual(res_gt.highlights["Predicted"], "2")
            self.assertEqual(res_gt.highlights["Precision"], "50.0%")
            self.assertEqual(res_gt.highlights["Recall"], "100.0%")
            self.assertEqual(res_gt.details["True positives"], 1)

    def test_food_segmentation_caches_model_with_and_without_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "unet_tray.pt"
            weights.write_bytes(b"pt")
            p_file = detector_passport_path(weights)
            passport = {
                "model_name": "U-Net Food",
                "task": "segmentation",
                "input_size": [16, 16],
                "first_food_class": 5,
                "test_metrics": {"dice_mean": 0.926},
            }
            p_file.write_text(json.dumps(passport), encoding="utf-8")

            mask_file = root / "mask.png"
            mask_arr = np.zeros((10, 10), dtype=np.uint8)
            mask_arr[:5, :] = 6  # top half is food
            Image.fromarray(mask_arr, mode="L").save(mask_file)

            prob_map = np.zeros((10, 10), dtype=np.float32)
            prob_map[:5, :] = 0.9  # exact match with GT

            fake_segmenter = object()
            tool = FoodSegmentationTool()
            snap = _snapshot(10, 10)
            with (
                patch("forensics_app.tools.food_segmentation.load_segmenter", return_value=fake_segmenter) as mock_load,
                patch("forensics_app.tools.food_segmentation.predict_food_probability", return_value=prob_map),
            ):
                res_no_gt = tool.execute(
                    snap,
                    {"weights_path": weights, "threshold": 0.5, "mask_path": None},
                )
                res_gt = tool.execute(
                    snap,
                    {"weights_path": weights, "threshold": 0.5, "mask_path": mask_file},
                )

            mock_load.assert_called_once_with(weights)
            self.assertIn(("unet_segmenter", str(weights)), MODEL_CACHE.keys())

            assert res_no_gt is not None and res_gt is not None
            self.assertEqual(res_no_gt.output_kind, "overlay")
            self.assertEqual(res_no_gt.legend, (LegendItem("Predicted food", "#FF8C00"),))
            self.assertEqual(res_no_gt.highlights["Food Area"], "50.0%")
            self.assertEqual(res_no_gt.passport, passport)

            self.assertEqual(res_gt.output_kind, "overlay")
            self.assertEqual(
                res_gt.legend,
                (
                    LegendItem("True positive", "#00AA00"),
                    LegendItem("False positive", "#DC1E1E"),
                    LegendItem("False negative", "#143CDC"),
                ),
            )
            self.assertEqual(res_gt.highlights["Dice"], "1.000")
            self.assertEqual(res_gt.highlights["IoU"], "1.000")
            self.assertEqual(res_gt.highlights["Food Area"], "50.0%")

    def test_feature_projection_returns_artifact_and_reports_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "cifar10_vgg_bn_gap_v1.weights.h5"
            weights.write_bytes(b"w")
            p_file = passport_path(weights)
            p_file.write_text(json.dumps(_sample_cifar_passport()), encoding="utf-8")

            rng = np.random.default_rng(7)
            feats = rng.normal(size=(40, 8)).astype(np.float32)
            labels = np.repeat(np.arange(4), 10).astype(np.int64)
            names = ["airplane", "automobile", "bird", "cat"]
            feat_file = features_path(weights)
            save_features(feat_file, feats, labels, names, weights.name)

            progress_events: list[tuple[str, float | None]] = []
            tool = FeatureProjectionTool()
            doc = DocumentSnapshot(path=None, original=None, current=None)

            def fake_project(f: np.ndarray, method: str) -> np.ndarray:
                return f[:, :2].copy()

            with patch("forensics_app.tools.feature_projection.project", side_effect=fake_project) as mock_proj:
                result = tool.execute(
                    doc,
                    {
                        "weights_path": weights,
                        "mode": MODES[0],
                        "method": "t-SNE and UMAP",
                        "points": 20,
                    },
                    progress=lambda m, f: progress_events.append((m, f)),
                )

            self.assertEqual(mock_proj.call_count, 2)
            assert result is not None
            self.assertEqual(result.output_kind, "artifact")
            self.assertIsNone(result.image)
            self.assertEqual(len(result.artifacts), 1)
            artifact = result.artifacts[0]
            self.assertIsInstance(artifact, ResultArtifact)
            self.assertEqual(artifact.title, "Feature Projection — cifar10_vgg_bn_gap_v1")
            self.assertEqual(artifact.kind, "chart")
            self.assertIn("t-SNE and UMAP", artifact.subtitle)
            self.assertEqual(result.highlights, {"Points": "20", "Method": "t-SNE and UMAP"})
            self.assertTrue(any("Loading feature vectors" in m for m, _ in progress_events))
            self.assertTrue(any("Running t-SNE" in m for m, _ in progress_events))
            self.assertTrue(any("Running UMAP" in m for m, _ in progress_events))

    def test_clip_zero_shot_caches_bundle_and_returns_scores_and_highlights(self) -> None:
        fake_torch = _FakeTorch()

        def fake_processor(images=None, text=None, return_tensors="pt", padding=False):
            if images is not None:
                return _FakeBatch({"pixel_values": _FakeTensor([[1.0, 0.0]])})
            return _FakeBatch({"input_ids": text})

        class FakeCLIPModel:
            logit_scale = _FakeTensor(np.log(10.0))

            def get_image_features(self, **kwargs):
                return _FakeTensor([[1.0, 0.0]])

            def get_text_features(self, **kwargs):
                # Prompt 0 aligns with image [1, 0]; prompt 1 is orthogonal [0, 1].
                return SimpleNamespace(pooler_output=_FakeTensor([[1.0, 0.0], [0.0, 1.0]]))

        bundle = (FakeCLIPModel(), fake_processor, "cpu", fake_torch)
        progress_events: list[tuple[str, float | None]] = []

        tool = CLIPZeroShotTool()
        snap = _snapshot(24, 24)
        prompts = ["a photo of a cat.", "a photo of a dog."]

        with patch("forensics_app.tools.clip_zero_shot._load_clip_bundle", return_value=bundle) as mock_load:
            res1 = tool.execute(
                snap,
                {"prompts": prompts},
                progress=lambda m, f: progress_events.append((m, f)),
            )
            res2 = tool.execute(snap, {"prompts": prompts})

        mock_load.assert_called_once_with(CLIP_MODEL_NAME)
        self.assertIn(("clip", CLIP_MODEL_NAME), MODEL_CACHE.keys())
        assert res1 is not None and res2 is not None
        self.assertEqual(res1.output_kind, "analysis")
        self.assertIsNone(res1.image)
        self.assertEqual(res1.highlights["Best Match"], "a photo of a cat.")
        self.assertIsNotNone(res1.scores)
        assert res1.scores is not None
        self.assertEqual(list(res1.scores.keys()), prompts)
        self.assertGreater(res1.scores["a photo of a cat."], 0.99)
        self.assertAlmostEqual(sum(res1.scores.values()), 1.0, places=5)
        self.assertTrue(len(progress_events) >= 2)

    def test_clip_prompt_parsing_and_validation(self) -> None:
        self.assertEqual(parse_prompts("  cat \n\n dog  \n"), ["cat", "dog"])
        self.assertIsNotNone(_validate_prompts({"prompts": "only one line"}))
        self.assertIsNotNone(_validate_prompts({"prompts": "  \n   \n"}))
        self.assertIsNone(_validate_prompts({"prompts": "first\nsecond"}))


class CLIPMultilineDialogSmokeTest(unittest.TestCase):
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

    def test_clip_multiline_return_does_not_submit_early(self) -> None:
        field = FieldSpec(
            "prompts",
            "Candidate descriptions (one per line)",
            "multiline",
            default="a photo of a cat.\na photo of a dog.",
            validator=_validate_prompts,
        )
        dialog = ToolFormDialog(self.root, "CLIP zero-shot classification", [field], modal=False)
        try:
            text_widget = dialog._text_widgets["prompts"]
            text_widget.focus_force()
            self.root.update_idletasks()
            # Pressing Return inside multiline Text must NOT submit/destroy the dialog.
            ret = dialog._on_return()
            self.assertIsNone(ret)
            self.assertTrue(dialog.winfo_exists())
            self.assertIsNone(dialog.result)

            # Force submit (Ctrl/Cmd+Enter) validates and closes cleanly.
            dialog._on_force_submit()
            self.assertIsNotNone(dialog.result)
            self.assertEqual(
                parse_prompts(dialog.result["prompts"]),
                ["a photo of a cat.", "a photo of a dog."],
            )
        finally:
            if dialog.winfo_exists():
                dialog.destroy()


if __name__ == "__main__":
    unittest.main()
