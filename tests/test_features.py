import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from skimage import feature

from forensics_app.core import ImageDocument
from forensics_app.tools import build_tool_registry
from forensics_app.tools.corner_detection import CornerDetectionTool, _CornerDetectionDialog
from forensics_app.tools.descriptor_extraction import (
    DescriptorExtractionTool,
    _DescriptorExtractionDialog,
)


class FeatureToolTests(unittest.TestCase):
    def setUp(self):
        # A fixed texture gives both detectors real features without downloading images.
        pixels = np.random.default_rng(7).integers(0, 256, (193, 259, 3), dtype=np.uint8)
        self.document = ImageDocument()
        self.document.current = Image.fromarray(pixels)

    def run_corners(self, method, threshold=0.1, output="Corners on image"):
        with patch("forensics_app.tools.corner_detection._CornerDetectionDialog") as dialog:
            dialog.return_value.result = (method, threshold, output)
            return CornerDetectionTool().run(None, self.document)

    def run_descriptors(self, method, parameters):
        with patch("forensics_app.tools.descriptor_extraction._DescriptorExtractionDialog") as dialog:
            dialog.return_value.result = (method, parameters)
            return DescriptorExtractionTool().run(None, self.document)

    def assert_overlay(self, result, original):
        self.assertEqual(self.document.current.tobytes(), original)
        self.assertEqual(result.image.size, self.document.current.size)
        self.assertEqual(result.image.mode, "RGB")
        self.assertNotEqual(result.image.tobytes(), original)
        pixels = np.asarray(result.image)
        self.assertTrue(np.any(np.all(pixels == [255, 0, 0], axis=2)))
        # A gray background with red circles has equal green and blue channels.
        np.testing.assert_array_equal(pixels[:, :, 1], pixels[:, :, 2])

    def test_fast_and_harris_draw_corners_without_changing_document(self):
        original = self.document.current.tobytes()
        for method in ("FAST", "Harris"):
            with self.subTest(method=method):
                result = self.run_corners(method)
                self.assertGreater(result.details["Corners"], 0)
                self.assert_overlay(result, original)

    def test_higher_peak_threshold_removes_weak_corners(self):
        for method in ("FAST", "Harris"):
            with self.subTest(method=method):
                low = self.run_corners(method, 0.01)
                high = self.run_corners(method, 0.9)
                self.assertLess(high.details["Corners"], low.details["Corners"])

    def test_fast_and_harris_can_display_unfiltered_response_maps(self):
        original = self.document.current.tobytes()
        for method in ("FAST", "Harris"):
            with self.subTest(method=method), patch(
                "forensics_app.tools.corner_detection.feature.corner_peaks"
            ) as peaks:
                result = self.run_corners(method, None, "Response map")
                peaks.assert_not_called()
                self.assertEqual(result.details["Output"], "Response map")
                self.assertNotIn("Peak threshold", result.details)
                self.assertEqual(result.image.size, self.document.current.size)
                pixels = np.asarray(result.image)
                self.assertTrue(np.any(pixels[:, :, 1] != pixels[:, :, 2]))
                self.assertEqual(self.document.current.tobytes(), original)

    def test_response_map_is_available_even_without_corners(self):
        self.document.current = Image.new("RGB", (64, 64), "black")
        for method in ("FAST", "Harris"):
            with self.subTest(method=method):
                result = self.run_corners(method, None, "Response map")
                self.assertIsNotNone(result.image)
                self.assertEqual(result.image.size, (64, 64))

    def test_response_colors_cover_negative_and_positive_values(self):
        # Harris responses can be negative and need their own display range.
        response = np.zeros((60, 90))
        response[:, :30] = -5
        response[:, 60:] = 10
        output = np.asarray(CornerDetectionTool()._visualize(response))
        colors = {tuple(output[30, column]) for column in (15, 45, 75)}
        self.assertEqual(len(colors), 3)

    def test_orb_extracts_descriptors_with_configured_limit(self):
        original = self.document.current.tobytes()
        result = self.run_descriptors("ORB", {"n_keypoints": 25})
        count = result.details["Keypoints"]
        self.assertGreater(count, 0)
        self.assertLessEqual(count, 25)
        self.assertEqual(result.details["Descriptor shape"], (count, 256))
        self.assert_overlay(result, original)

    def test_sift_uses_selected_parameters_and_extracts_descriptors(self):
        parameters = {"n_octaves": 3, "n_scales": 2, "sigma_min": 1.4}
        original = self.document.current.tobytes()
        with patch(
            "forensics_app.tools.descriptor_extraction.feature.SIFT", wraps=feature.SIFT
        ) as extractor:
            result = self.run_descriptors("SIFT", parameters)
            extractor.assert_called_once_with(**parameters)
        count = result.details["Keypoints"]
        self.assertGreater(count, 0)
        self.assertEqual(result.details["Descriptor shape"], (count, 128))
        self.assert_overlay(result, original)

    def test_flat_image_reports_no_features(self):
        self.document.current = Image.new("RGB", (64, 64), "black")
        for method in ("FAST", "Harris"):
            with self.subTest(method=method):
                result = self.run_corners(method)
                self.assertEqual(result.details["Corners"], 0)
                self.assertIsNone(result.image)
        for method, parameters in (("ORB", {"n_keypoints": 200}), ("SIFT", {})):
            with self.subTest(method=method):
                result = self.run_descriptors(method, parameters)
                self.assertEqual(result.details["Keypoints"], 0)
                self.assertIsNone(result.image)

    def test_grayscale_and_rgba_images_are_supported(self):
        original_image = self.document.current
        for mode in ("L", "RGBA"):
            with self.subTest(mode=mode):
                self.document.current = original_image.convert(mode)
                self.assertGreater(self.run_corners("FAST").details["Corners"], 0)
                result = self.run_descriptors("ORB", {"n_keypoints": 20})
                self.assertGreater(result.details["Keypoints"], 0)

    def test_tiny_image_has_a_clear_message(self):
        self.document.current = Image.new("RGB", (2, 2))
        for method in ("ORB", "SIFT"):
            with self.subTest(method=method):
                result = self.run_descriptors(method, {})
                self.assertIsNone(result.image)
                self.assertIn("at least 7 x 7", result.message)

    def test_cancel_does_not_change_document(self):
        original = self.document.current.tobytes()
        for module, tool in (
            ("corner_detection._CornerDetectionDialog", CornerDetectionTool()),
            ("descriptor_extraction._DescriptorExtractionDialog", DescriptorExtractionTool()),
        ):
            with self.subTest(tool=tool.tool_id), patch(f"forensics_app.tools.{module}") as dialog:
                dialog.return_value.result = None
                self.assertIsNone(tool.run(None, self.document))
                self.assertEqual(self.document.current.tobytes(), original)

    def test_features_are_registered(self):
        tools = {tool.tool_id: tool for tool in build_tool_registry().all()}
        self.assertIsInstance(tools["corner_detection"], CornerDetectionTool)
        self.assertIsInstance(tools["descriptor_extraction"], DescriptorExtractionTool)


class FeatureDialogTests(unittest.TestCase):
    def test_corner_threshold_validation(self):
        dialog = Mock()
        dialog.method.get.return_value = "FAST"
        dialog.output.get.return_value = "Corners on image"
        with patch("forensics_app.tools.corner_detection.messagebox.showinfo"):
            for value in ("0", "0.1", "1", "-0.1", "1.1", "nan", "inf", "-inf", "", "text"):
                with self.subTest(value=value):
                    dialog.threshold.get.return_value = value
                    self.assertEqual(
                        _CornerDetectionDialog.validate(dialog), value in ("0", "0.1", "1")
                    )

    def test_corner_choices_and_disabled_threshold(self):
        dialog = Mock()
        dialog.method.get.return_value = "Harris"
        dialog.output.get.return_value = "Response map"
        dialog.threshold.get.return_value = "unused"
        with patch("forensics_app.tools.corner_detection.messagebox.showinfo"):
            self.assertTrue(_CornerDetectionDialog.validate(dialog))
            _CornerDetectionDialog.apply(dialog)
            self.assertEqual(dialog.result, ("Harris", None, "Response map"))
            dialog.threshold.get.assert_not_called()
            dialog.output.get.return_value = "invalid"
            self.assertFalse(_CornerDetectionDialog.validate(dialog))
            dialog.output.get.return_value = "Response map"
            dialog.method.get.return_value = "invalid"
            self.assertFalse(_CornerDetectionDialog.validate(dialog))

    def test_descriptor_parameter_ranges(self):
        dialog = Mock()
        dialog.method.get.return_value = "ORB"
        dialog.n_octaves.get.return_value = "unused"
        with patch("forensics_app.tools.descriptor_extraction.messagebox.showinfo"):
            for value in ("1", "200", "1000", "0", "-1", "1.5", "nan", "inf", "", "text"):
                with self.subTest(keypoints=value):
                    dialog.n_keypoints.get.return_value = value
                    self.assertEqual(
                        _DescriptorExtractionDialog.validate(dialog), value in ("1", "200", "1000")
                    )

            dialog.method.get.return_value = "SIFT"
            dialog.n_octaves.get.return_value = "3"
            dialog.n_scales.get.return_value = "2"
            for value in ("1", "1.6", "0.999", "0", "-1", "nan", "inf", "-inf", "1e309", "", "text"):
                with self.subTest(sigma=value):
                    dialog.sigma_min.get.return_value = value
                    self.assertEqual(
                        _DescriptorExtractionDialog.validate(dialog), value in ("1", "1.6")
                    )
            dialog.sigma_min.get.return_value = "1.6"
            for field in (dialog.n_octaves, dialog.n_scales):
                for value in ("1", "3", "8", "0", "-1", "1.5", "nan", "inf", "", "text"):
                    with self.subTest(field=field, value=value):
                        field.get.return_value = value
                        self.assertEqual(
                            _DescriptorExtractionDialog.validate(dialog), value in ("1", "3", "8")
                        )
                field.get.return_value = "3"

            dialog.method.get.return_value = "invalid"
            self.assertFalse(_DescriptorExtractionDialog.validate(dialog))

    def test_descriptor_apply_reads_only_selected_parameters(self):
        dialog = Mock()
        dialog.method.get.return_value = "ORB"
        dialog.n_keypoints.get.return_value = "200"
        _DescriptorExtractionDialog.apply(dialog)
        self.assertEqual(dialog.result, ("ORB", {"n_keypoints": 200}))
        dialog.n_octaves.get.assert_not_called()
        dialog.n_scales.get.assert_not_called()
        dialog.sigma_min.get.assert_not_called()

        dialog.method.get.return_value = "SIFT"
        dialog.n_octaves.get.return_value = "8"
        dialog.n_scales.get.return_value = "3"
        dialog.sigma_min.get.return_value = "1.6"
        dialog.n_keypoints.get.reset_mock()
        _DescriptorExtractionDialog.apply(dialog)
        self.assertEqual(
            dialog.result, ("SIFT", {"n_octaves": 8, "n_scales": 3, "sigma_min": 1.6})
        )
        dialog.n_keypoints.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
