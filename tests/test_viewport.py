from __future__ import annotations

import tkinter as tk
import unittest

from PIL import Image

from forensics_app.ui.image_view import (
    ImageView,
    canvas_to_image_coords, clamp_zoom, compose_split_preview, compute_fit_zoom,
)
from forensics_app.ui.analysis_view import AnalysisView
from forensics_app.tools.base import ResultArtifact


class ViewportMathTests(unittest.TestCase):
    def test_fit_zoom_preserves_aspect_and_padding(self):
        self.assertAlmostEqual(compute_fit_zoom((100, 50), (224, 124)), 1.52)
        self.assertEqual(compute_fit_zoom((0, 4), (100, 100)), 1.0)

    def test_clamp_zoom(self):
        self.assertEqual(clamp_zoom(0), .1)
        self.assertEqual(clamp_zoom(30), 16)
        self.assertEqual(clamp_zoom(2), 2)

    def test_canvas_coordinates(self):
        self.assertEqual(canvas_to_image_coords((50, 50), (100, 100), (20, 20), 2, (0, 0)), (10, 10))
        self.assertIsNone(canvas_to_image_coords((0, 0), (100, 100), (20, 20), 2, (0, 0)))
        self.assertEqual(canvas_to_image_coords((60, 50), (100, 100), (20, 20), 2, (10, 0)), (10, 10))

    def test_split_composes_modes_and_sizes(self):
        original=Image.new("RGB",(4,2),(255,0,0)); current=Image.new("L",(2,2),128)
        result=compose_split_preview(original,current,.5)
        self.assertEqual(result.size,(2,2))
        self.assertEqual(result.mode,"RGBA")
        self.assertEqual(result.getpixel((0,0)),(255,0,0,255))
        self.assertEqual(result.getpixel((1,0)),(128,128,128,255))


class TkSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root=tk.Tk(); cls.root.withdraw()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk display unavailable: {exc}")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls,"root"):
            cls.root.destroy()

    def test_image_view_show(self):
        view=ImageView(self.root); view.pack(); view.show(Image.new("RGB",(16,16)),original=Image.new("RGB",(16,16),(2,3,4)))
        self.root.update_idletasks(); self.assertIsNotNone(view._photo); view.destroy()

    def test_analysis_view_artifacts(self):
        view=AnalysisView(self.root); view.pack()
        view.show_artifacts((ResultArtifact("Histogram",Image.new("RGB",(8,8)),promotable=True),),on_promote=lambda _a:None)
        self.root.update_idletasks(); self.assertEqual(view.heading.cget("text"),"Histogram"); view.destroy()


if __name__ == "__main__":
    unittest.main()
