from __future__ import annotations

import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image

from forensics_app.ui.image_view import (
    ImageView,
    canvas_to_image_coords, clamp_zoom, compose_split_preview, compute_fit_zoom, image_split_canvas_x,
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

    def test_split_canvas_seam_tracks_image(self):
        self.assertEqual(image_split_canvas_x((300, 200), (100, 50), 2, (10, -5), .5), 160)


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
        self.root.update_idletasks(); self.assertIsNotNone(view._photo)
        view._fit_mode=True; view._zoom=.4; view._on_resize(None); self.assertGreater(view._zoom,.4)
        view._toggle_zoom(None); self.assertEqual(view._zoom,1.0)
        view.fit(); self.assertNotEqual(view._zoom,1.0); view._toggle_zoom(None); self.assertEqual(view._zoom,1.0)
        view._hover(type("Event",(),{"x":-20,"y":-20})())
        self.assertIn("16 × 16",view.telemetry.cget("text"))
        view.show(None); self.assertEqual(view.telemetry.cget("text"),"No image loaded")
        old=view._empty_widgets[0]; view._render(); self.assertFalse(old.winfo_exists())
        view.destroy()
        event=type("Event",(),{"widget":self.root})()
        view._space_down(event); view._space_up(event)

    def test_space_peek_overrides_split_and_is_safe_after_destroy(self):
        view=ImageView(self.root); view.pack()
        original=Image.new("RGB",(8,8),(255,0,0)); current=Image.new("RGB",(8,8),(0,0,255))
        view.show(current,original=original); view.compare.set("Split"); view._peek=True
        with patch("forensics_app.ui.image_view.compose_split_preview", side_effect=AssertionError("split should be suppressed")):
            view._render()
        texts=[view.canvas.itemcget(item,"text") for item in view.canvas.find_all()
               if view.canvas.type(item)=="text"]
        self.assertNotIn("Processed",texts)
        self.assertEqual(len([item for item in view.canvas.find_all() if view.canvas.type(item)=="line"]),0)
        view.destroy()
        event=type("Event",(),{"widget":self.root})()
        view._space_down(event); view._space_up(event)

    def test_analysis_view_artifacts(self):
        view=AnalysisView(self.root); view.pack()
        view.show_artifacts((ResultArtifact("Histogram",Image.new("RGB",(8,8)),promotable=True),),on_promote=lambda _a:None)
        self.root.update_idletasks(); self.assertEqual(view.heading.cget("text"),"Histogram")
        view.clear(); view.show_artifacts((ResultArtifact("Feature / Matches",Image.new("RGB",(8,8))),))
        self.root.update_idletasks(); self.assertEqual(view.heading.cget("text"),"Feature / Matches")
        self.assertEqual(str(view.viewer.winfo_manager()), "pack")
        self.assertEqual(str(view.actions.winfo_manager()), "pack"); view.destroy()


if __name__ == "__main__":
    unittest.main()
