"""Canny tools dialog"""

import tkinter as tk
from forensics_app.ui.dialogs import FieldSpec, ToolFormDialog


class CannyDialog:
    def __init__(self, parent: tk.Misc, title: str = "Canny edge detection") -> None:
        def validate(values):
            return None if 0 <= values["low"] < values["high"] <= 255 else "Low threshold must be below high threshold, both from 0 to 255."
        dialog = ToolFormDialog(parent, title, [FieldSpec("low", "Low threshold", "float", default="50", min_val=0, max_val=255), FieldSpec("high", "High threshold", "float", default="150", min_val=0, max_val=255), FieldSpec("sigma", "Sigma", "float", default="1.0", min_val=0.1, max_val=5.0)], validator=validate)
        self.result = (dialog.result["low"], dialog.result["high"], dialog.result["sigma"]) if dialog.result else None
