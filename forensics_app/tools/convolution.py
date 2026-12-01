"""Tool that applies convolution to an image."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


class _ConvolutionDialog(simpledialog.Dialog):

    def __init__(self, parent: tk.Misc, image_size: tuple[int, int]) -> None:
        self.image_width, self.image_height = image_size

        self.mode: tk.StringVar
        self.direction: tk.StringVar
        self.length: tk.StringVar
        self.height: tk.StringVar
        self.width: tk.StringVar
        self.result: tuple[int, int] | None

        super().__init__(parent, title="Convolution")

    def body(self, master: tk.Misc) -> tk.Widget:

        self.mode = tk.StringVar(value="basic")  # basic / custom
        self.direction = tk.StringVar(value="horizontal")  # horizontal / vertical / 2d
        self.length = tk.StringVar(value="3")
        self.height = tk.StringVar(value="3")
        self.width = tk.StringVar(value="3")

        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Basic Mode
        basic_rb = ttk.Radiobutton(
            frame,
            text="Basic Mode",
            variable=self.mode,
            value="basic",
            command=self._update_states
        )
        basic_rb.grid(row=0, column=0, sticky="w")

        basic_frame = ttk.LabelFrame(frame, labelwidget=basic_rb, padding=2)
        basic_frame.grid(row=1, column=0, sticky="ew", pady=(0, 15))

        # First input (Direction)
        ttk.Label(basic_frame, text="Direction:").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=2
        )

        self.combo_direction = ttk.Combobox(
            basic_frame,
            textvariable=self.direction,
            values=["horizontal", "vertical", "2d"],
            state="readonly",
            width=12
        )
        self.combo_direction.grid(row=0, column=1, sticky="w", pady=5)

        # Second input (Kernel Length)
        ttk.Label(basic_frame, text="Kernel Length (odd integer):").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.entry_length = ttk.Entry(basic_frame, textvariable=self.length, width=8)
        self.entry_length.grid(row=1, column=1, sticky="w", pady=5)

        # Custom Mode
        custom_rb = ttk.Radiobutton(
            frame,
            text="Custom Mode",
            variable=self.mode,
            value="custom",
            command=self._update_states
        )
        custom_rb.grid(row=2, column=0, sticky="w")

        custom_frame = ttk.LabelFrame(frame, labelwidget=custom_rb, padding=2)
        custom_frame.grid(row=3, column=0, sticky="ew")

        # First input (Height)
        ttk.Label(custom_frame, text="Height/Rows (odd integer):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.entry_height = ttk.Entry(custom_frame, textvariable=self.height, width=8)
        self.entry_height.grid(row=0, column=1, sticky="w", pady=5)

        # Second input (Width)
        ttk.Label(custom_frame, text="Width/Columns (odd integer):").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=5
        )
        self.entry_width = ttk.Entry(custom_frame, textvariable=self.width, width=8)
        self.entry_width.grid(row=1, column=1, sticky="w", pady=5)

        self._update_states()

        return frame

    def _update_states(self) -> None:
        if self.mode.get() == "basic":
            self.combo_direction.config(state="readonly")
            self.entry_length.config(state="normal")
            self.entry_height.config(state="disabled")
            self.entry_width.config(state="disabled")
        else:
            self.combo_direction.config(state="disabled")
            self.entry_length.config(state="disabled")
            self.entry_height.config(state="normal")
            self.entry_width.config(state="normal")

    def validate(self) -> bool:
        try:
            if self.mode.get() == "basic":
                n = int(self.length.get())
                direction = self.direction.get()

                if direction == "horizontal":
                    h, w = 1, n
                elif direction == "vertical":
                    h, w = n, 1
                else:  # 2d
                    h, w = n, n
            else:
                h, w = int(self.height.get()), int(self.width.get())
        except ValueError:
            message = "Kernel dimensions must be positive odd integers."
        else:
            if h <= 0 or w <= 0 or h % 2 == 0 or w % 2 == 0:
                message = "Kernel dimensions must be positive odd integers."
            elif h > self.image_height or w > self.image_width:
                message = (
                    "Kernel dimensions cannot be larger than "
                    "the image dimensions."
                )
            else:
                return True

        messagebox.showinfo(
            "Invalid Input",
            message,
            parent=self,
        )
        return False

    def apply(self) -> None:
        if self.mode.get() == "basic":
            n = int(self.length.get())
            direction = self.direction.get()

            if direction == "horizontal":
                shape = (1, n)
            elif direction == "vertical":
                shape = (n, 1)
            else:  # 2d
                shape = (n, n)
        else:
            shape = (int(self.height.get()), int(self.width.get()))

        self.result = shape


class ConvolutionTool(ForensicsTool):
    tool_id = "convolution"
    title = "Convolution"
    category = "Convolution"
    description = "Apply convolution kernel to the image"

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        # MainWindow checks that an image is loaded before running this tool.
        assert document.current is not None

        dialog = _ConvolutionDialog(parent, document.current.size)

        if dialog.result is None:
            return None

        height, width = dialog.result

        mask = np.ones((height, width)) / (height * width)
        output = convolve(np.asarray(document.current), mask, axes=(0, 1))
        output = Image.fromarray(output)

        return ToolResult(
            image=output,
            message="Applied convolution kernel",
            details={"kernel": dialog.result}
        )
