"""Canny tools dialog"""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk


class CannyDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.low_threshold: tk.StringVar
        self.high_threshold: tk.StringVar
        self.sigma: tk.StringVar
        self.result: tuple[float, float, float] | None = None

        super().__init__(parent, title="Canny edge detection")

    def body(self, master: tk.Misc) -> tk.Widget:
        self.low_threshold = tk.StringVar(value="50")  # value set the defaults
        self.high_threshold = tk.StringVar(value="150")
        self.sigma = tk.StringVar(value="1.0")
        frame = ttk.Frame(master, padding=10)
        frame.pack(fill="both", expand=True)

        # Low threshold decides which weak changes can still be part of an edge.
        ttk.Label(frame, text="Low threshold (0-255):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.low_threshold, width=10).grid(
            row=0, column=1, sticky="w", pady=(0, 10)
        )

        # High threshold decides which changes are strong enough to start an edge.
        ttk.Label(frame, text="High threshold (0-255):").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.high_threshold, width=10).grid(
            row=1, column=1, sticky="w", pady=(0, 10)
        )

        # Sigma controls the Gaussian blur used to reduce noise before finding edges.
        ttk.Label(frame, text="Sigma (0.1-5.0):").grid(
            row=2, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Entry(frame, textvariable=self.sigma, width=10).grid(
            row=2, column=1, sticky="w")

        return frame

    def validate(self) -> bool:  # Validation for values
        try:
            low_threshold = float(self.low_threshold.get())
            high_threshold = float(self.high_threshold.get())
            sigma = float(self.sigma.get())

            if not 0 <= low_threshold < high_threshold <= 255:
                raise ValueError

            if not 0.1 <= sigma <= 5.0:
                raise ValueError
        except ValueError:
            messagebox.showinfo(
                "Invalid input",
                "Low threshold must be below high threshold, both from 0 to 255.\n"
                "Sigma must be between 0.1 and 5.0.",
                parent=self,
            )
            return False

        return True

    def apply(self) -> None:

        self.result = (
            float(self.low_threshold.get()),
            float(self.high_threshold.get()),
            float(self.sigma.get()),
        )
