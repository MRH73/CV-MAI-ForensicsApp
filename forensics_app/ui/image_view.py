"""Interactive image viewport for forensic inspection."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Any, Callable, Sequence

from PIL import Image, ImageTk

try:
    from forensics_app.ui.theme import COLORS, get_fonts
except ImportError:
    COLORS = {
        "bg_canvas": "#14171C", "bg_surface": "#1C2026", "bg_elevated": "#242933",
        "bg_hover": "#2D3440", "border_subtle": "#303642", "text_primary": "#E6EAF0",
        "text_secondary": "#9AA4B2", "text_muted": "#636D7A", "accent_primary": "#3B82F6",
        "accent_hover": "#2563EB", "success": "#22C55E", "warning": "#F59E0B",
        "danger": "#EF4444", "info": "#38BDF8",
    }
    get_fonts = None

if TYPE_CHECKING:
    from forensics_app.tools.base import LegendItem


def compute_fit_zoom(image_size: tuple[int, int], canvas_size: tuple[int, int], padding: int = 24) -> float:
    iw, ih = image_size
    cw, ch = canvas_size
    if iw <= 0 or ih <= 0:
        return 1.0
    return max(0.01, min(max(cw - 2 * padding, 1) / iw, max(ch - 2 * padding, 1) / ih))


def clamp_zoom(zoom: float, min_zoom: float = 0.1, max_zoom: float = 16.0) -> float:
    return min(max(float(zoom), min_zoom), max_zoom)


def canvas_to_image_coords(canvas_xy: tuple[float, float], canvas_size: tuple[int, int], image_size: tuple[int, int], zoom: float, pan_offset: tuple[float, float]) -> tuple[int, int] | None:
    cw, ch = canvas_size
    iw, ih = image_size
    x, y = canvas_xy
    left = (cw - iw * zoom) / 2 + pan_offset[0]
    top = (ch - ih * zoom) / 2 + pan_offset[1]
    ix, iy = math.floor((x - left) / zoom), math.floor((y - top) / zoom)
    return (ix, iy) if 0 <= ix < iw and 0 <= iy < ih else None


def compose_split_preview(original: Image.Image, current: Image.Image, split_ratio: float) -> Image.Image:
    size = current.size
    base = original.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    right = current.convert("RGBA")
    cut = round(size[0] * min(max(split_ratio, 0.0), 1.0))
    base.paste(right.crop((cut, 0, size[0], size[1])), (cut, 0))
    return base


def image_split_canvas_x(canvas_size: tuple[int, int], image_size: tuple[int, int], zoom: float,
                         pan_offset: tuple[float, float], split_ratio: float) -> int:
    cw, _ = canvas_size
    iw, _ = image_size
    cx = (cw - iw * zoom) / 2 + pan_offset[0]
    return round(cx + round(iw * split_ratio) * zoom)


class ImageView(ttk.Frame):
    def __init__(self, parent: tk.Misc, *, on_open_request: Callable[[], None] | None = None,
                 on_pixel_hover: Callable[[dict[str, Any] | None], None] | None = None,
                 quick_actions: Sequence[tuple[str, Callable[[], None]]] = ()) -> None:
        super().__init__(parent, padding=4)
        self.on_open_request = on_open_request
        self.on_pixel_hover = on_pixel_hover
        self.quick_actions = tuple(quick_actions)
        self._source: Image.Image | None = None
        self._original: Image.Image | None = None
        self._legend: tuple[LegendItem, ...] = ()
        self._photo: ImageTk.PhotoImage | None = None
        self._zoom = 1.0
        self._fit_zoom = 1.0
        self._fit_mode = True
        self._pan = (0.0, 0.0)
        self._drag = None
        self._split_ratio = .5
        self._busy = ""
        self._peek = False
        self._destroyed = False
        self._empty_widgets: list[tk.Widget] = []
        self.toolbar = ttk.Frame(self, style="Toolbar.TFrame")
        self.toolbar.pack(fill="x", pady=(0, 4))
        ttk.Button(self.toolbar, text="Fit", style="Ghost.TButton", command=self.fit).pack(side="left")
        ttk.Button(self.toolbar, text="100%", style="Ghost.TButton", command=self.one_to_one).pack(side="left", padx=3)
        ttk.Button(self.toolbar, text="−", width=3, style="Ghost.TButton", command=lambda: self._set_zoom(self._zoom / 1.25)).pack(side="left")
        self.zoom_label = ttk.Label(self.toolbar, text="100%", width=7, anchor="center", style="Muted.TLabel")
        self.zoom_label.pack(side="left")
        ttk.Button(self.toolbar, text="+", width=3, style="Ghost.TButton", command=lambda: self._set_zoom(self._zoom * 1.25)).pack(side="left")
        self.compare = ttk.Combobox(self.toolbar, values=("Off", "Split", "Original"), state="disabled", width=10, style="Dark.TCombobox")
        self.compare.set("Off")
        self.compare.pack(side="right")
        self.compare.bind("<<ComboboxSelected>>", lambda _e: self._render())
        self.canvas = tk.Canvas(self, background=COLORS["bg_canvas"], borderwidth=0, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.telemetry = ttk.Label(self, text="No image", anchor="w", style="Muted.TLabel")
        self.telemetry.pack(fill="x", pady=(4, 0))
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Double-Button-1>", self._toggle_zoom)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.15))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1 / 1.15))
        self.bind_all("<KeyPress-space>", self._space_down, add="+")
        self.bind_all("<KeyRelease-space>", self._space_up, add="+")
        self.bind("<Destroy>", self._on_destroy, add="+")
        self.show(None)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            self._destroyed = True

    def set_open_handler(self, cb): self.on_open_request = cb
    def set_quick_actions(self, actions): self.quick_actions = tuple(actions); self._render()
    def set_pixel_hover_handler(self, cb): self.on_pixel_hover = cb
    def set_busy(self, busy: bool, message: str = "") -> None: self._busy = message if busy else ""; self._render()

    def show(self, image: Image.Image | None, *, original: Image.Image | None = None, legend: tuple[LegendItem, ...] = ()) -> None:
        self._source, self._original, self._legend = image, original, tuple(legend)
        can_compare = (original is not None and image is not None and
                       (original.size != image.size or original.mode != image.mode or original.tobytes() != image.tobytes()))
        self.compare.configure(state="readonly" if can_compare else "disabled")
        if not can_compare: self.compare.set("Off")
        self._pan = (0.0, 0.0)
        if image is not None: self.fit()
        else: self._render()

    def fit(self):
        if self._source is not None:
            self._fit_zoom = compute_fit_zoom(self._source.size, (max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)))
            self._zoom = self._fit_zoom; self._fit_mode = True; self._pan = (0.0, 0.0)
        self._render()

    def one_to_one(self): self._zoom = 1.0; self._fit_mode = False; self._pan = (0.0, 0.0); self._render()
    def _set_zoom(self, z): self._zoom = clamp_zoom(z); self._fit_mode = False; self._render()
    def _zoom_at(self, x, y, factor):
        if self._source is None: return
        before = canvas_to_image_coords((x, y), self._canvas_size(), self._source.size, self._zoom, self._pan)
        self._zoom = clamp_zoom(self._zoom * factor)
        self._fit_mode = False
        if before:
            cw, ch = self._canvas_size(); iw, ih = self._source.size
            self._pan = (x - (cw-iw*self._zoom)/2 - before[0]*self._zoom, y-(ch-ih*self._zoom)/2-before[1]*self._zoom)
        self._render()
    def _wheel(self, e): self._zoom_at(e.x, e.y, 1.15 if e.delta > 0 else 1/1.15)
    def _canvas_size(self): return max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
    def _on_resize(self, _e):
        if self._fit_mode and self._source is not None:
            self._fit_zoom = compute_fit_zoom(self._source.size, self._canvas_size())
            self._zoom = self._fit_zoom
        self.after_idle(self._render)
    def _toggle_zoom(self, _e): self.fit() if abs(self._zoom - 1.0) <= 0.02 else self.one_to_one()
    def _space_down(self, e):
        if self._destroyed or isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, ttk.Spinbox, tk.Spinbox)) or self._original is None: return
        try:
            if not self.winfo_exists() or not self.winfo_ismapped(): return
        except tk.TclError:
            return
        self._peek = True; self._render()
    def _space_up(self, e):
        if self._destroyed or isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, ttk.Spinbox, tk.Spinbox)) or self._original is None: return
        try:
            if not self.winfo_exists() or not self.winfo_ismapped(): return
        except tk.TclError:
            return
        self._peek = False; self._render()
    def _press(self, e):
        if self._source is None: return
        if self.compare.get() == "Split" and abs(e.x-self._split_x()) < 12: self._drag = ("split", e.x); return
        self._drag = ("pan", e.x, e.y, *self._pan)
    def _motion(self, e):
        if not self._drag: return
        if self._drag[0] == "split":
            iw=self._source.width; cx=(self._canvas_size()[0]-iw*self._zoom)/2+self._pan[0]
            self._split_ratio = min(.95, max(.05, (e.x-cx)/max(iw*self._zoom,1))); self._render()
        else:
            self._fit_mode=False
            self._pan=(self._drag[3]+e.x-self._drag[1], self._drag[4]+e.y-self._drag[2]); self._render(active=True)
    def _release(self, _e): self._drag=None; self._render()
    def _split_x(self):
        if self._source is None: return round(self._canvas_size()[0]*self._split_ratio)
        return image_split_canvas_x(self._canvas_size(),self._source.size,self._zoom,self._pan,self._split_ratio)
    def _hover(self, e):
        if self._source is None: return
        pt=canvas_to_image_coords((e.x,e.y),self._canvas_size(),self._source.size,self._zoom,self._pan)
        if pt is None: self.telemetry.configure(text=f"{self._source.width} × {self._source.height}   {self._source.mode}   {self._zoom*100:.0f}%"); val=None
        else:
            px=self._source.getpixel(pt); val=px
            label=f"RGBA{px}" if self._source.mode=="RGBA" else (f"RGB{px}" if self._source.mode=="RGB" else f"{self._source.mode}({px})")
            self.telemetry.configure(text=f"x {pt[0]}, y {pt[1]}   {label}   {self._source.width} × {self._source.height}   {self._source.mode}   {self._zoom*100:.0f}%")
        if self.on_pixel_hover: self.on_pixel_hover(None if pt is None else {"x":pt[0],"y":pt[1],"value":val,"mode":self._source.mode})

    def _render(self, active=False):
        for widget in self._empty_widgets:
            try: widget.destroy()
            except tk.TclError: pass
        self._empty_widgets.clear()
        self.canvas.delete("all"); w,h=self._canvas_size()
        self.zoom_label.configure(text=f"{self._zoom*100:.0f}%")
        if self._source is None:
            self._photo=None
            self.canvas.create_rectangle(w*.18,h*.2,w*.82,h*.82,fill=COLORS["bg_surface"],outline=COLORS["border_subtle"],width=1)
            self.canvas.create_text(w/2,h*.35,text="Evidence Viewport",fill=COLORS["text_primary"],font=("TkDefaultFont",18,"bold"))
            self.canvas.create_text(w/2,h*.45,text="Open an image to begin forensic inspection",fill=COLORS["text_secondary"])
            b=ttk.Button(self.canvas,text="Open Evidence Image",command=lambda:self.on_open_request and self.on_open_request())
            self.canvas.create_window(w/2,h*.57,window=b)
            self._empty_widgets.append(b)
            self.canvas.create_text(w/2,h*.67,text="Ctrl+O  /  Cmd+O",fill=COLORS["text_muted"])
            for i,(label,cb) in enumerate(self.quick_actions):
                action=ttk.Button(self.canvas,text=label,command=cb)
                self.canvas.create_window(w/2,h*.75+i*30,window=action); self._empty_widgets.append(action)
            self.telemetry.configure(text="No image loaded")
        else:
            src=self._original if self._peek and self._original else (self._original if self.compare.get()=="Original" and self._original else self._source)
            split_active = self.compare.get()=="Split" and self._original is not None and not self._peek
            if split_active: src=compose_split_preview(self._original,self._source,self._split_ratio)
            iw,ih=src.size
            cx=(w-iw*self._zoom)/2+self._pan[0]; cy=(h-ih*self._zoom)/2+self._pan[1]
            # Crop before resampling when zoomed: only render the visible source rectangle.
            x0=max(0,int((-cx)/self._zoom)); y0=max(0,int((-cy)/self._zoom)); x1=min(iw,int((w-cx)/self._zoom)+1); y1=min(ih,int((h-cy)/self._zoom)+1)
            if x1>x0 and y1>y0:
                crop=src.crop((x0,y0,x1,y1)); resample=Image.Resampling.NEAREST if self._zoom>=2 else (Image.Resampling.BILINEAR if active else Image.Resampling.LANCZOS)
                preview=crop.resize((max(1,round(crop.width*self._zoom)),max(1,round(crop.height*self._zoom))),resample)
                self._photo=ImageTk.PhotoImage(preview); self.canvas.create_image(cx+x0*self._zoom,cy+y0*self._zoom,image=self._photo,anchor="nw")
            if split_active:
                self.canvas.create_line(self._split_x(),0,self._split_x(),h,fill=COLORS["accent_primary"],width=2)
                self.canvas.create_rectangle(12,10,82,32,fill=COLORS["bg_elevated"],outline=COLORS["border_subtle"])
                self.canvas.create_text(47,21,text="Original",fill=COLORS["text_primary"])
                self.canvas.create_rectangle(w-92,10,w-12,32,fill=COLORS["bg_elevated"],outline=COLORS["border_subtle"])
                self.canvas.create_text(w-52,21,text="Processed",fill=COLORS["text_primary"])
            if self._legend:
                y=14
                max_width=max((len(item.label) for item in self._legend),default=0)*8+48
                self.canvas.create_rectangle(8,8,16+max_width,16+21*len(self._legend),fill=COLORS["bg_elevated"],outline=COLORS["border_subtle"])
                for item in self._legend:
                    self.canvas.create_rectangle(14,y,26,y+12,fill=item.color,outline="")
                    self.canvas.create_text(33,y+6,text=item.label,anchor="w",fill=COLORS["text_primary"]); y+=21
            if self._busy:
                self.canvas.create_rectangle(w*.3,h*.43,w*.7,h*.57,fill=COLORS["bg_elevated"],outline=COLORS["border_subtle"])
                self.canvas.create_text(w/2,h/2,text=self._busy,fill=COLORS["text_primary"])
            self.telemetry.configure(text=f"{iw} × {ih}   {src.mode}   {self._zoom*100:.0f}%")
