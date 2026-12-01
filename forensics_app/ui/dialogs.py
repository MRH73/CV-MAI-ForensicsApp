"""Standardized Precision Forensic Darkroom form dialog framework."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, Callable, Literal, Sequence

from forensics_app.core.formats import OPEN_TYPES
from .theme import COLORS, apply_theme, get_fonts

FieldKind = Literal["int", "float", "str", "choice", "file", "folder", "multiline", "bool"]


@dataclass(frozen=True)
class FieldSpec:
    """Declarative specification for one input field in :class:`ToolFormDialog`."""

    name: str
    label: str
    kind: FieldKind
    default: Any = ""
    choices: tuple[str, ...] = ()
    min_val: float | None = None
    max_val: float | None = None
    exclusive_min: bool = False
    exclusive_max: bool = False
    required: bool = True
    must_exist: bool = False
    filetypes: list[tuple[str, str]] | None = None
    hint: str = ""
    width: int | None = None
    height: int = 8
    enabled_when: Callable[[dict[str, Any]], bool] | None = None
    validator: Callable[[dict[str, Any]], str | None] | None = None
    readonly: bool = True


def _check_bounds(field: FieldSpec, value: int | float) -> str | None:
    if field.min_val is not None:
        if field.exclusive_min:
            if not value > field.min_val:
                return f"{field.label} must be greater than {field.min_val}."
        elif not value >= field.min_val:
            return f"{field.label} must be at least {field.min_val}."

    if field.max_val is not None:
        if field.exclusive_max:
            if not value < field.max_val:
                return f"{field.label} must be less than {field.max_val}."
        elif not value <= field.max_val:
            return f"{field.label} must be at most {field.max_val}."

    return None


def validate_field_values(
    fields: Sequence[FieldSpec],
    raw_values: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and coerce *raw_values* according to *fields*.

    Returns ``(parsed_values, None)`` when valid, or ``(None, error_message)``
    on the first validation error. Disabled fields (whose ``enabled_when``
    returns ``False``) are skipped and recorded as ``None``.
    """
    parsed: dict[str, Any] = {}
    enabled_fields: list[FieldSpec] = []

    for field in fields:
        eval_context = {**raw_values, **parsed}
        if field.enabled_when is not None and not field.enabled_when(eval_context):
            parsed[field.name] = None
            continue

        enabled_fields.append(field)
        raw = raw_values.get(field.name, field.default)

        if field.kind == "bool":
            if isinstance(raw, bool):
                parsed[field.name] = raw
            elif isinstance(raw, str):
                parsed[field.name] = raw.strip().lower() in {"1", "true", "yes", "on"}
            else:
                parsed[field.name] = bool(raw)
            continue

        if field.kind == "int":
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                if not field.required:
                    parsed[field.name] = None
                    continue
                return None, f"{field.label} is required."
            if isinstance(raw, bool):
                return None, f"{field.label} must be an integer."
            if isinstance(raw, int):
                int_val = raw
            else:
                try:
                    int_val = int(str(raw).strip())
                except ValueError:
                    return None, f"{field.label} must be an integer."
            bound_err = _check_bounds(field, int_val)
            if bound_err is not None:
                return None, bound_err
            parsed[field.name] = int_val
            continue

        if field.kind == "float":
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                if not field.required:
                    parsed[field.name] = None
                    continue
                return None, f"{field.label} is required."
            if isinstance(raw, bool):
                return None, f"{field.label} must be a number."
            try:
                float_val = float(raw) if isinstance(raw, (int, float)) else float(str(raw).strip())
            except ValueError:
                return None, f"{field.label} must be a number."
            if not math.isfinite(float_val):
                return None, f"{field.label} must be a finite number."
            bound_err = _check_bounds(field, float_val)
            if bound_err is not None:
                return None, bound_err
            parsed[field.name] = float_val
            continue

        if field.kind == "str":
            text = "" if raw is None else str(raw).strip()
            if field.required and not text:
                return None, f"{field.label} is required."
            parsed[field.name] = text
            continue

        if field.kind == "multiline":
            text = "" if raw is None else str(raw)
            if field.required and not text.strip():
                return None, f"{field.label} is required."
            parsed[field.name] = text
            continue

        if field.kind == "choice":
            text = "" if raw is None else str(raw).strip()
            if field.required and not text:
                return None, f"{field.label} is required."
            if field.choices and field.readonly and (text or field.required):
                if text not in field.choices:
                    return None, f"{field.label} must be one of: {', '.join(field.choices)}."
            parsed[field.name] = text
            continue

        if field.kind in ("file", "folder"):
            text = "" if raw is None else str(raw).strip()
            if field.required and not text:
                return None, f"{field.label} is required."
            if text and field.must_exist:
                target = Path(text)
                if field.kind == "file" and not target.is_file():
                    return None, f"{field.label}: file not found ({text})."
                if field.kind == "folder" and not target.is_dir():
                    return None, f"{field.label}: folder not found ({text})."
            parsed[field.name] = text
            continue

        return None, f"Unsupported field kind: {field.kind!r}."

    for field in enabled_fields:
        if field.validator is not None:
            err = field.validator(parsed)
            if err:
                return None, err

    return parsed, None


class ToolFormDialog(tk.Toplevel):
    """Darkroom-styled modal form built from :class:`FieldSpec` definitions."""

    def __init__(
        self,
        parent: tk.Misc,
        title: str,
        fields: Sequence[FieldSpec],
        *,
        description: str = "",
        submit_label: str = "Apply",
        cancel_label: str = "Cancel",
        extra_buttons: Sequence[tuple[str, Callable[[dict[str, Any]], None]]] = (),
        validator: Callable[[dict[str, Any]], str | None] | None = None,
        modal: bool = True,
    ) -> None:
        super().__init__(parent)
        self._parent = parent
        self._fields = tuple(fields)
        self._form_validator = validator
        self.result: dict[str, Any] | None = None

        self._vars: dict[str, tk.Variable] = {}
        self._text_widgets: dict[str, tk.Text] = {}
        self._field_controls: dict[str, list[tk.Widget]] = {}
        self._first_focus: tk.Widget | None = None

        self.title(title)
        self.resizable(True, True)
        self.withdraw()

        apply_theme(self)
        self._fonts = get_fonts(self)

        self._build_ui(
            title=title,
            description=description,
            submit_label=submit_label,
            cancel_label=cancel_label,
            extra_buttons=extra_buttons,
        )
        self._update_field_states()
        self._bind_events()

        self.transient(parent.winfo_toplevel())
        self.update_idletasks()
        req_w = max(self.winfo_reqwidth(), 440)
        req_h = max(self.winfo_reqheight(), 180)
        self.minsize(min(req_w, 420), min(req_h, 160))
        self._center_on_parent(req_w, req_h)
        self.deiconify()

        if self._first_focus is not None:
            try:
                self._first_focus.focus_set()
            except tk.TclError:
                pass

        if modal:
            try:
                self.grab_set()
            except tk.TclError:
                pass
            self.wait_window(self)

    def _build_ui(
        self,
        *,
        title: str,
        description: str,
        submit_label: str,
        cancel_label: str,
        extra_buttons: Sequence[tuple[str, Callable[[dict[str, Any]], None]]],
    ) -> None:
        outer = ttk.Frame(self, style="Surface.TFrame")
        outer.pack(fill="both", expand=True)

        # Header
        header = ttk.Frame(outer, style="Surface.TFrame", padding=(18, 14, 18, 8))
        header.pack(fill="x")
        ttk.Label(header, text=title, style="Title.TLabel").pack(anchor="w")
        if description:
            ttk.Label(
                header,
                text=description,
                style="Muted.TLabel",
                wraplength=480,
                justify="left",
            ).pack(anchor="w", pady=(4, 0))

        # Body form grid
        body = ttk.Frame(outer, style="Surface.TFrame", padding=(18, 8, 18, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        row_idx = 0
        for field in self._fields:
            controls: list[tk.Widget] = []
            self._field_controls[field.name] = controls

            if field.kind == "bool":
                bool_var = tk.BooleanVar(self, value=bool(field.default))
                self._vars[field.name] = bool_var
                bool_var.trace_add("write", self._on_field_change)

                cb = ttk.Checkbutton(
                    body,
                    text=field.label,
                    variable=bool_var,
                    style="Dark.TCheckbutton",
                )
                cb.grid(row=row_idx, column=0, columnspan=2, sticky="w", pady=(4, 2))
                controls.append(cb)
                if self._first_focus is None:
                    self._first_focus = cb
                row_idx += 1

                if field.hint:
                    ttk.Label(
                        body,
                        text=field.hint,
                        style="Caption.TLabel",
                        wraplength=460,
                        justify="left",
                    ).grid(row=row_idx, column=0, columnspan=2, sticky="w", padx=(22, 0), pady=(0, 6))
                    row_idx += 1
                continue

            if field.kind == "multiline":
                ttk.Label(body, text=f"{field.label}:", style="Body.TLabel").grid(
                    row=row_idx, column=0, columnspan=2, sticky="w", pady=(6, 4)
                )
                row_idx += 1

                text_frame = ttk.Frame(body, style="Surface.TFrame")
                text_frame.grid(row=row_idx, column=0, columnspan=2, sticky="nsew", pady=(0, 4))
                text_frame.columnconfigure(0, weight=1)
                text_frame.rowconfigure(0, weight=1)
                body.rowconfigure(row_idx, weight=1)

                text_widget = tk.Text(
                    text_frame,
                    width=field.width or 48,
                    height=field.height,
                    wrap="word",
                    background=COLORS["bg_elevated"],
                    foreground=COLORS["text_primary"],
                    insertbackground=COLORS["text_primary"],
                    selectbackground=COLORS["accent_primary"],
                    selectforeground="#FFFFFF",
                    relief="flat",
                    borderwidth=4,
                    highlightthickness=1,
                    highlightbackground=COLORS["border_subtle"],
                    highlightcolor=COLORS["accent_primary"],
                    font=self._fonts["body"],
                )
                default_text = "" if field.default is None else str(field.default)
                if default_text:
                    text_widget.insert("1.0", default_text)

                scrollbar = ttk.Scrollbar(
                    text_frame,
                    orient="vertical",
                    command=text_widget.yview,
                    style="Dark.Vertical.TScrollbar",
                )
                text_widget.configure(yscrollcommand=scrollbar.set)
                text_widget.grid(row=0, column=0, sticky="nsew")
                scrollbar.grid(row=0, column=1, sticky="ns")
                text_widget.bind("<KeyRelease>", self._on_field_change, add="+")
                text_widget.bind("<Control-Return>", self._on_force_submit)
                text_widget.bind("<Command-Return>", self._on_force_submit)

                self._text_widgets[field.name] = text_widget
                controls.append(text_widget)
                if self._first_focus is None:
                    self._first_focus = text_widget
                row_idx += 1

                if field.hint:
                    ttk.Label(
                        body,
                        text=field.hint,
                        style="Caption.TLabel",
                        wraplength=460,
                        justify="left",
                    ).grid(row=row_idx, column=0, columnspan=2, sticky="w", pady=(0, 6))
                    row_idx += 1
                continue

            # Standard two-column label + control row
            ttk.Label(body, text=f"{field.label}:", style="Body.TLabel").grid(
                row=row_idx, column=0, sticky="w", padx=(0, 12), pady=(5, 2)
            )

            default_str = "" if field.default is None else str(field.default)
            str_var = tk.StringVar(self, value=default_str)
            self._vars[field.name] = str_var
            str_var.trace_add("write", self._on_field_change)

            if field.kind == "choice":
                if not default_str and field.choices:
                    str_var.set(field.choices[0])
                combo = ttk.Combobox(
                    body,
                    textvariable=str_var,
                    values=field.choices,
                    state="readonly" if field.readonly else "normal",
                    width=field.width or 30,
                    style="Dark.TCombobox",
                )
                combo.grid(row=row_idx, column=1, sticky="ew", pady=(5, 2))
                combo.bind("<<ComboboxSelected>>", self._on_field_change, add="+")
                controls.append(combo)
                if self._first_focus is None:
                    self._first_focus = combo

            elif field.kind in ("file", "folder"):
                picker = ttk.Frame(body, style="Surface.TFrame")
                picker.grid(row=row_idx, column=1, sticky="ew", pady=(5, 2))
                picker.columnconfigure(0, weight=1)

                entry = ttk.Entry(
                    picker,
                    textvariable=str_var,
                    width=field.width or 30,
                    style="Dark.TEntry",
                )
                entry.grid(row=0, column=0, sticky="ew")

                browse_btn = ttk.Button(
                    picker,
                    text="Browse…",
                    style="Secondary.TButton",
                    command=lambda f=field, v=str_var: self._browse_path(f, v),
                )
                browse_btn.grid(row=0, column=1, padx=(8, 0))
                controls.extend([entry, browse_btn])
                if self._first_focus is None:
                    self._first_focus = entry

            else:
                entry = ttk.Entry(
                    body,
                    textvariable=str_var,
                    width=field.width or 30,
                    style="Dark.TEntry",
                )
                entry.grid(row=row_idx, column=1, sticky="ew", pady=(5, 2))
                controls.append(entry)
                if self._first_focus is None:
                    self._first_focus = entry

            row_idx += 1

            if field.hint:
                ttk.Label(
                    body,
                    text=field.hint,
                    style="Caption.TLabel",
                    wraplength=360,
                    justify="left",
                ).grid(row=row_idx, column=1, sticky="w", pady=(0, 6))
                row_idx += 1

        # Footer with inline error banner and action buttons
        ttk.Separator(outer, orient="horizontal", style="Dark.TSeparator").pack(fill="x")
        footer = ttk.Frame(outer, style="Surface.TFrame", padding=(18, 10, 18, 14))
        footer.pack(fill="x")

        self._error_var = tk.StringVar(self, value="")
        self._error_label = ttk.Label(
            footer,
            textvariable=self._error_var,
            style="Error.TLabel",
            wraplength=480,
            justify="left",
        )

        self._button_row = ttk.Frame(footer, style="Surface.TFrame")
        self._button_row.pack(fill="x")

        if extra_buttons:
            left_group = ttk.Frame(self._button_row, style="Surface.TFrame")
            left_group.pack(side="left")
            for idx, (label, callback) in enumerate(extra_buttons):
                btn = ttk.Button(
                    left_group,
                    text=label,
                    style="Secondary.TButton",
                    command=lambda cb=callback: self._run_extra_action(cb),
                )
                btn.pack(side="left", padx=(0 if idx == 0 else 8, 0))

        right_group = ttk.Frame(self._button_row, style="Surface.TFrame")
        right_group.pack(side="right")

        self._cancel_button = ttk.Button(
            right_group,
            text=cancel_label,
            style="Secondary.TButton",
            command=self._on_cancel,
        )
        self._cancel_button.pack(side="left", padx=(0, 8))

        self._submit_button = ttk.Button(
            right_group,
            text=submit_label,
            style="Primary.TButton",
            command=self._on_submit,
        )
        self._submit_button.pack(side="left")

    def _bind_events(self) -> None:
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.bind("<Escape>", lambda _e: self._on_cancel())
        self.bind("<Return>", self._on_return)
        self.bind("<KP_Enter>", self._on_return)
        self.bind("<Control-Return>", self._on_force_submit)
        self.bind("<Command-Return>", self._on_force_submit)

    def _center_on_parent(self, width: int, height: int) -> None:
        try:
            parent_top = self._parent.winfo_toplevel()
            parent_top.update_idletasks()
            px = parent_top.winfo_rootx()
            py = parent_top.winfo_rooty()
            pw = parent_top.winfo_width()
            ph = parent_top.winfo_height()
            if pw > 1 and ph > 1:
                x = max(20, px + (pw - width) // 2)
                y = max(20, py + (ph - height) // 2)
                self.geometry(f"+{x}+{y}")
        except tk.TclError:
            pass

    def _browse_path(self, field: FieldSpec, var: tk.StringVar) -> None:
        current = var.get().strip()
        initial_dir = None
        if current:
            candidate = Path(current)
            if candidate.is_dir():
                initial_dir = str(candidate)
            elif candidate.parent.is_dir():
                initial_dir = str(candidate.parent)

        if field.kind == "folder":
            chosen = filedialog.askdirectory(
                parent=self,
                title=f"Select {field.label}",
                initialdir=initial_dir,
            )
        else:
            chosen = filedialog.askopenfilename(
                parent=self,
                title=f"Select {field.label}",
                initialdir=initial_dir,
                filetypes=field.filetypes or OPEN_TYPES,
            )
        if chosen:
            var.set(chosen)

    def _on_field_change(self, *_args: object) -> None:
        self.set_error("")
        self._update_field_states()

    def _update_field_states(self) -> None:
        raw_values = self.get_raw_values()
        for field in self._fields:
            if field.enabled_when is None:
                continue
            try:
                enabled = bool(field.enabled_when(raw_values))
            except Exception:
                enabled = True
            for widget in self._field_controls.get(field.name, ()):
                if isinstance(widget, ttk.Combobox):
                    widget.configure(
                        state=("readonly" if field.readonly else "normal") if enabled else "disabled"
                    )
                elif isinstance(widget, tk.Text):
                    widget.configure(
                        state="normal" if enabled else "disabled",
                        background=COLORS["bg_elevated"] if enabled else COLORS["bg_surface"],
                        foreground=COLORS["text_primary"] if enabled else COLORS["text_muted"],
                    )
                else:
                    widget.configure(state="normal" if enabled else "disabled")

    def get_raw_values(self) -> dict[str, Any]:
        """Return the current raw widget values keyed by ``FieldSpec.name``."""
        values: dict[str, Any] = {}
        for field in self._fields:
            if field.kind == "multiline":
                text_widget = self._text_widgets[field.name]
                values[field.name] = text_widget.get("1.0", "end-1c")
            else:
                values[field.name] = self._vars[field.name].get()
        return values

    def set_error(self, message: str) -> None:
        """Display or clear the inline red error banner in the dialog footer."""
        self._error_var.set(message)
        if message:
            if not self._error_label.winfo_manager():
                self._error_label.pack(anchor="w", fill="x", pady=(0, 8), before=self._button_row)
        elif self._error_label.winfo_manager():
            self._error_label.pack_forget()

    def _run_extra_action(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self.set_error("")
        try:
            callback(self.get_raw_values())
        except Exception as exc:
            self.set_error(str(exc))

    def _on_return(self, _event: tk.Event | None = None) -> str | None:
        if isinstance(self.focus_get(), tk.Text):
            return None
        self._on_submit()
        return "break"

    def _on_force_submit(self, _event: tk.Event | None = None) -> str:
        self._on_submit()
        return "break"

    def _on_submit(self) -> None:
        parsed, error = validate_field_values(self._fields, self.get_raw_values())
        if error is None and parsed is not None and self._form_validator is not None:
            error = self._form_validator(parsed)
        if error is not None:
            self.set_error(error)
            return
        self.result = parsed
        self.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self.destroy()
