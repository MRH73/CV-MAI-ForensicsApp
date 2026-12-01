"""Non-blocking background task runner that marshals callbacks onto the Tk UI thread."""

from __future__ import annotations

import math
import queue
import threading
import tkinter as tk
from typing import Any, Callable


ProgressCallback = Callable[[str, float | None], None]
TaskFunction = Callable[[ProgressCallback], Any]
SuccessCallback = Callable[[Any], None]
ErrorCallback = Callable[[Exception], None]


def _normalize_fraction(fraction: float | None) -> float | None:
    """Clamp a finite progress fraction into ``[0.0, 1.0]``, or return ``None``."""
    if fraction is None or isinstance(fraction, bool):
        return None
    try:
        value = float(fraction)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return min(1.0, max(0.0, value))


class TaskRunner:
    """Run one background task at a time and deliver updates on the Tk main thread.

    Background work executes on a daemon thread and pushes progress/completion
    events into a thread-safe queue drained exclusively on the Tk UI thread via
    ``root.after(...)``. No Tk or Tcl calls are ever made from the worker thread.
    """

    def __init__(self, root: tk.Misc, *, poll_ms: int = 16) -> None:
        self._root = root
        self._poll_ms = max(1, int(poll_ms))
        self._lock = threading.Lock()
        self._busy = False
        self._thread: threading.Thread | None = None

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def run(
        self,
        fn: TaskFunction,
        *,
        on_progress: ProgressCallback | None = None,
        on_success: SuccessCallback | None = None,
        on_error: ErrorCallback | None = None,
        initial_message: str = "Working...",
    ) -> bool:
        """Start *fn(report_progress)* on a daemon thread.

        ``report_progress(message, fraction=None)`` enqueues progress updates
        delivered to ``on_progress(message, fraction)`` on the UI thread.
        Returns ``False`` immediately if another task is already running.
        """
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        if on_progress is not None and initial_message:
            events.put(("progress", (str(initial_message), None)))

        def schedule_poll(delay_ms: int) -> bool:
            try:
                self._root.after(delay_ms, drain_events)
                return True
            except (tk.TclError, RuntimeError):
                with self._lock:
                    self._busy = False
                return False

        def drain_events() -> None:
            while True:
                try:
                    kind, payload = events.get_nowait()
                except queue.Empty:
                    break
                if kind == "progress":
                    message, fraction = payload
                    if on_progress is not None:
                        on_progress(message, fraction)
                elif kind == "done":
                    succeeded, result, error = payload
                    try:
                        with self._lock:
                            self._busy = False
                    finally:
                        if succeeded:
                            if on_success is not None:
                                on_success(result)
                        elif error is not None and on_error is not None:
                            on_error(error)
                    return

            schedule_poll(self._poll_ms)

        def report_progress(message: str, fraction: float | None = None) -> None:
            if on_progress is not None:
                events.put(("progress", (str(message), _normalize_fraction(fraction))))

        def worker() -> None:
            succeeded = False
            result: Any = None
            error: Exception | None = None
            try:
                result = fn(report_progress)
                succeeded = True
            except Exception as exc:
                error = exc
            finally:
                events.put(("done", (succeeded, result, error)))

        if not schedule_poll(0):
            return False

        try:
            thread = threading.Thread(
                target=worker,
                name="forensics-task-runner",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        except Exception:
            with self._lock:
                self._busy = False
            raise

        return True
