"""Non-blocking background task runner that marshals callbacks onto the Tk UI thread."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from typing import Any, Callable


ProgressCallback = Callable[[str], None]
TaskFunction = Callable[[ProgressCallback], Any]
SuccessCallback = Callable[[Any], None]
ErrorCallback = Callable[[Exception], None]


class TaskRunner:
    """Run one background task at a time and deliver updates on the Tk main thread.

    Background work executes on a daemon thread and pushes progress/completion
    events into a thread-safe queue that is drained on the Tk UI thread via
    ``root.after(...)``. This avoids unsafe cross-thread Tcl calls across Tk
    versions (including Tk 9.0 on macOS) and works both inside ``mainloop()``
    and during manual ``update()`` loops.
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

        Returns ``False`` immediately if another task is already running.
        """
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        state = {"in_drain": False, "sync_after": False, "finished": False}

        if on_progress is not None and initial_message:
            events.put(("progress", initial_message))

        def schedule_poll(delay_ms: int) -> bool:
            try:
                self._root.after(delay_ms, drain_events)
                return True
            except (tk.TclError, RuntimeError):
                with self._lock:
                    self._busy = False
                state["finished"] = True
                return False

        def drain_events() -> None:
            if state["in_drain"]:
                # Synchronous mock root.after() re-entered immediately; stop recursing.
                state["sync_after"] = True
                return
            state["in_drain"] = True
            try:
                while True:
                    while True:
                        try:
                            kind, payload = events.get_nowait()
                        except queue.Empty:
                            break
                        if kind == "progress":
                            if on_progress is not None:
                                on_progress(payload)
                        elif kind == "done":
                            succeeded, result, error = payload
                            state["finished"] = True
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

                    if state["finished"]:
                        return

                    if not state["sync_after"]:
                        schedule_poll(self._poll_ms)
                        if state["sync_after"] and not events.empty():
                            continue
                    return
            finally:
                state["in_drain"] = False

        def report_progress(message: str) -> None:
            if on_progress is not None:
                events.put(("progress", str(message)))
                if state["sync_after"]:
                    schedule_poll(0)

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
                if state["sync_after"]:
                    schedule_poll(0)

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

        schedule_poll(0)
        return True
