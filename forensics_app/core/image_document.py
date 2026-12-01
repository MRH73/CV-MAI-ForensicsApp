"""The image currently being examined and its edit history."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class DocumentSnapshot:
    path: Path | None
    original: Image.Image | None
    current: Image.Image | None

    @property
    def is_loaded(self) -> bool:
        return self.current is not None


class ImageDocument:
    """Own original/current images and a labeled, undoable edit history."""

    def __init__(self, max_history: int = 30) -> None:
        if max_history < 1:
            raise ValueError("max_history must be at least 1")
        self._max_history = max_history
        self.path: Path | None = None
        self.original: Image.Image | None = None
        self.current: Image.Image | None = None
        self._undo: list[Image.Image] = []
        self._redo: list[Image.Image] = []
        self._undo_meta: list[tuple[int, str]] = []
        self._redo_meta: list[tuple[int, str]] = []
        self._current_label = "Original"
        self._state_id = self._original_state_id = self._saved_state_id = 0
        self._next_state_id = 1

    @property
    def is_loaded(self) -> bool:
        return self.current is not None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def is_modified(self) -> bool:
        if self.is_loaded:
            return self._state_id not in (self._original_state_id, self._saved_state_id)
        return bool(self._undo) and self._state_id != self._saved_state_id

    @property
    def current_label(self) -> str:
        return self._current_label

    def load(self, path: str | Path) -> None:
        source = Path(path)
        with Image.open(source) as image:
            loaded = image.copy()
        self.path = source
        self.original = loaded.copy()
        self.current = loaded
        self._undo.clear(); self._redo.clear()
        self._undo_meta.clear(); self._redo_meta.clear()
        self._original_state_id = self._saved_state_id = self._state_id = 0
        self._next_state_id = 1
        self._current_label = "Original"

    def _trim_undo(self) -> None:
        excess = len(self._undo) - self._max_history
        if excess > 0:
            del self._undo[:excess]
            del self._undo_meta[:excess]

    def apply(self, image: Image.Image, label: str = "Operation") -> None:
        if self.current is None:
            raise RuntimeError("Load an image before applying a result.")
        self._undo.append(self.current.copy())
        self._undo_meta.append((self._state_id, self._current_label))
        self._trim_undo()
        self._state_id = self._next_state_id
        self._next_state_id += 1
        self.current = image.copy()
        self._current_label = label
        self._redo.clear(); self._redo_meta.clear()

    def undo(self) -> bool:
        if self.current is None or not self._undo:
            return False
        self._redo.append(self.current.copy())
        self._redo_meta.append((self._state_id, self._current_label))
        self.current = self._undo.pop()
        self._state_id, self._current_label = self._undo_meta.pop()
        return True

    def redo(self) -> bool:
        if self.current is None or not self._redo:
            return False
        self._undo.append(self.current.copy())
        self._undo_meta.append((self._state_id, self._current_label))
        self._trim_undo()
        self.current = self._redo.pop()
        self._state_id, self._current_label = self._redo_meta.pop()
        return True

    def reset(self) -> bool:
        if self.original is None or self.current is None or self._state_id == self._original_state_id:
            return False
        self._undo.append(self.current.copy())
        self._undo_meta.append((self._state_id, self._current_label))
        self._trim_undo()
        self.current = self.original.copy()
        self._state_id = self._original_state_id
        self._current_label = "Reset to original"
        self._redo.clear(); self._redo_meta.clear()
        return True

    def save(self, path: str | Path) -> None:
        if self.current is None:
            raise RuntimeError("There is no image to save.")
        self.current.save(path)
        self._saved_state_id = self._state_id

    def history_entries(self) -> tuple[tuple[int, str, bool], ...]:
        if not self.is_loaded:
            return ()
        states = ([(label, False) for _, label in self._undo_meta]
                  + [(self._current_label, True)]
                  + [(label, False) for _, label in reversed(self._redo_meta)])
        return tuple((index, label, is_current) for index, (label, is_current) in enumerate(states))

    def jump_to(self, index: int) -> bool:
        entries = self.history_entries()
        if index < 0 or index >= len(entries):
            return False
        current_index = next(i for i, entry in enumerate(entries) if entry[2])
        if index == current_index:
            return False
        while current_index > index:
            if not self.undo(): return False
            current_index -= 1
        while current_index < index:
            if not self.redo(): return False
            current_index += 1
        return True

    def snapshot(self) -> DocumentSnapshot:
        return DocumentSnapshot(self.path, self.original.copy() if self.original else None, self.current.copy() if self.current else None)
