"""Thread-safe session-scoped model cache."""

from threading import RLock
from collections.abc import Callable, Hashable
from typing import Any


class ModelCache:
    def __init__(self) -> None:
        self._lock = RLock()
        self._values: dict[Hashable, Any] = {}

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            return self._values.get(key, default)

    def set(self, key: Hashable, value: Any) -> Any:
        with self._lock:
            self._values[key] = value
        return value

    def get_or_load(self, key: Hashable, loader: Callable[[], Any]) -> Any:
        with self._lock:
            if key not in self._values:
                self._values[key] = loader()
            return self._values[key]

    def invalidate(self, key: Hashable) -> bool:
        with self._lock:
            if key not in self._values:
                return False
            del self._values[key]
            return True

    def clear(self) -> None:
        with self._lock:
            self._values.clear()

    def keys(self) -> tuple[Hashable, ...]:
        with self._lock:
            return tuple(self._values)

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)


MODEL_CACHE = ModelCache()
