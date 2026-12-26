"""An answer kept for a few seconds -- MASTER_PLAN §12.7.

Some questions the console asks are slow and barely change: whether Postgres is
up, when Windows will next start the evening run. Every open window asks them,
and each would otherwise wait for its own copy of the same answer.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

__all__ = ["Recent"]

T = TypeVar("T")


class Recent(Generic[T]):
    """Ask once, and hand the same answer out until it is `seconds` old."""

    def __init__(self, seconds: float, ask: Callable[[], T]) -> None:
        self._seconds = seconds
        self._ask = ask
        self._held: tuple[float, T] | None = None
        # Held while asking, so windows that arrive together wait for one
        # answer instead of each starting their own.
        self._lock = threading.Lock()

    def get(self) -> T:
        with self._lock:
            if self._held is not None and time.monotonic() < self._held[0]:
                return self._held[1]
            answer = self._ask()
            self._held = (time.monotonic() + self._seconds, answer)
            return answer

    def forget(self) -> None:
        with self._lock:
            self._held = None
