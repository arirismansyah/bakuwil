"""Small internal helpers."""

from __future__ import annotations

import importlib
import logging
import threading
import time
from typing import Any

logger = logging.getLogger("bakuwil")


def optional_import(module: str, extra: str) -> Any:
    """Import an optional dependency or raise a helpful error naming the pip extra."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            f"'{module}' is required for this feature. "
            f"Install it with: pip install 'bakuwil[{extra}]'"
        ) from exc


class RateLimiter:
    """Thread-safe minimum interval between calls (``min_interval`` seconds)."""

    def __init__(self, min_interval: float = 0.0):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self._next = now + self.min_interval


def slugify(text: str) -> str:
    out = "".join(c.lower() if c.isalnum() else "_" for c in str(text))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "step"
