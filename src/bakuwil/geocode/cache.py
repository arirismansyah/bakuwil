"""Persistent geocode cache so long runs can be resumed and repeated queries are free."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any


class GeocodeCache:
    """SQLite-backed key/value cache (thread-safe). ``path=None`` -> in-memory only."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = str(path) if path else ":memory:"
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS geocode (provider TEXT, query TEXT, result TEXT, "
                           "created_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (provider, query))")
        self._conn.commit()

    def get(self, provider: str, query: str, max_age_days: float | None = None) -> Any | None:
        """Cached value, or None if missing or older than ``max_age_days``."""
        sql = "SELECT result FROM geocode WHERE provider=? AND query=?"
        args: tuple = (provider, query)
        if max_age_days is not None:
            sql += " AND created_at >= datetime('now', ?)"
            args += (f"-{float(max_age_days)} days",)
        with self._lock:
            row = self._conn.execute(sql, args).fetchone()
        return json.loads(row[0]) if row else None

    def purge(self, provider: str, max_age_days: float) -> int:
        """Delete entries of ``provider`` older than ``max_age_days``; returns rows deleted."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM geocode WHERE provider=? AND created_at < datetime('now', ?)",
                                     (provider, f"-{float(max_age_days)} days"))
            self._conn.commit()
            return cur.rowcount

    def set(self, provider: str, query: str, result: Any) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO geocode (provider, query, result) VALUES (?,?,?)",
                               (provider, query, json.dumps(result, ensure_ascii=False)))
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM geocode").fetchone()[0]

    def clear(self, provider: str | None = None) -> None:
        with self._lock:
            if provider:
                self._conn.execute("DELETE FROM geocode WHERE provider=?", (provider,))
            else:
                self._conn.execute("DELETE FROM geocode")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @classmethod
    def coerce(cls, value: "GeocodeCache | str | os.PathLike | None") -> "GeocodeCache":
        if isinstance(value, GeocodeCache):
            return value
        return cls(value)
