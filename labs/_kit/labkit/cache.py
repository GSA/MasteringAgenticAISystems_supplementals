"""On-disk response cache (sqlite3) so re-running a We Do cell costs no quota.

Location: $LABKIT_CACHE_DIR, else ./.labkit_cache/ (the lab folder).
Default on; LABKIT_CACHE=0 turns it off. Streams and sampling calls never use it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from typing import Any, Optional


def cache_enabled_by_default() -> bool:
    return os.environ.get("LABKIT_CACHE", "1").strip() not in ("0", "false", "no")


def make_key(**parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """A tiny key/value store. Failures to read or write never break a lab."""

    def __init__(self, directory: Optional[str] = None):
        self._fixed = directory
        self._conn: Optional[sqlite3.Connection] = None
        self._open_dir = ""

    @property
    def directory(self) -> str:
        """Resolved at use time, so a later LABKIT_CACHE_DIR or chdir takes effect."""
        if self._fixed:
            return self._fixed
        return os.environ.get(
            "LABKIT_CACHE_DIR", os.path.join(os.getcwd(), ".labkit_cache")
        )

    def _db(self) -> sqlite3.Connection:
        directory = self.directory
        if self._conn is not None and directory != self._open_dir:
            self._conn.close()
            self._conn = None
        if self._conn is None:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, "responses.sqlite3")
            self._conn = sqlite3.connect(path)
            self._open_dir = directory
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS responses "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
        return self._conn

    def get(self, key: str) -> Optional[str]:
        """Cached reply for `key`, or None."""
        try:
            row = (
                self._db()
                .execute("SELECT value FROM responses WHERE key = ?", (key,))
                .fetchone()
            )
        except sqlite3.Error:
            return None
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        """Store `value` under `key`."""
        try:
            with self._db() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)",
                    (key, value),
                )
        except sqlite3.Error:
            pass

    def delete(self, key: str) -> None:
        try:
            with self._db() as conn:
                conn.execute("DELETE FROM responses WHERE key = ?", (key,))
        except sqlite3.Error:
            pass

    def clear(self) -> None:
        try:
            with self._db() as conn:
                conn.execute("DELETE FROM responses")
        except sqlite3.Error:
            pass
