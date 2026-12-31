"""Pluggable per-user detector state persistence (stdlib only; payloads are opaque bytes)."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, Self, runtime_checkable

STORE_SCHEMA_VERSION = 1
DEFAULT_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024  # 64 MiB


def _chmod_private(db_path: str) -> None:
    if db_path == ":memory:":
        return
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            with contextlib.suppress(OSError):
                os.chmod(p, 0o600)


@runtime_checkable
class StateStore(Protocol):
    """Minimal key-value contract so SQLite (v1) and Redis (Phase 2) backends are interchangeable."""

    def save(self, user_id: str, payload: bytes) -> None: ...

    def save_many(self, items: Iterable[tuple[str, bytes]]) -> int: ...

    def load(self, user_id: str) -> bytes | None: ...

    def delete(self, user_id: str) -> bool: ...

    def list_users(self) -> list[str]: ...

    def close(self) -> None: ...


class SQLiteStateStore:
    """Single-file SQLite store (WAL, atomic UPSERT) shared safely across threads via one locked connection."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        self.db_path = str(db_path)
        self.max_payload_bytes = max(1, int(max_payload_bytes))
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None, timeout=5.0
        )
        with self._lock:
            c = self._conn
            try:
                c.execute("PRAGMA busy_timeout=5000")
                has_ver = c.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'"
                ).fetchone()
                if has_ver is not None:
                    row = c.execute("SELECT version FROM schema_version").fetchone()
                    if row is not None and int(row[0]) != STORE_SCHEMA_VERSION:
                        raise ValueError(
                            f"Unsupported state store schema_version {row[0]}; "
                            f"expected {STORE_SCHEMA_VERSION}. Delete or migrate the database file."
                        )
                for _attempt in range(10):
                    try:
                        c.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or _attempt == 9:
                            raise
                        time.sleep(0.02 * (_attempt + 1))
                c.execute("PRAGMA synchronous=NORMAL")
                c.execute("BEGIN IMMEDIATE")
                try:
                    c.execute(
                        "CREATE TABLE IF NOT EXISTS schema_version ("
                        " id INTEGER PRIMARY KEY CHECK (id = 1),"
                        " version INTEGER NOT NULL)"
                    )
                    row = c.execute("SELECT version FROM schema_version").fetchone()
                    if row is None:
                        c.execute(
                            "INSERT INTO schema_version (id, version) VALUES (1, ?)",
                            (STORE_SCHEMA_VERSION,),
                        )
                    elif int(row[0]) != STORE_SCHEMA_VERSION:
                        raise ValueError(
                            f"Unsupported state store schema_version {row[0]}; "
                            f"expected {STORE_SCHEMA_VERSION}. Delete or migrate the database file."
                        )
                    c.execute(
                        "CREATE TABLE IF NOT EXISTS detector_state ("
                        " user_id TEXT PRIMARY KEY,"
                        " payload BLOB NOT NULL,"
                        " updated_at REAL NOT NULL)"
                    )
                    c.execute(
                        "CREATE INDEX IF NOT EXISTS idx_detector_state_updated_at"
                        " ON detector_state(updated_at)"
                    )
                    c.execute("COMMIT")
                except Exception:
                    if c.in_transaction:
                        c.execute("ROLLBACK")
                    raise
            except Exception:
                c.close()
                self._conn = None
                raise
        _chmod_private(self.db_path)

    def _validate_payload(self, payload: bytes) -> None:
        if len(payload) > self.max_payload_bytes:
            raise ValueError(
                f"State payload size ({len(payload)} bytes) exceeds max_payload_bytes ({self.max_payload_bytes})."
            )

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStateStore is closed.")
        return self._conn

    def save(self, user_id: str, payload: bytes) -> None:
        self._validate_payload(payload)
        with self._lock:
            self._db().execute(
                "INSERT INTO detector_state (user_id, payload, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (str(user_id), sqlite3.Binary(payload), time.time()),
            )

    def save_many(self, items: Iterable[tuple[str, bytes]]) -> int:
        """Atomically persist multiple (user_id, payload) pairs inside a single WAL transaction."""
        now = time.time()
        rows = []
        for uid, payload in items:
            self._validate_payload(payload)
            rows.append((str(uid), sqlite3.Binary(payload), now))
        if not rows:
            return 0
        with self._lock:
            db = self._db()
            db.execute("BEGIN IMMEDIATE")
            try:
                db.executemany(
                    "INSERT INTO detector_state (user_id, payload, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(user_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                    rows,
                )
                db.execute("COMMIT")
            except Exception:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return len(rows)

    def load(self, user_id: str) -> bytes | None:
        with self._lock:
            row = self._db().execute(
                "SELECT payload FROM detector_state WHERE user_id = ?", (str(user_id),)
            ).fetchone()
        return None if row is None else bytes(row[0])

    def delete(self, user_id: str) -> bool:
        with self._lock:
            cur = self._db().execute("DELETE FROM detector_state WHERE user_id = ?", (str(user_id),))
        return cur.rowcount > 0

    def prune_older_than(self, cutoff_ts: float) -> int:
        """Delete detector state rows whose updated_at is strictly less than cutoff_ts."""
        with self._lock:
            cur = self._db().execute(
                "DELETE FROM detector_state WHERE updated_at < ?", (float(cutoff_ts),)
            )
        return max(0, cur.rowcount)

    def list_users(self) -> list[str]:
        with self._lock:
            rows = self._db().execute("SELECT user_id FROM detector_state ORDER BY user_id").fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
