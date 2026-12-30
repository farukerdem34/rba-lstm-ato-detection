"""Elasticsearch PIT + search_after EventSource with persistent SQLite cursor (P1.1)."""

from __future__ import annotations  # noqa: I001

import json
import logging
import os
import random
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from core.siem.schema import EventRecord
import contextlib

logger = logging.getLogger(__name__)


@dataclass
class CursorState:
    last_sort: list[Any] | None = None
    last_timestamp: str | None = None
    pit_id: str | None = None


class SQLiteCursorStore:
    """WAL-mode SQLite cursor store for idempotent search_after + PIT resumption."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None, timeout=5.0
        )
        with self._lock:
            c = self._conn
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=5000")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute(
                "CREATE TABLE IF NOT EXISTS source_cursors ("
                " source_name TEXT PRIMARY KEY,"
                " cursor_json TEXT NOT NULL,"
                " updated_at REAL NOT NULL)"
            )
        if self.db_path != ":memory:":
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{self.db_path}{suffix}")
                if p.exists():
                    with contextlib.suppress(OSError):
                        os.chmod(p, 0o600)

    def load(self, source_name: str) -> CursorState:
        with self._lock:
            if self._conn is None:
                raise RuntimeError("SQLiteCursorStore is closed.")
            row = self._conn.execute(
                "SELECT cursor_json FROM source_cursors WHERE source_name = ?", (source_name,)
            ).fetchone()
        if row is None:
            return CursorState()
        data = json.loads(row[0])
        return CursorState(
            last_sort=data.get("last_sort"),
            last_timestamp=data.get("last_timestamp"),
            pit_id=data.get("pit_id"),
        )

    def save(self, source_name: str, state: CursorState) -> None:
        payload = json.dumps(
            {
                "last_sort": state.last_sort,
                "last_timestamp": state.last_timestamp,
                "pit_id": state.pit_id,
            }
        )
        with self._lock:
            if self._conn is None:
                raise RuntimeError("SQLiteCursorStore is closed.")
            self._conn.execute(
                "INSERT INTO source_cursors (source_name, cursor_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(source_name) DO UPDATE SET cursor_json=excluded.cursor_json, updated_at=excluded.updated_at",
                (source_name, payload, time.time()),
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


_DLQ_MAX_PAYLOAD_BYTES = 8192
_SENSITIVE_KEY_PARTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)


def _redact_sensitive(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(part in kl for part in _SENSITIVE_KEY_PARTS):
                out[k] = "[REDACTED]"
            else:
                out[k] = _redact_sensitive(v)
        return out
    if isinstance(obj, list):
        return [_redact_sensitive(x) for x in obj]
    return obj


def _sanitize_dlq_payload(payload: Any, max_bytes: int = _DLQ_MAX_PAYLOAD_BYTES) -> Any:
    redacted = _redact_sensitive(payload)
    encoded = json.dumps(redacted, default=str, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= max_bytes:
        return redacted
    preview = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return {"_truncated": True, "_original_bytes": len(encoded), "preview": preview}


def _is_pit_expired_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return "search_context_missing" in msg or ("point in time" in msg and "not found" in msg)


def _extract_field(src: dict[str, Any], field_path: str) -> Any:
    if field_path in src:
        return src[field_path]
    cur: Any = src
    for part in field_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _subtract_seconds_iso(ts_str: str, seconds: int) -> str:
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return ts_str
    shifted = dt - timedelta(seconds=seconds)
    if shifted.tzinfo is not None:
        return shifted.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return shifted.isoformat()


class ElasticsearchEventSource:
    """Chronological EventSource backed by Elasticsearch PIT + search_after (bool.filter, track_total_hits=False)."""

    def __init__(
        self,
        *,
        index: str = "logs-auth-*",
        client: Any | None = None,
        es_url: str | None = None,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        verify_certs: bool = True,
        ca_certs: str | None = None,
        client_cert: str | None = None,
        client_key: str | None = None,
        ssl_assert_fingerprint: str | None = None,
        batch_size: int = 500,
        pit_keep_alive: str = "5m",
        query_filter: list[dict[str, Any]] | None = None,
        cursor_store: SQLiteCursorStore | None = None,
        auto_commit: bool = True,
        source_name: str | None = None,
        max_retries: int = 3,
        backoff_base_sec: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        dlq: Any | None = None,
        timestamp_field: str = "@timestamp",
        lookback_seconds: int = 0,
    ) -> None:
        self.index = index
        self.dlq = dlq
        self.timestamp_field = str(timestamp_field)
        self.lookback_seconds = max(0, int(lookback_seconds))
        self.batch_size = max(1, int(batch_size))
        self.pit_keep_alive = pit_keep_alive
        self.query_filter = (
            list(query_filter)
            if query_filter is not None
            else [{"term": {"event.category": "authentication"}}]
        )
        self.cursor_store = cursor_store
        self.auto_commit = bool(auto_commit)
        self.source_name = source_name or f"es:{index}"
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        self._sleep = sleep_fn

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            from core.siem.config import ElasticConfig
            from core.siem.live_session import build_elasticsearch_client

            self._client = build_elasticsearch_client(
                ElasticConfig(
                    url=es_url or "http://localhost:9200",
                    api_key=api_key,
                    username=username,
                    password=password,
                    verify_certs=verify_certs,
                    ca_certs=ca_certs,
                    client_cert=client_cert,
                    client_key=client_key,
                    ssl_assert_fingerprint=ssl_assert_fingerprint,
                )
            )
            self._owns_client = True

        self._cursor = self.cursor_store.load(self.source_name) if self.cursor_store else CursorState()
        self._pending_cursor: CursorState | None = None
        self._buffer: deque[EventRecord] = deque()
        self._seen_event_ids: OrderedDict[str, None] = OrderedDict()
        self._max_seen_ids: int = max(1000, self.batch_size * 4)
        self.malformed_hits: int = 0

    def _remember_event_id(self, event_id: str | None) -> None:
        if not event_id:
            return
        if event_id in self._seen_event_ids:
            self._seen_event_ids.move_to_end(event_id)
            return
        self._seen_event_ids[event_id] = None
        while len(self._seen_event_ids) > self._max_seen_ids:
            self._seen_event_ids.popitem(last=False)

    def peek_remaining(self) -> int | None:
        return None  # unbounded live stream

    def reset(self) -> None:
        self._buffer.clear()

    def _call_with_retry(self, fn: Callable[[], Any]) -> Any:
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as exc:
                if _is_pit_expired_error(exc) or attempt >= self.max_retries:
                    raise
                delay = self.backoff_base_sec * (2**attempt) + random.uniform(0.0, 0.1 * self.backoff_base_sec)
                attempt += 1
                logger.warning("Elasticsearch poll retry %d/%d after error: %s", attempt, self.max_retries, exc)
                self._sleep(delay)

    def _open_pit(self) -> str:
        resp = self._call_with_retry(
            lambda: self._client.open_point_in_time(index=self.index, keep_alive=self.pit_keep_alive)
        )
        pit_id = resp["id"]
        self._cursor.pit_id = pit_id
        return pit_id

    def _build_search_body(self, pit_id: str) -> dict[str, Any]:
        filters = list(self.query_filter)
        if self._cursor.last_sort is None and self._cursor.last_timestamp:
            gte_ts = self._cursor.last_timestamp
            if self.lookback_seconds > 0:
                gte_ts = _subtract_seconds_iso(gte_ts, self.lookback_seconds)
            filters.append({"range": {self.timestamp_field: {"gte": gte_ts}}})
        body: dict[str, Any] = {
            "size": self.batch_size,
            "track_total_hits": False,
            "pit": {"id": pit_id, "keep_alive": self.pit_keep_alive},
            "query": {"bool": {"filter": filters}},
            "sort": [{self.timestamp_field: "asc"}, {"_shard_doc": "asc"}],
        }
        if self._cursor.last_sort is not None:
            body["search_after"] = list(self._cursor.last_sort)
        return body

    def poll_batch(self) -> list[EventRecord]:
        pit_id = self._cursor.pit_id or self._open_pit()
        body = self._build_search_body(pit_id)
        try:
            resp = self._call_with_retry(lambda: self._client.search(body=body))
        except Exception as exc:
            if not _is_pit_expired_error(exc):
                raise
            logger.info("PIT expired for %s; reopening from last_timestamp=%s", self.source_name, self._cursor.last_timestamp)
            self._cursor.pit_id = None
            self._cursor.last_sort = None
            pit_id = self._open_pit()
            body = self._build_search_body(pit_id)
            resp = self._call_with_retry(lambda: self._client.search(body=body))

        hits = resp.get("hits", {}).get("hits", [])
        active_pit_id = resp.get("pit_id", self._cursor.pit_id)
        next_cursor = CursorState(
            pit_id=active_pit_id,
            last_sort=list(self._cursor.last_sort) if self._cursor.last_sort is not None else None,
            last_timestamp=self._cursor.last_timestamp,
        )

        events: list[EventRecord] = []
        for hit in hits:
            src = hit.get("_source")
            if not isinstance(src, dict):
                self.malformed_hits += 1
                self._write_dlq(hit, "Malformed hit: _source is not a JSON object")
                if hit.get("_id") is not None:
                    self._remember_event_id(str(hit["_id"]))
                if hit.get("sort") is not None:
                    next_cursor.last_sort = list(hit["sort"])
                continue
            try:
                src_copy = dict(src)
                if "event" not in src_copy or not isinstance(src_copy.get("event"), dict) or not src_copy["event"].get("id"):
                    ev_obj = dict(src_copy.get("event") or {})
                    if hit.get("_id"):
                        ev_obj.setdefault("id", str(hit["_id"]))
                    src_copy["event"] = ev_obj
                hit_ev_id = str(src_copy.get("event", {}).get("id") or hit.get("_id") or "")
                if hit_ev_id and hit_ev_id in self._seen_event_ids:
                    if hit.get("sort") is not None:
                        next_cursor.last_sort = list(hit["sort"])
                    ts_val = _extract_field(src, self.timestamp_field)
                    if ts_val is None:
                        ts_val = src.get("@timestamp")
                    if ts_val is not None:
                        next_cursor.last_timestamp = str(ts_val)
                    continue
                hit_index = hit.get("_index")
                hit_id = hit.get("_id")
                if hit_index is not None or hit_id is not None:
                    labels_obj = dict(src_copy["labels"]) if isinstance(src_copy.get("labels"), dict) else {}
                    if hit_index is not None and "source_index" not in labels_obj and "labels.source_index" not in src_copy:
                        labels_obj["source_index"] = str(hit_index)
                    if hit_id is not None and "source_doc_id" not in labels_obj and "labels.source_doc_id" not in src_copy:
                        labels_obj["source_doc_id"] = str(hit_id)
                    if labels_obj:
                        src_copy["labels"] = labels_obj
                ev = EventRecord.from_ecs_dict(src_copy)
                self._remember_event_id(ev.event_id)
                events.append(ev)
            except Exception as exc:  # noqa: BLE001
                self.malformed_hits += 1
                logger.warning("Skipping malformed ECS hit %s: %s", hit.get("_id"), exc)
                self._write_dlq(hit, str(exc))
                if hit.get("_id") is not None:
                    self._remember_event_id(str(hit["_id"]))
                if hit.get("sort") is not None:
                    next_cursor.last_sort = list(hit["sort"])
                if isinstance(src, dict):
                    ts_val = _extract_field(src, self.timestamp_field)
                    if ts_val is None:
                        ts_val = src.get("@timestamp")
                    if ts_val is not None:
                        next_cursor.last_timestamp = str(ts_val)
                continue
            if hit.get("sort") is not None:
                next_cursor.last_sort = list(hit["sort"])
            ts_val = _extract_field(src, self.timestamp_field)
            if ts_val is None:
                ts_val = src.get("@timestamp")
            if ts_val is not None:
                next_cursor.last_timestamp = str(ts_val)

        # Close PIT when the current snapshot is exhausted so the next poll sees newly indexed events.
        if len(hits) < self.batch_size:
            if active_pit_id:
                with contextlib.suppress(Exception):
                    self._client.close_point_in_time(id=active_pit_id)
            next_cursor.pit_id = None
            next_cursor.last_sort = None
            self._cursor.pit_id = None
        else:
            self._cursor.pit_id = next_cursor.pit_id

        self._pending_cursor = next_cursor
        if hits and self.auto_commit:
            self.commit_cursor()
        return events

    def _write_dlq(self, hit: dict[str, Any], error: str) -> None:
        if self.dlq is None:
            return
        try:
            self.dlq.write(
                {
                    "stage": "source_parse",
                    "source_index": hit.get("_index"),
                    "source_doc_id": hit.get("_id"),
                    "error": error,
                    "raw_payload": _sanitize_dlq_payload(hit),
                }
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write malformed hit %s to DLQ", hit.get("_id"))

    def commit_cursor(self) -> None:
        """Persist the latest read cursor after downstream scoring and alert flush succeed."""
        if self._pending_cursor is not None:
            self._cursor = self._pending_cursor
            self._pending_cursor = None
        if self.cursor_store is not None:
            self.cursor_store.save(self.source_name, self._cursor)

    def next_event(self) -> EventRecord | None:
        if not self._buffer:
            self._buffer.extend(self.poll_batch())
        if not self._buffer:
            return None
        return self._buffer.popleft()

    def close(self) -> None:
        if self._cursor.pit_id:
            with contextlib.suppress(Exception):
                self._client.close_point_in_time(id=self._cursor.pit_id)
            self._cursor.pit_id = None
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()
