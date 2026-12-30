"""Dead-Letter Queue backends for malformed ECS hits and permanent sink failures."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from core.siem.config import DlqConfig, ElasticConfig

logger = logging.getLogger(__name__)


@runtime_checkable
class DeadLetterQueue(Protocol):
    def write(self, record: dict[str, Any]) -> None: ...
    def close(self) -> None: ...


class JSONLDeadLetterQueue:
    """Thread-safe, rotating append-only JSONL Dead-Letter Queue (stdlib-only)."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = 10_485_760,
        backup_count: int = 5,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(0, int(max_bytes))
        self.backup_count = max(0, int(backup_count))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.written_count: int = 0

    def _rotate_if_needed(self, next_bytes: int) -> None:
        if self.max_bytes <= 0 or not self.path.exists():
            return
        size = self.path.stat().st_size
        if size <= 0 or size + next_bytes <= self.max_bytes:
            return
        if self.backup_count == 0:
            self.path.write_bytes(b"")
            return
        oldest = Path(f"{self.path}.{self.backup_count}")
        if oldest.exists():
            oldest.unlink()
        for idx in range(self.backup_count - 1, 0, -1):
            src = Path(f"{self.path}.{idx}")
            if src.exists():
                src.replace(Path(f"{self.path}.{idx + 1}"))
        self.path.replace(Path(f"{self.path}.1"))

    def write(self, record: dict[str, Any]) -> None:
        entry = dict(record)
        entry.setdefault("@timestamp", datetime.now(UTC).isoformat())
        encoded = (json.dumps(entry, default=str, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self._rotate_if_needed(len(encoded))
            with self.path.open("ab") as fh:
                fh.write(encoded)
                fh.flush()
            self.written_count += 1

    def close(self) -> None:
        return None


class ElasticsearchDeadLetterQueue:
    """Optional Elasticsearch DLQ storing stringified raw payloads with bulk batching and JSONL fallback."""

    def __init__(
        self,
        *,
        index: str = "rba-lstm-dlq",
        client: Any | None = None,
        elastic_config: ElasticConfig | None = None,
        batch_size: int = 1,
        fallback_path: str | Path | None = None,
    ) -> None:
        self.index = index
        self.batch_size = max(1, int(batch_size))
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            from core.siem.config import ElasticConfig as _ElasticConfig
            from core.siem.live_session import build_elasticsearch_client

            self._client = build_elasticsearch_client(elastic_config or _ElasticConfig())
            self._owns_client = True
        self._fallback: JSONLDeadLetterQueue | None = (
            JSONLDeadLetterQueue(fallback_path) if fallback_path is not None else None
        )
        self._lock = threading.Lock()
        self._buffer: list[dict[str, Any]] = []
        self.written_count: int = 0
        self.errors_total: int = 0
        self.fallback_written_count: int = 0

    def _to_doc(self, record: dict[str, Any]) -> dict[str, Any]:
        raw = record.get("raw_payload")
        if raw is None:
            raw_str = ""
        elif isinstance(raw, str):
            raw_str = raw
        else:
            raw_str = json.dumps(raw, default=str, ensure_ascii=False)
        doc: dict[str, Any] = {
            "@timestamp": str(record.get("@timestamp") or datetime.now(UTC).isoformat()),
            "stage": str(record.get("stage") or "unknown"),
            "error": str(record.get("error") or ""),
            "raw_payload": raw_str,
        }
        if record.get("source_index") is not None:
            doc["source_index"] = str(record["source_index"])
        if record.get("source_doc_id") is not None:
            doc["source_doc_id"] = str(record["source_doc_id"])
        if record.get("status") is not None:
            doc["status"] = int(record["status"])
        return doc

    def _write_fallback(self, docs: list[dict[str, Any]]) -> None:
        if self._fallback is None:
            return
        for doc in docs:
            try:
                self._fallback.write(doc)
                self.fallback_written_count += 1
            except Exception:  # noqa: BLE001
                logger.exception("Failed to write DLQ fallback record to %s", self._fallback.path)

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        batch = self._buffer
        self._buffer = []
        try:
            if len(batch) == 1 or not hasattr(self._client, "bulk"):
                for doc in batch:
                    self._client.index(index=self.index, document=doc)
                self.written_count += len(batch)
                return
            ops: list[dict[str, Any]] = []
            for doc in batch:
                ops.append({"index": {"_index": self.index}})
                ops.append(doc)
            resp = self._client.bulk(operations=ops)
            if isinstance(resp, dict) and resp.get("errors"):
                items = resp.get("items") or []
                failed_docs: list[dict[str, Any]] = []
                succeeded = 0
                for idx, doc in enumerate(batch):
                    item = items[idx] if idx < len(items) else {}
                    res = next(iter(item.values()), {}) if isinstance(item, dict) else {}
                    status = int(res.get("status", 500))
                    if status >= 300:
                        failed_docs.append(doc)
                    else:
                        succeeded += 1
                self.written_count += succeeded
                if failed_docs:
                    self.errors_total += len(failed_docs)
                    logger.error(
                        "Elasticsearch DLQ bulk write failed for %d/%d document(s)",
                        len(failed_docs),
                        len(batch),
                    )
                    self._write_fallback(failed_docs)
            else:
                self.written_count += len(batch)
        except Exception:  # noqa: BLE001
            self.errors_total += len(batch)
            logger.exception(
                "Elasticsearch DLQ write failed for %d document(s); routing to fallback if configured",
                len(batch),
            )
            self._write_fallback(batch)

    def write(self, record: dict[str, Any]) -> None:
        doc = self._to_doc(record)
        with self._lock:
            self._buffer.append(doc)
            if len(self._buffer) >= self.batch_size:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        with self._lock:
            self._flush_locked()
        if self._fallback is not None:
            self._fallback.close()
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()


def build_dlq(
    dlq_cfg: DlqConfig,
    elastic_cfg: ElasticConfig | None = None,
    *,
    client: Any | None = None,
) -> DeadLetterQueue | None:
    """Build the configured Dead-Letter Queue backend, or ``None`` if disabled."""
    if not dlq_cfg.enabled:
        return None
    backend = dlq_cfg.backend.strip().lower()
    if backend == "jsonl":
        return JSONLDeadLetterQueue(
            dlq_cfg.path,
            max_bytes=dlq_cfg.max_bytes,
            backup_count=dlq_cfg.backup_count,
        )
    if backend == "elasticsearch":
        return ElasticsearchDeadLetterQueue(
            index=dlq_cfg.index,
            client=client,
            elastic_config=elastic_cfg,
        )
    raise ValueError(
        f"Unsupported DLQ backend {dlq_cfg.backend!r}; expected 'jsonl' or 'elasticsearch'."
    )
