"""Elasticsearch Bulk AlertSink with explicit ECS template & ILM provisioning (P1.2)."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.schema import DatasetProfile
from core.siem.schema import BucketRollupAggregator, SIEMAlert

logger = logging.getLogger(__name__)

_TIER_ORDER: dict[str, int] = {"ALLOW": 0, "MFA": 1, "ALERT": 2, "BLOCK": 3}
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_DEPLOY_ES_DIR = Path(__file__).resolve().parents[2] / "deploy" / "elasticsearch"


class ElasticsearchAlertSink:
    """Idempotent Bulk AlertSink writing SIEMAlert.to_ecs_dict() with per-item retry."""

    def __init__(
        self,
        *,
        index: str = "rba-lstm-alerts",
        client: Any | None = None,
        es_url: str | None = None,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        verify_certs: bool = True,
        profile: DatasetProfile | None = None,
        min_tier: str = "ALLOW",
        batch_size: int = 200,
        flush_interval_sec: float = 5.0,
        max_retries: int = 3,
        backoff_base_sec: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_permanent_failure: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        enable_bucket_rollup: bool = False,
        bucket_seconds: int = 300,
    ) -> None:
        tier_key = min_tier.upper()
        if tier_key not in _TIER_ORDER:
            raise ValueError(f"Unsupported min_tier {min_tier!r}; expected one of {tuple(_TIER_ORDER)}")
        self.index = index
        self.profile = profile
        self.min_tier_level = _TIER_ORDER[tier_key]
        self.batch_size = max(1, int(batch_size))
        self.flush_interval_sec = max(0.1, float(flush_interval_sec))
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        self._sleep = sleep_fn
        self._on_permanent_failure = on_permanent_failure
        self._bucket_aggregator = (
            BucketRollupAggregator(bucket_seconds=bucket_seconds) if enable_bucket_rollup else None
        )

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            from elasticsearch import Elasticsearch  # lazy: elastic extra
            from core.siem.live_session import normalize_api_key

            kwargs: dict[str, Any] = {"verify_certs": verify_certs}
            norm_key = normalize_api_key(api_key)
            if norm_key:
                kwargs["api_key"] = norm_key
            elif username and password:
                kwargs["basic_auth"] = (username, password)
            self._client = Elasticsearch(es_url or "http://localhost:9200", **kwargs)
            self._owns_client = True

        self._lock = threading.Lock()
        self._buffer: list[tuple[str, dict[str, Any]]] = []
        self._latest_ts: Any = None
        self._last_flush = time.monotonic()
        self.indexed_docs: int = 0
        self.failed_docs: int = 0

    def ensure_ilm_policy(self, policy_name: str = "rba-lstm-alerts-policy", path: Path | None = None) -> None:
        src = path or (_DEPLOY_ES_DIR / "ilm-policy.json")
        body = json.loads(src.read_text(encoding="utf-8"))
        self._client.ilm.put_lifecycle(name=policy_name, body=body)

    def ensure_index_template(
        self, template_name: str = "rba-lstm-alerts-template", path: Path | None = None
    ) -> None:
        src = path or (_DEPLOY_ES_DIR / "index-template.json")
        body = json.loads(src.read_text(encoding="utf-8"))
        self._client.indices.put_index_template(name=template_name, body=body)

    def emit(self, alert: SIEMAlert) -> None:
        if alert.tier_level < self.min_tier_level:
            return
        doc = alert.to_ecs_dict(profile=self.profile)
        doc_id = str(alert.event.event_id)
        should_flush = False
        with self._lock:
            self._buffer.append((doc_id, doc))
            ev_ts = alert.event.timestamp
            if self._latest_ts is None or ev_ts > self._latest_ts:
                self._latest_ts = ev_ts
            if self._bucket_aggregator is not None:
                bucket_doc = self._bucket_aggregator.add(alert)
                if bucket_doc is not None:
                    self._buffer.append((str(bucket_doc["event"]["id"]), bucket_doc))
            if len(self._buffer) >= self.batch_size or (time.monotonic() - self._last_flush) >= self.flush_interval_sec:
                should_flush = True
        if should_flush:
            self.flush()

    def _send_bulk(self, items: list[tuple[str, dict[str, Any]]]) -> None:
        pending = list(items)
        attempt = 0
        while pending:
            ops: list[dict[str, Any]] = []
            for doc_id, doc in pending:
                ops.append({"index": {"_index": self.index, "_id": doc_id}})
                ops.append(doc)

            try:
                resp = self._client.bulk(operations=ops)
            except Exception as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.backoff_base_sec * (2**attempt) + random.uniform(0.0, 0.1 * self.backoff_base_sec)
                attempt += 1
                logger.warning("ES bulk transport retry %d/%d after error: %s", attempt, self.max_retries, exc)
                self._sleep(delay)
                continue
            if not resp.get("errors"):
                self.indexed_docs += len(pending)
                return

            retryable: list[tuple[str, dict[str, Any]]] = []
            for pair, item_res in zip(pending, resp.get("items", [])):
                action_res = next(iter(item_res.values()))
                status = int(action_res.get("status", 200))
                if status < 300:
                    self.indexed_docs += 1
                    continue
                if status in _RETRYABLE_STATUSES and attempt < self.max_retries:
                    retryable.append(pair)
                else:
                    self.failed_docs += 1
                    logger.warning("Permanent ES bulk item failure (status=%s): %s", status, action_res.get("error"))
                    if self._on_permanent_failure is not None:
                        self._on_permanent_failure(pair[1], action_res)

            if not retryable:
                return
            delay = self.backoff_base_sec * (2**attempt) + random.uniform(0.0, 0.1 * self.backoff_base_sec)
            attempt += 1
            self._sleep(delay)
            pending = retryable

    def flush(self) -> None:
        with self._lock:
            if self._bucket_aggregator is not None and self._latest_ts is not None:
                for bucket_doc in self._bucket_aggregator.flush_closed(self._latest_ts):
                    self._buffer.append((str(bucket_doc["event"]["id"]), bucket_doc))
            if not self._buffer:
                return
            batch = self._buffer
            self._buffer = []
            self._last_flush = time.monotonic()
        try:
            self._send_bulk(batch)
        except Exception:
            with self._lock:
                self._buffer = batch + self._buffer
            raise

    def close(self) -> None:
        with self._lock:
            if self._bucket_aggregator is not None:
                for bucket_doc in self._bucket_aggregator.flush():
                    self._buffer.append((str(bucket_doc["event"]["id"]), bucket_doc))
        self.flush()
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()
