"""Shared pytest fixtures and lightweight fakes for SIEM & Elasticsearch tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from core.siem.config import ApiConfig, DetectorConfig, ElasticConfig, StateConfig, WorkerConfig
from core.siem.schema import EventRecord, SIEMAlert


class FakeESError(Exception):
    """Minimal Elasticsearch-style exception carrying an HTTP ``status_code``."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeILM:
    def __init__(self) -> None:
        self.policies: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def put_lifecycle(self, *, name: str, body: dict[str, Any]) -> dict[str, Any]:
        self.policies[name] = body
        self.calls.append((name, body))
        return {"acknowledged": True}


class FakeIndices:
    def __init__(self) -> None:
        self.templates: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def put_index_template(self, *, name: str, body: dict[str, Any]) -> dict[str, Any]:
        self.templates[name] = body
        self.calls.append((name, body))
        return {"acknowledged": True}


class FakeCluster:
    def health(self) -> dict[str, Any]:
        return {"status": "yellow", "number_of_nodes": 1}


class FakeESClient:
    """In-memory Elasticsearch fake matching ``elasticsearch>=8.15.0`` keyword signatures."""

    def __init__(
        self,
        *,
        indices: dict[str, list[dict[str, Any]]] | None = None,
        docs: list[dict[str, Any]] | None = None,
        default_index: str = "logs-auth-*",
        fail_search: bool = False,
        fail_pit_once: bool = False,
        transient_failures: int = 0,
        fail_429_once_id: str | None = None,
        fail_400_id: str | None = None,
    ) -> None:
        self.ilm = FakeILM()
        self.indices = FakeIndices()
        self.cluster = FakeCluster()
        self.store: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in (indices or {}).items()}
        self.default_index = default_index
        if docs is not None:
            self.store.setdefault(default_index, []).extend(docs)
        self.fail_search = fail_search
        self.fail_pit_once = fail_pit_once
        self.transient_failures = transient_failures
        self.fail_429_once_id = fail_429_once_id
        self.fail_400_id = fail_400_id
        self.pit_counter = 0
        self.pit_index: dict[str, str] = {}
        self.closed_pits: list[str] = []
        self.search_bodies: list[dict[str, Any]] = []
        self.bulk_calls: list[list[dict[str, Any]]] = []
        self.closed = False

    def info(self) -> dict[str, Any]:
        return {"cluster_name": "test-cluster", "version": {"number": "9.6.0"}}

    def count(self, *, index: str) -> dict[str, Any]:
        if index not in self.store:
            raise FakeESError(f"index_not_found_exception: {index}", status_code=404)
        return {"count": len(self.store[index])}

    def open_point_in_time(self, *, index: str, keep_alive: str) -> dict[str, Any]:
        if self.fail_search:
            raise RuntimeError("cluster unreachable")
        self.pit_counter += 1
        pit_id = f"pit-{self.pit_counter}"
        self.pit_index[pit_id] = index
        return {"id": pit_id}

    def close_point_in_time(self, *, id: str) -> dict[str, Any]:
        self.closed_pits.append(id)
        return {"succeeded": True}

    def search(self, *, body: dict[str, Any]) -> dict[str, Any]:
        self.search_bodies.append(body)
        if self.fail_search:
            raise RuntimeError("cluster unreachable")
        if self.transient_failures > 0:
            self.transient_failures -= 1
            raise FakeESError("503 Service Unavailable", status_code=503)
        if self.fail_pit_once:
            self.fail_pit_once = False
            raise FakeESError("search_context_missing_exception", status_code=404)

        pit_id = body["pit"]["id"]
        idx = self.pit_index.get(pit_id, self.default_index)
        docs = self.store.get(idx, [])
        size = int(body.get("size", 200))
        search_after = body.get("search_after")
        start = int(search_after[1]) + 1 if search_after is not None else 0
        slice_docs = docs[start : start + size]
        hits = [
            {
                "_index": idx,
                "_id": doc.get("event", {}).get("id", f"doc-{start + i}"),
                "_source": doc,
                "sort": [doc.get("@timestamp", ""), start + i],
            }
            for i, doc in enumerate(slice_docs)
        ]
        return {"pit_id": pit_id, "hits": {"hits": hits}}

    def bulk(self, *, operations: list[dict[str, Any]], refresh: str | None = None) -> dict[str, Any]:
        self.bulk_calls.append(operations)
        items = []
        has_errors = False
        for i in range(0, len(operations), 2):
            action_meta = operations[i]
            action_name = next(iter(action_meta))
            meta = action_meta[action_name]
            doc = operations[i + 1]
            idx = meta.get("_index", "")
            doc_id = meta.get("_id")
            if self.fail_429_once_id is not None and self.fail_429_once_id == doc_id:
                self.fail_429_once_id = None
                has_errors = True
                items.append({action_name: {"_id": doc_id, "status": 429, "error": {"type": "es_rejected_execution_exception"}}})
            elif self.fail_400_id is not None and self.fail_400_id == doc_id:
                has_errors = True
                items.append({action_name: {"_id": doc_id, "status": 400, "error": {"type": "mapper_parsing_exception"}}})
            else:
                self.store.setdefault(idx, []).append(doc)
                items.append({action_name: {"_index": idx, "_id": doc_id, "status": 201}})
        return {"errors": has_errors, "items": items}

    def close(self) -> None:
        self.closed = True


def make_ecs_event(
    user_id: str,
    idx: int,
    ts: datetime | None = None,
    *,
    ip: str = "10.0.0.1",
    country: str = "US",
    city: str = "Mountain View",
    asn: int | str = 15169,
    outcome: str = "success",
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build a valid ECS authentication event dictionary."""
    event_ts = ts if ts is not None else (datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx))
    return {
        "@timestamp": event_ts.isoformat(),
        "ecs": {"version": "8.11.0"},
        "event": {
            "id": event_id if event_id is not None else f"{user_id}-ev-{idx}",
            "category": ["authentication"],
            "outcome": outcome,
        },
        "user": {"id": user_id, "name": user_id},
        "source": {
            "ip": ip,
            "as": {"number": asn},
            "geo": {"country_iso_code": country, "city_name": city},
        },
        "user_agent": {
            "original": "Mozilla/5.0",
            "name": "Chrome",
            "os": {"full": "macOS 15"},
            "device": {"name": "Mac"},
        },
    }


def make_siem_alert(
    event_id: str,
    tier: str = "ALERT",
    *,
    entity_id: str = "alice",
    ts: datetime | None = None,
    event_index: int = 1,
    score: float = 0.42,
    dataset_id: str = "ecs_auth",
) -> SIEMAlert:
    """Build a deterministic ``SIEMAlert`` instance for sink/template tests."""
    level = {"ALLOW": 0, "MFA": 1, "ALERT": 2, "BLOCK": 3}[tier]
    ev = EventRecord(
        event_id=event_id,
        timestamp=ts if ts is not None else datetime(2024, 6, 1, 8, 0, 0),
        entity_id=entity_id,
        fields={"source.ip": "10.0.0.1", "source.geo.country_iso_code": "US", "event.outcome": "success"},
        source="elasticsearch",
    )
    return SIEMAlert(
        event=ev,
        event_index=event_index,
        score=score,
        scoring_mode="mse",
        percentile=0.99,
        threshold=0.25,
        tier=tier,
        tier_level=level,
        ml_tier=tier,
        escalated=False,
        triggered_rules=[],
        top_reasons=[{"feature": "log_time_delta", "contribution": 0.5, "value": 1.2, "description": "spike"}],
        inference_ms=1.5,
        dataset_id=dataset_id,
    )


@pytest.fixture
def worker_config(tmp_path: Path) -> WorkerConfig:
    """Return a minimal isolated ``WorkerConfig`` backed by ``tmp_path``."""
    return WorkerConfig(
        elastic=ElasticConfig(
            source_index="rba-lstm-demo-auth",
            alert_index="rba-lstm-alerts",
            batch_size=50,
        ),
        state=StateConfig(db_path=str(tmp_path / "state.db")),
        detector=DetectorConfig(seq_len=3, warmup_events=4, hidden_dim=8, num_layers=1),
        api=ApiConfig(enabled=False),
    )
