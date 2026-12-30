"""Unit & contract tests for ElasticsearchEventSource (P1.1) using a fake ES client."""

from __future__ import annotations

import sys

from core.siem.elastic_source import ElasticsearchEventSource, SQLiteCursorStore


class _PitExpiredError(Exception):
    status_code = 404


class _TransientError(Exception):
    status_code = 503


class _FakeESClient:
    def __init__(self, docs: list[dict], *, fail_pit_once: bool = False, transient_failures: int = 0) -> None:
        self.docs = docs
        self.fail_pit_once = fail_pit_once
        self.transient_failures = transient_failures
        self.pit_counter = 0
        self.closed_pits: list[str] = []
        self.search_bodies: list[dict] = []

    def open_point_in_time(self, *, index: str, keep_alive: str) -> dict:
        self.pit_counter += 1
        return {"id": f"pit-{self.pit_counter}"}

    def close_point_in_time(self, *, id: str) -> dict:
        self.closed_pits.append(id)
        return {"succeeded": True}

    def search(self, *, body: dict) -> dict:
        self.search_bodies.append(body)
        if self.transient_failures > 0:
            self.transient_failures -= 1
            raise _TransientError("503 Service Unavailable")
        if self.fail_pit_once:
            self.fail_pit_once = False
            raise _PitExpiredError("search_context_missing_exception")

        size = body["size"]
        after = body.get("search_after")
        start = 0
        if after is not None:
            start = int(after[1]) + 1
        page = self.docs[start : start + size]
        hits = [
            {
                "_id": f"doc-{start + i}",
                "_source": d,
                "sort": [d["@timestamp"], start + i],
            }
            for i, d in enumerate(page)
        ]
        return {"pit_id": body["pit"]["id"], "hits": {"hits": hits}}


def _ecs_doc(i: int) -> dict:
    return {
        "@timestamp": f"2024-06-01T08:{i:02d}:00.000Z",
        "user": {"name": f"user_{i % 2}"},
        "source": {"ip": "10.0.0.5", "geo": {"country_iso_code": "US"}, "as": {"number": "7922"}},
        "event": {"id": f"ev-{i}", "category": "authentication", "outcome": "success"},
    }


def test_pit_search_after_pagination_and_query_dsl(tmp_path) -> None:
    docs = [_ecs_doc(i) for i in range(5)]
    client = _FakeESClient(docs)
    store = SQLiteCursorStore(tmp_path / "cursor.db")
    src = ElasticsearchEventSource(
        index="logs-auth-*", client=client, batch_size=2, cursor_store=store, source_name="auth"
    )

    received = []
    while (ev := src.next_event()) is not None:
        received.append(ev)

    assert [e.event_id for e in received] == [f"ev-{i}" for i in range(5)]
    first_body = client.search_bodies[0]
    assert first_body["track_total_hits"] is False
    assert "filter" in first_body["query"]["bool"]
    assert first_body["sort"] == [{"@timestamp": "asc"}, {"_shard_doc": "asc"}]
    src.close()
    assert "pit-1" in client.closed_pits
    assert len(client.closed_pits) == client.pit_counter
    store.close()


def test_cursor_persists_across_restart(tmp_path) -> None:
    docs = [_ecs_doc(i) for i in range(4)]
    db = tmp_path / "cursor.db"
    store1 = SQLiteCursorStore(db)
    src1 = ElasticsearchEventSource(client=_FakeESClient(docs), batch_size=2, cursor_store=store1, source_name="s")
    batch1 = src1.poll_batch()
    assert [e.event_id for e in batch1] == ["ev-0", "ev-1"]
    src1.close()
    store1.close()

    store2 = SQLiteCursorStore(db)
    src2 = ElasticsearchEventSource(client=_FakeESClient(docs), batch_size=2, cursor_store=store2, source_name="s")
    batch2 = src2.poll_batch()
    assert [e.event_id for e in batch2] == ["ev-2", "ev-3"]
    src2.close()
    store2.close()


def test_pit_expiry_and_transient_retry(tmp_path) -> None:
    docs = [_ecs_doc(i) for i in range(2)]
    client = _FakeESClient(docs, fail_pit_once=True, transient_failures=2)
    src = ElasticsearchEventSource(
        client=client, batch_size=5, max_retries=3, backoff_base_sec=0.0, sleep_fn=lambda _: None
    )
    batch = src.poll_batch()
    assert [e.event_id for e in batch] == ["ev-0", "ev-1"]
    assert client.pit_counter == 2
    src.close()


def test_malformed_hit_skipped_and_no_elasticsearch_import_leak() -> None:
    docs = [_ecs_doc(0)]
    client = _FakeESClient(docs)
    # Inject a malformed hit without _source
    orig_search = client.search

    def _search_with_bad(*, body: dict) -> dict:
        res = orig_search(body=body)
        res["hits"]["hits"].insert(0, {"_id": "bad", "_source": "not-a-dict", "sort": ["2024-06-01T07:59:00Z", -1]})
        return res

    client.search = _search_with_bad  # type: ignore[method-assign]
    src = ElasticsearchEventSource(client=client, batch_size=5)
    batch = src.poll_batch()
    assert len(batch) == 1 and batch[0].event_id == "ev-0"
    assert src.malformed_hits == 1
    assert "elasticsearch" not in sys.modules
    src.close()


def test_auto_commit_false_defers_cursor_persistence(tmp_path) -> None:
    docs = [_ecs_doc(i) for i in range(4)]
    db = tmp_path / "defer.db"
    store = SQLiteCursorStore(db)
    src = ElasticsearchEventSource(
        client=_FakeESClient(docs), batch_size=2, cursor_store=store, source_name="s", auto_commit=False
    )
    batch1 = src.poll_batch()
    assert [e.event_id for e in batch1] == ["ev-0", "ev-1"]
    assert store.load("s").last_sort is None  # not persisted until commit_cursor()
    src.commit_cursor()
    assert store.load("s").last_sort is not None
    src.close()
    store.close()


def test_pit_refreshes_after_short_batch_and_deduplicates_boundary_events(tmp_path) -> None:
    """Newly indexed events after the initial PIT snapshot must be ingested once the PIT refreshes."""

    class _SnapshotFakeESClient:
        def __init__(self, initial_docs: list[dict]) -> None:
            self.live_docs = list(initial_docs)
            self.snapshots: dict[str, list[dict]] = {}
            self.pit_counter = 0
            self.closed_pits: list[str] = []
            self.search_bodies: list[dict] = []

        def open_point_in_time(self, *, index: str, keep_alive: str) -> dict:
            self.pit_counter += 1
            pid = f"pit-{self.pit_counter}"
            self.snapshots[pid] = list(self.live_docs)
            return {"id": pid}

        def close_point_in_time(self, *, id: str) -> dict:
            self.closed_pits.append(id)
            self.snapshots.pop(id, None)
            return {"succeeded": True}

        def search(self, *, body: dict) -> dict:
            self.search_bodies.append(body)
            snap = self.snapshots[body["pit"]["id"]]
            gte = None
            for flt in body["query"]["bool"]["filter"]:
                if "range" in flt and "@timestamp" in flt["range"]:
                    gte = flt["range"]["@timestamp"]["gte"]
            filtered = [d for d in snap if gte is None or d["@timestamp"] >= gte]
            after = body.get("search_after")
            start = int(after[1]) + 1 if after is not None else 0
            page = filtered[start : start + body["size"]]
            hits = [
                {"_id": d["event"]["id"], "_source": d, "sort": [d["@timestamp"], start + i]}
                for i, d in enumerate(page)
            ]
            return {"pit_id": body["pit"]["id"], "hits": {"hits": hits}}

    client = _SnapshotFakeESClient([_ecs_doc(0)])
    src = ElasticsearchEventSource(client=client, batch_size=5)

    first = src.poll_batch()
    assert [e.event_id for e in first] == ["ev-0"]
    assert client.closed_pits == ["pit-1"]

    # Index a new live event after pit-1 snapshot was taken
    client.live_docs.append(_ecs_doc(1))

    second = src.poll_batch()
    assert [e.event_id for e in second] == ["ev-1"]  # ev-0 deduplicated at @timestamp boundary
    assert client.pit_counter == 2
    assert client.closed_pits == ["pit-1", "pit-2"]
    src.close()


def test_dlq_payload_redacts_secrets_and_caps_size(tmp_path: Path) -> None:
    import stat

    from core.siem.elastic_source import _sanitize_dlq_payload

    hit = {
        "_id": "doc-1",
        "_source": {
            "user": {"name": "alice", "password": "super-secret-password"},
            "http": {"headers": {"Authorization": "Bearer tok-123"}},
            "note": "ok",
        },
    }
    clean = _sanitize_dlq_payload(hit)
    assert clean["_source"]["user"]["password"] == "[REDACTED]"
    assert clean["_source"]["http"]["headers"]["Authorization"] == "[REDACTED]"
    assert clean["_source"]["note"] == "ok"

    huge = {"_id": "doc-2", "_source": {"blob": "A" * 20_000}}
    capped = _sanitize_dlq_payload(huge, max_bytes=1024)
    assert capped["_truncated"] is True
    assert capped["_original_bytes"] > 1024
    assert len(capped["preview"].encode("utf-8")) <= 1024

    db_path = tmp_path / "cursor_perms.db"
    store = SQLiteCursorStore(db_path)
    try:
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    finally:
        store.close()
