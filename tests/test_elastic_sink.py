"""Unit & contract tests for ElasticsearchAlertSink, ECS index template, and ILM policy (P1.2)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from core.presets import ecs_auth_profile
from core.siem.elastic_sink import ElasticsearchAlertSink
from tests.conftest import FakeESClient, make_siem_alert

DEPLOY_ES = Path(__file__).resolve().parents[1] / "deploy" / "elasticsearch"


def _alert(eid: str, tier: str = "ALERT"):
    return make_siem_alert(eid, tier)


def test_index_template_covers_to_ecs_dict_and_prevents_mapping_explosion() -> None:
    tmpl = json.loads((DEPLOY_ES / "index-template.json").read_text("utf-8"))
    props = tmpl["template"]["mappings"]["properties"]
    assert props["labels"]["type"] == "flattened"
    assert "entity" not in props
    assert props["source"]["properties"]["as"]["properties"]["number"]["type"] == "long"

    doc = _alert("e1").to_ecs_dict(profile=ecs_auth_profile())
    for top_key in doc:
        assert top_key in props, f"Missing top-level mapping for {top_key!r}"
    for ae_key in doc["anomaly_engine"]:
        assert ae_key in props["anomaly_engine"]["properties"], f"Missing anomaly_engine.{ae_key!r}"


def test_bulk_retry_only_429_and_account_400() -> None:
    client = FakeESClient(fail_429_once_id="e1", fail_400_id="e2")
    perm_failures: list[dict] = []
    sink = ElasticsearchAlertSink(
        client=client,
        profile=ecs_auth_profile(),
        batch_size=10,
        max_retries=2,
        backoff_base_sec=0.0,
        sleep_fn=lambda _: None,
        on_permanent_failure=lambda doc, res: perm_failures.append(res),
    )
    sink.emit(_alert("e1", "ALERT"))
    sink.emit(_alert("e2", "BLOCK"))
    sink.emit(_alert("e3", "ALLOW"))
    sink.close()

    assert sink.indexed_docs == 2  # e3 on first call, e1 on retry
    assert sink.failed_docs == 1  # e2 permanent 400
    assert len(perm_failures) == 1
    assert len(client.bulk_calls) == 2
    assert len(client.bulk_calls[1]) == 2  # only e1 retried


def test_min_tier_filter_and_template_provisioning() -> None:
    client = FakeESClient()
    sink = ElasticsearchAlertSink(client=client, min_tier="ALERT", batch_size=10)
    sink.ensure_ilm_policy()
    sink.ensure_index_template()
    assert len(client.ilm.calls) == 1
    assert len(client.indices.calls) == 1

    sink.emit(_alert("e-low", "ALLOW"))
    sink.emit(_alert("e-mfa", "MFA"))
    sink.emit(_alert("e-high", "ALERT"))
    sink.close()
    assert sink.indexed_docs == 1
    assert client.bulk_calls[0][0]["index"]["_id"] == "e-high"


def test_bulk_transport_error_retries_and_restores_buffer() -> None:
    class _FlakyClient(FakeESClient):
        def __init__(self, fail_times: int) -> None:
            super().__init__()
            self.fail_times = fail_times

        def bulk(self, *, operations: list[dict], refresh: str | None = None) -> dict:
            if self.fail_times > 0:
                self.fail_times -= 1
                raise ConnectionError("temporary network blip")
            return super().bulk(operations=operations, refresh=refresh)

    # Transient failure recovers via retry
    flaky = _FlakyClient(fail_times=1)
    sink = ElasticsearchAlertSink(client=flaky, batch_size=10, max_retries=2, backoff_base_sec=0.0, sleep_fn=lambda _: None)
    sink.emit(_alert("e1", "ALERT"))
    sink.flush()
    assert sink.indexed_docs == 1

    # Exhausted retries preserve buffer
    broken = _FlakyClient(fail_times=5)
    sink2 = ElasticsearchAlertSink(client=broken, batch_size=10, max_retries=1, backoff_base_sec=0.0, sleep_fn=lambda _: None)
    sink2.emit(_alert("e2", "ALERT"))
    try:
        sink2.flush()
        raise AssertionError("Expected ConnectionError")
    except ConnectionError:
        pass
    assert len(sink2._buffer) == 1


def test_bucket_rollup_interleaved_users_and_deferred_flush() -> None:
    from dataclasses import replace
    from datetime import timedelta

    client = FakeESClient()
    sink = ElasticsearchAlertSink(client=client, batch_size=20, enable_bucket_rollup=True, bucket_seconds=300)
    t0 = datetime(2024, 6, 1, 8, 0, 0)

    def _ev(eid: str, uid: str, ts: datetime, tier: str = "ALERT"):
        base = _alert(eid, tier)
        return replace(base, event=replace(base.event, entity_id=uid, timestamp=ts))

    sink.emit(_ev("a1", "alice", t0 + timedelta(seconds=10), "BLOCK"))
    sink.emit(_ev("b1", "bob", t0 + timedelta(seconds=20), "ALERT"))
    sink.flush()  # still inside the same 5m bucket -> must not emit partial bucket docs
    sink.emit(_ev("a2", "alice", t0 + timedelta(seconds=30), "ALLOW"))
    sink.close()  # closes open buckets

    all_docs = [op for call in client.bulk_calls for op in call[1::2]]
    buckets = [d for d in all_docs if d["anomaly_engine"].get("result_type") == "bucket"]
    assert len(buckets) == 2
    by_user = {b["user"]["id"]: b for b in buckets}
    assert by_user["alice"]["anomaly_engine"]["record_count"] == 2
    assert by_user["alice"]["anomaly_engine"]["tier"] == "BLOCK"
    assert by_user["bob"]["anomaly_engine"]["record_count"] == 1


def test_flush_chunks_by_batch_size_and_skips_4xx_retries_and_closes_client() -> None:
    import pytest

    client = FakeESClient()
    sink = ElasticsearchAlertSink(client=client, batch_size=2, max_retries=2, backoff_base_sec=0.0, sleep_fn=lambda _: None)
    # Manually enqueue 5 docs directly to test flush() chunking independent of emit()
    with sink._lock:
        for i in range(5):
            a = _alert(f"chunk-{i}", "ALERT")
            sink._buffer.append((a.event.event_id, a.to_ecs_dict()))
    sink.flush()
    assert [len(c) // 2 for c in client.bulk_calls] == [2, 2, 1]
    assert sink.indexed_docs == 5

    # Non-retryable 4xx transport errors (400/401/403) must fail fast without retrying
    for code in (400, 401, 403):
        class _StatusError(Exception):
            status_code = code

        class _Client4xx(FakeESClient):
            def __init__(self) -> None:
                super().__init__()
                self.attempts = 0

            def bulk(self, *, operations: list[dict], refresh: str | None = None) -> dict:
                self.attempts += 1
                raise _StatusError(f"HTTP {code}")

        bad_client = _Client4xx()
        sink_bad = ElasticsearchAlertSink(
            client=bad_client, batch_size=10, max_retries=3, backoff_base_sec=0.0, sleep_fn=lambda _: None
        )
        sink_bad._owns_client = True
        sink_bad.emit(_alert(f"fail-{code}", "ALERT"))
        with pytest.raises(_StatusError):
            sink_bad.close()
        assert bad_client.attempts == 1
        assert bad_client.closed is True
