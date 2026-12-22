"""Unit & integration tests for core.siem.live_session using a fake Elasticsearch client."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from core.presets import ecs_auth_profile
from core.siem.adapters import InMemorySink
from core.siem.config import ApiConfig, DetectorConfig, ElasticConfig, StateConfig, WorkerConfig
from core.siem.live_session import (
    CompositeAlertSink,
    LiveElasticSession,
    derive_write_index,
    format_elasticsearch_error,
    load_elastic_env_file,
    normalize_api_key,
    provision_elasticsearch_assets,
)
from core.siem.live_session import (
    test_elasticsearch_connection as check_elasticsearch_connection,
)
from core.siem.schema import EventRecord


class _NotFoundError(Exception):
    status_code = 404


class _FakeILM:
    def __init__(self) -> None:
        self.policies: dict[str, dict[str, Any]] = {}

    def put_lifecycle(self, *, name: str, body: dict[str, Any]) -> dict[str, Any]:
        self.policies[name] = body
        return {"acknowledged": True}


class _FakeIndices:
    def __init__(self) -> None:
        self.templates: dict[str, dict[str, Any]] = {}

    def put_index_template(self, *, name: str, body: dict[str, Any]) -> dict[str, Any]:
        self.templates[name] = body
        return {"acknowledged": True}


class _FakeCluster:
    def health(self) -> dict[str, Any]:
        return {"status": "yellow", "number_of_nodes": 1}


class _FakeESClient:
    def __init__(
        self,
        *,
        indices: dict[str, list[dict[str, Any]]] | None = None,
        fail_search: bool = False,
    ) -> None:
        self.ilm = _FakeILM()
        self.indices = _FakeIndices()
        self.cluster = _FakeCluster()
        self.store: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in (indices or {}).items()}
        self.fail_search = fail_search
        self.pit_counter = 0
        self.pit_index: dict[str, str] = {}
        self.closed_pits: list[str] = []
        self.closed = False

    def info(self) -> dict[str, Any]:
        return {"cluster_name": "test-cluster", "version": {"number": "9.6.0"}}

    def count(self, *, index: str) -> dict[str, Any]:
        if index not in self.store:
            raise _NotFoundError(f"index_not_found_exception: {index}")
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
        if self.fail_search:
            raise RuntimeError("cluster unreachable")
        pit_id = body["pit"]["id"]
        idx = self.pit_index[pit_id]
        docs = self.store.get(idx, [])
        size = int(body.get("size", 200))
        search_after = body.get("search_after")
        start = 0
        if search_after is not None:
            last_doc_id = int(search_after[1])
            start = last_doc_id + 1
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
        items = []
        for i in range(0, len(operations), 2):
            action_meta = operations[i]
            action_name = next(iter(action_meta))
            meta = action_meta[action_name]
            doc = operations[i + 1]
            idx = meta["_index"]
            self.store.setdefault(idx, []).append(doc)
            items.append({action_name: {"_index": idx, "_id": meta.get("_id"), "status": 201}})
        return {"errors": False, "items": items}

    def close(self) -> None:
        self.closed = True


def _sample_ecs_event(user_id: str, idx: int, ts: datetime) -> dict[str, Any]:
    return {
        "@timestamp": ts.isoformat(),
        "ecs": {"version": "8.11.0"},
        "event": {
            "id": f"{user_id}-ev-{idx}",
            "category": ["authentication"],
            "outcome": "success",
        },
        "user": {"id": user_id, "name": user_id},
        "source": {
            "ip": "10.0.0.1",
            "as": {"number": 15169},
            "geo": {"country_iso_code": "US", "city_name": "Mountain View"},
        },
        "user_agent": {
            "original": "Mozilla/5.0",
            "name": "Chrome",
            "os": {"full": "macOS 15"},
            "device": {"name": "Mac"},
        },
    }


def test_load_elastic_env_file_supports_local_and_rba_vars(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "ES_LOCAL_PORT=9201",
                "KIBANA_LOCAL_PORT=5602",
                "ES_LOCAL_PASSWORD=secret-pw",
                "export RBA_LSTM_ES_URL='http://127.0.0.1:${ES_LOCAL_PORT}'",
                "RBA_LSTM_SOURCE_INDEX=custom-auth",
                "RBA_LSTM_ALERT_INDEX=custom-alerts",
                "RBA_LSTM_ES_VERIFY_CERTS=false",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_elastic_env_file(env_file)
    assert loaded["url"] == "http://127.0.0.1:9201"
    assert loaded["kibana_url"] == "http://localhost:5602"
    assert loaded["username"] == "elastic"
    assert loaded["password"] == "secret-pw"
    assert loaded["source_index"] == "custom-auth"
    assert loaded["alert_index"] == "custom-alerts"
    assert loaded["verify_certs"] is False


def test_connection_and_provisioning_helpers() -> None:
    fake = _FakeESClient(indices={"rba-lstm-demo-auth": [{"event": {"id": "1"}}]})
    cfg = ElasticConfig(source_index="rba-lstm-demo-auth", alert_index="rba-lstm-alerts")

    info = check_elasticsearch_connection(cfg, client=fake)
    assert info["ok"] is True
    assert info["version"] == "9.6.0"
    assert info["source_index_exists"] is True
    assert info["source_doc_count"] == 1
    assert info["alert_index_exists"] is False
    assert info["alert_doc_count"] == 0

    prov = provision_elasticsearch_assets(cfg, client=fake)
    assert prov["ok"] is True
    assert "rba-lstm-alerts-policy" in fake.ilm.policies
    assert "rba-lstm-alerts-template" in fake.indices.templates


def test_derive_write_index() -> None:
    assert derive_write_index("rba-lstm-demo-auth") == "rba-lstm-demo-auth"
    assert derive_write_index("logs-auth-*") == "logs-auth-default"


def test_composite_alert_sink_forwards_all_calls() -> None:
    class _SpySink:
        def __init__(self) -> None:
            self.emitted = 0
            self.flushed = 0
            self.closed = 0

        def emit(self, alert: Any) -> None:
            self.emitted += 1

        def flush(self) -> None:
            self.flushed += 1

        def close(self) -> None:
            self.closed += 1

    s1, s2 = _SpySink(), _SpySink()
    comp = CompositeAlertSink([s1, s2])
    comp.emit(object())  # type: ignore[arg-type]
    comp.flush()
    comp.close()
    assert (s1.emitted, s1.flushed, s1.closed) == (1, 1, 1)
    assert (s2.emitted, s2.flushed, s2.closed) == (1, 1, 1)


def test_live_elastic_session_poll_inject_feedback_and_error_handling(tmp_path: Path) -> None:
    base_ts = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    src_docs = [
        _sample_ecs_event("alice", i, base_ts + timedelta(minutes=i)) for i in range(6)
    ] + [
        _sample_ecs_event("bob", i, base_ts + timedelta(minutes=10 + i)) for i in range(6)
    ]
    fake = _FakeESClient(indices={"rba-lstm-demo-auth": src_docs})
    cfg = WorkerConfig(
        elastic=ElasticConfig(
            source_index="rba-lstm-demo-auth",
            alert_index="rba-lstm-alerts",
            batch_size=50,
        ),
        state=StateConfig(db_path=str(tmp_path / "state.db")),
        detector=DetectorConfig(seq_len=3, warmup_events=4, hidden_dim=8, num_layers=1),
        api=ApiConfig(enabled=False),
    )
    session = LiveElasticSession(cfg, client=fake, ensure_template=True, reset_state=True)
    try:
        res = session.poll_once()
        assert res["processed"] == 12
        assert res["emitted"] == 12
        assert session.active_users() == ["alice", "bob"]
        assert len(session.mem_sink.alerts) == 12
        assert len(fake.store["rba-lstm-alerts"]) == 12

        # Live config update propagates to active detectors
        session.update_detector_config(
            sigma=4.5,
            scoring_mode="mse",
            enable_rule_escalation=False,
            adaptive_threshold=False,
        )
        alice_det = session.worker.manager.get_detector("alice")
        assert alice_det is not None
        assert alice_det.sigma == 4.5

        # Submit feedback updates both detector and exact matching alert in memory
        bob_last_idx = max(a.event_index for a in session.mem_sink.alerts if a.event.entity_id == "bob")
        fb = session.submit_feedback("bob", bob_last_idx, "false_positive")
        assert fb["tag"] == "false_positive"
        bob_ev = next(a for a in session.mem_sink.alerts if a.event.entity_id == "bob" and a.event_index == bob_last_idx)
        alice_ev = next(a for a in session.mem_sink.alerts if a.event.entity_id == "alice" and a.event_index == bob_last_idx)
        assert bob_ev.analyst_tag == "false_positive"
        assert alice_ev.analyst_tag == "default"

        # Inject a new ECS event directly into Elasticsearch source index and poll it
        new_ev = EventRecord.from_ecs_dict(_sample_ecs_event("alice", 99, base_ts + timedelta(hours=2)))
        injected_n = session.inject_events_to_source([new_ev])
        assert injected_n == 1
        res2 = session.poll_once()
        assert res2["processed"] == 1
        assert len(session.mem_sink.alerts) == 13

        # Graceful poll error capture
        fake.fail_search = True
        err_res = session.poll_once()
        assert "error" in err_res
        assert session.status_snapshot()["last_error"] is not None
    finally:
        session.close()


def test_in_memory_sink_still_compatible_with_ecs_profile() -> None:
    sink = InMemorySink()
    assert sink.alerts == []
    assert ecs_auth_profile().timestamp_col == "@timestamp"


def test_normalize_api_key_handles_all_formats() -> None:
    assert normalize_api_key(None) is None
    assert normalize_api_key("   ") is None
    assert normalize_api_key("  abc123encoded==  ") == "abc123encoded=="
    assert normalize_api_key("ApiKey abc123encoded==") == "abc123encoded=="
    assert normalize_api_key("apikey abc123encoded==") == "abc123encoded=="
    assert normalize_api_key("key_id:key_secret") == ("key_id", "key_secret")
    assert normalize_api_key("ApiKey key_id:key_secret") == ("key_id", "key_secret")


def test_format_elasticsearch_error_includes_additional_credentials_detail() -> None:
    class _FakeAuthErr(Exception):
        def __init__(self, msg: str, body: dict[str, Any] | None = None) -> None:
            super().__init__(msg)
            self.body = body

    plain = _FakeAuthErr("AuthenticationException(401, 'security_exception')")
    assert format_elasticsearch_error(plain) == "AuthenticationException(401, 'security_exception')"

    detailed = _FakeAuthErr(
        "AuthenticationException(401, 'security_exception')",
        body={
            "error": {
                "type": "security_exception",
                "additional_unsuccessful_credentials": "API key: unable to find apikey with id abc123",
            }
        },
    )
    msg = format_elasticsearch_error(detailed)
    assert "AuthenticationException(401, 'security_exception')" in msg
    assert "API key: unable to find apikey with id abc123" in msg


def test_generate_synthetic_entity_without_saving_parquet(tmp_path: Path) -> None:
    from core.synthetic import generate_synthetic_entity

    prof = ecs_auth_profile()
    df, out_path, sdv_rep = generate_synthetic_entity(
        prof,
        num_events=45,
        scenario="impossible_travel",
        entity_id="synth_mem_01",
        seed=7,
        output_dir=str(tmp_path),
        synthesizer="heuristic",
        save_parquet=False,
    )
    assert df.height >= 25
    assert out_path == ""
    assert sdv_rep is None
    assert list(tmp_path.iterdir()) == []


def test_seed_synthetic_entity_to_source_uses_synthetic_module(tmp_path: Path) -> None:
    fake = _FakeESClient()
    cfg = WorkerConfig(
        elastic=ElasticConfig(
            source_index="rba-lstm-demo-auth",
            alert_index="rba-lstm-alerts",
            batch_size=50,
        ),
        state=StateConfig(db_path=str(tmp_path / "state.db")),
        detector=DetectorConfig(seq_len=4, warmup_events=10, hidden_dim=8, num_layers=1),
        api=ApiConfig(enabled=False),
    )
    session = LiveElasticSession(cfg, client=fake, ensure_template=True, reset_state=True)
    try:
        res = session.seed_synthetic_entity_to_source(
            user_id="synth_es_01",
            num_events=40,
            scenario="brute_force_burst",
            synthesizer="heuristic",
            seed=99,
            evaluate_sdv=False,
            align_to_now=True,
        )
        assert res["indexed"] >= 25
        assert res["user_id"] == "synth_es_01"
        assert res["scenario"] == "brute_force_burst"
        stored = fake.store["rba-lstm-demo-auth"]
        assert len(stored) == res["indexed"]
        last_ts = datetime.fromisoformat(stored[-1]["@timestamp"].replace("Z", "+00:00"))
        assert abs((datetime.now(UTC) - last_ts).total_seconds()) < 10.0

        poll_res = session.poll_once()
        assert poll_res["processed"] == res["indexed"]
        assert "synth_es_01" in session.active_users()
    finally:
        session.close()


def test_index_dataframe_to_elasticsearch_chunks_and_maps_rba_profile() -> None:
    from core.presets import rba_dataset_profile
    from core.siem.live_session import index_dataframe_to_elasticsearch
    from core.synthetic import generate_synthetic_entity

    prof = rba_dataset_profile()
    df, _, _ = generate_synthetic_entity(
        prof,
        num_events=45,
        scenario="impossible_travel",
        entity_id="rba_synth_01",
        seed=13,
        synthesizer="heuristic",
        save_parquet=False,
    )

    class _CountingBulkClient(_FakeESClient):
        def __init__(self) -> None:
            super().__init__()
            self.bulk_calls = 0

        def bulk(self, *, operations: list[dict[str, Any]], refresh: str | None = None) -> dict[str, Any]:
            self.bulk_calls += 1
            return super().bulk(operations=operations, refresh=refresh)

    fake = _CountingBulkClient()
    cfg = ElasticConfig(source_index="rba-lstm-rba-auth")
    res = index_dataframe_to_elasticsearch(
        df,
        prof,
        cfg,
        entity_id="rba_synth_01",
        align_to_now=True,
        batch_size=15,
        client=fake,
    )
    assert res["indexed"] == df.height
    assert res["index"] == "rba-lstm-rba-auth"
    assert res["entity_id"] == "rba_synth_01"
    assert fake.bulk_calls >= 2
    docs = fake.store["rba-lstm-rba-auth"]
    assert len(docs) == df.height
    assert docs[0]["event"]["category"] == ["authentication"]
    last_ts = datetime.fromisoformat(docs[-1]["@timestamp"].replace("Z", "+00:00"))
    assert abs((datetime.now(UTC) - last_ts).total_seconds()) < 10.0
