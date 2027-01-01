"""Unit & integration tests for core.siem.live_session using a fake Elasticsearch client."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from core.presets import ecs_auth_profile
from core.siem.adapters import InMemorySink
from core.siem.config import ElasticConfig, WorkerConfig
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
from tests.conftest import FakeESClient, make_ecs_event


class _FixedDateTime(datetime):
    fixed_now: datetime = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return cls.fixed_now if tz is None else cls.fixed_now.astimezone(tz)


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
    fake = FakeESClient(indices={"rba-lstm-demo-auth": [{"event": {"id": "1"}}]})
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


def test_live_elastic_session_poll_inject_feedback_and_error_handling(worker_config: WorkerConfig) -> None:
    base_ts = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    src_docs = [
        make_ecs_event("alice", i, base_ts + timedelta(minutes=i)) for i in range(6)
    ] + [
        make_ecs_event("bob", i, base_ts + timedelta(minutes=10 + i)) for i in range(6)
    ]
    fake = FakeESClient(indices={"rba-lstm-demo-auth": src_docs})
    session = LiveElasticSession(worker_config, client=fake, ensure_template=True, reset_state=True)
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
        new_ev = EventRecord.from_ecs_dict(make_ecs_event("alice", 99, base_ts + timedelta(hours=2)))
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


def test_seed_synthetic_entity_to_source_uses_synthetic_module(
    worker_config: WorkerConfig,
    monkeypatch,
) -> None:
    from core.siem import live_session

    monkeypatch.setattr(live_session, "datetime", _FixedDateTime)
    fake = FakeESClient()
    worker_config.detector.seq_len = 4
    worker_config.detector.warmup_events = 10
    session = LiveElasticSession(worker_config, client=fake, ensure_template=True, reset_state=True)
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
        assert last_ts == _FixedDateTime.fixed_now

        poll_res = session.poll_once()
        assert poll_res["processed"] == res["indexed"]
        assert "synth_es_01" in session.active_users()
    finally:
        session.close()


def test_index_dataframe_to_elasticsearch_chunks_and_maps_rba_profile(monkeypatch) -> None:
    from core.presets import rba_dataset_profile
    from core.siem import live_session
    from core.siem.live_session import index_dataframe_to_elasticsearch
    from core.synthetic import generate_synthetic_entity

    monkeypatch.setattr(live_session, "datetime", _FixedDateTime)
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

    fake = FakeESClient()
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
    assert len(fake.bulk_calls) >= 2
    docs = fake.store["rba-lstm-rba-auth"]
    assert len(docs) == df.height
    assert docs[0]["event"]["category"] == ["authentication"]
    last_ts = datetime.fromisoformat(docs[-1]["@timestamp"].replace("Z", "+00:00"))
    assert last_ts == _FixedDateTime.fixed_now
