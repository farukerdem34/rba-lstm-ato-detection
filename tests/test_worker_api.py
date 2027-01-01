"""Unit & ASGI integration tests for WorkerConfig, SIEMWorker, and FastAPI service (P1.3)."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta

from core.siem.api import create_app
from core.siem.config import WorkerConfig
from core.siem.schema import EventRecord
from core.siem.worker import SIEMWorker


class _MockSource:
    def __init__(self, batches: list[list[EventRecord]]) -> None:
        self._batches = list(batches)

    def poll_batch(self) -> list[EventRecord]:
        return self._batches.pop(0) if self._batches else []


class _MockSink:
    def __init__(self) -> None:
        self.alerts: list = []
        self.flushed = 0

    def emit(self, alert) -> None:
        self.alerts.append(alert)

    def flush(self) -> None:
        self.flushed += 1

    def close(self) -> None:
        pass


def _ecs_event(uid: str, i: int) -> EventRecord:
    ts = datetime(2024, 6, 1, 8, 0, 0) + timedelta(hours=3 * i)
    return EventRecord.from_ecs_dict(
        {
            "@timestamp": ts.isoformat() + "Z",
            "user": {"name": uid},
            "source": {"ip": "10.0.0.1", "geo": {"country_iso_code": "US"}, "as": {"number": "7922"}},
            "event": {"id": f"{uid}-{i}", "outcome": "success"},
        }
    )


def _asgi_call_full(
    app,
    method: str,
    path: str,
    body: dict | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], str]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = (
        [(b"content-type", b"application/json"), (b"content-length", str(len(raw_body)).encode("ascii"))]
        if body is not None
        else []
    )
    if extra_headers:
        headers.extend(extra_headers)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
    }
    sent: list[dict] = []
    recv_done = False

    async def receive() -> dict:
        nonlocal recv_done
        if not recv_done:
            recv_done = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict) -> None:
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in start.get("headers", [])}
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode("utf-8")
    return start["status"], resp_headers, payload


def _asgi_call(
    app,
    method: str,
    path: str,
    body: dict | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, str]:
    status, _headers, payload = _asgi_call_full(app, method, path, body, extra_headers)
    return status, payload


def test_config_yaml_and_env_override(tmp_path, monkeypatch) -> None:
    cfg_file = tmp_path / "worker.yaml"
    cfg_file.write_text("elastic:\n  source_index: custom-auth-*\napi:\n  port: 9090\n", encoding="utf-8")
    monkeypatch.setenv("RBA_LSTM_API_PORT", "8181")
    cfg = WorkerConfig.from_file(cfg_file)
    assert cfg.elastic.source_index == "custom-auth-*"
    assert cfg.api.port == 8181


def test_worker_run_once_and_fastapi_endpoints(tmp_path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "w.db"), "max_active_users": 10},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    events = [_ecs_event("alice", i) for i in range(8)]
    sink = _MockSink()
    worker = SIEMWorker(cfg, source=_MockSource([events]), sink=sink)
    res = worker.run_once()
    assert res == {"processed": 8, "duplicates_skipped": 0, "emitted": 8}
    assert len(sink.alerts) == 8

    app = create_app(worker)
    st_h, body_h = _asgi_call(app, "GET", "/health")
    assert st_h == 200
    assert json.loads(body_h)["events_processed"] == 8

    st_m, body_m = _asgi_call(app, "GET", "/metrics")
    assert st_m == 200
    assert "rba_lstm_events_processed_total 8" in body_m

    st_fb, body_fb = _asgi_call(app, "POST", "/feedback", {"user_id": "alice", "event_index": 7, "tag": "false_positive"})
    assert st_fb == 200, body_fb
    assert json.loads(body_fb)["tag"] == "false_positive"

    st_404, _ = _asgi_call(app, "POST", "/feedback", {"user_id": "ghost", "event_index": 0, "tag": "false_positive"})
    assert st_404 == 404

    st_422, _ = _asgi_call(app, "POST", "/feedback", {"user_id": "alice", "event_index": 7, "tag": "bad_tag"})
    assert st_422 == 422

    worker.shutdown()
    assert "elasticsearch" not in sys.modules


def test_worker_forwards_all_detector_config_fields(tmp_path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "fwd.db"), "max_active_users": 10},
            "detector": {
                "seq_len": 4,
                "warmup_events": 6,
                "hidden_dim": 8,
                "num_layers": 1,
                "rnn_type": "gru",
                "sigma": 2.5,
                "scoring_mode": "mahalanobis",
                "enable_rule_escalation": False,
                "adaptive_threshold": False,
                "dedup_cache_size": 500,
                "out_of_order_policy": "drop",
                "decay_half_life_sec": 3600.0,
                "enable_change_point": False,
                "enable_persistence_tracker": False,
                "enable_outlier_derating": False,
                "enable_progressive_cold_start": False,
                "enable_population_sketch": False,
                "population_spray_threshold": 9,
            },
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    try:
        kw = worker.manager.detector_kwargs
        assert kw["rnn_type"] == "gru"
        assert kw["scoring_mode"] == "mahalanobis"
        assert kw["enable_rule_escalation"] is False
        assert kw["adaptive_threshold"] is False
        assert kw["decay_half_life_sec"] == 3600.0
        assert kw["enable_change_point"] is False
        assert kw["enable_persistence_tracker"] is False
        assert kw["enable_outlier_derating"] is False
        assert kw["enable_progressive_cold_start"] is False
        assert worker.manager.enable_population_sketch is False
        assert worker.manager.population_spray_threshold == 9
    finally:
        worker.shutdown()


def test_worker_does_not_commit_cursor_when_flush_fails(tmp_path) -> None:
    class _CommittingSource(_MockSource):
        def __init__(self, batches: list[list[EventRecord]]) -> None:
            super().__init__(batches)
            self.commits = 0

        def commit_cursor(self) -> None:
            self.commits += 1

    class _FailingFlushSink(_MockSink):
        def flush(self) -> None:
            raise RuntimeError("ES flush failed")

    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "f.db"), "max_active_users": 10},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    src = _CommittingSource([[_ecs_event("bob", i) for i in range(2)]])
    worker = SIEMWorker(cfg, source=src, sink=_FailingFlushSink())
    try:
        try:
            worker.run_once()
            raise AssertionError("Expected RuntimeError")
        except RuntimeError:
            pass
        assert src.commits == 0
    finally:
        worker.shutdown()


def test_feedback_requires_bearer_token_and_defaults_to_loopback(tmp_path) -> None:
    from core.siem.config import ApiConfig

    assert ApiConfig().host == "127.0.0.1"
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "auth.db"), "max_active_users": 10},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
            "api": {"token": "s3cr3t"},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([[_ecs_event("alice", i) for i in range(7)]]), sink=_MockSink())
    try:
        worker.run_once()
        app = create_app(worker)
        body = {"user_id": "alice", "event_index": 6, "tag": "false_positive"}
        st_no, _ = _asgi_call(app, "POST", "/feedback", body)
        assert st_no == 401
        st_bad, _ = _asgi_call(app, "POST", "/feedback", body, [(b"authorization", b"Bearer wrong")])
        assert st_bad == 401
        st_ok, _ = _asgi_call(app, "POST", "/feedback", body, [(b"authorization", b"Bearer s3cr3t")])
        assert st_ok == 200
        # Rotating token takes effect without recreating the app (#44).
        worker.config.api.token = "r0tated"
        st_old, _ = _asgi_call(app, "POST", "/feedback", body, [(b"authorization", b"Bearer s3cr3t")])
        assert st_old == 401
        st_new, _ = _asgi_call(app, "POST", "/feedback", body, [(b"authorization", b"Bearer r0tated")])
        assert st_new == 200
    finally:
        worker.shutdown()


def test_worker_run_forever_updates_running_under_metrics_lock(tmp_path) -> None:
    import threading

    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "run.db"), "max_active_users": 5},
            "elastic": {"poll_interval_sec": 0.01},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    entered = threading.Event()
    orig_run_once = worker.run_once

    def _run_once_and_signal() -> dict[str, int]:
        entered.set()
        return orig_run_once()

    worker.run_once = _run_once_and_signal  # type: ignore[method-assign]
    stop = threading.Event()
    t = threading.Thread(target=worker.run_forever, kwargs={"stop_event": stop})
    t.start()
    try:
        assert entered.wait(timeout=5.0), "worker.run_forever never entered poll loop"
        assert worker.health_snapshot()["running"] is True
        stop.set()
    finally:
        t.join(timeout=5.0)
    assert not t.is_alive()
    assert worker.health_snapshot()["running"] is False


def test_create_app_fails_closed_on_non_loopback_without_token(tmp_path) -> None:
    import pytest

    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "failclosed.db"), "max_active_users": 5},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
            "api": {"host": "0.0.0.0", "token": ""},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    try:
        with pytest.raises(ValueError, match="non-loopback"):
            create_app(worker)
    finally:
        worker.shutdown()


def test_feedback_bounds_and_generic_404(tmp_path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "bounds.db"), "max_active_users": 5},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    try:
        app = create_app(worker)
        # Empty user_id rejected
        st, _ = _asgi_call(app, "POST", "/feedback", {"user_id": "", "event_index": 0, "tag": "false_positive"})
        assert st == 422
        # Negative event_index rejected
        st, _ = _asgi_call(app, "POST", "/feedback", {"user_id": "alice", "event_index": -1, "tag": "false_positive"})
        assert st == 422
        # Overlong reason rejected
        st, _ = _asgi_call(
            app,
            "POST",
            "/feedback",
            {"user_id": "alice", "event_index": 0, "tag": "false_positive", "reason": "x" * 1025},
        )
        assert st == 422
        # 404 does not leak raw KeyError text (user_id / event_index)
        st, body = _asgi_call(app, "POST", "/feedback", {"user_id": "secret_user", "event_index": 42, "tag": "false_positive"})
        assert st == 404
        assert "secret_user" not in body
    finally:
        worker.shutdown()


def test_ready_probe_www_authenticate_and_openapi_models(tmp_path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "ready.db"), "max_active_users": 5},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
            "api": {"token": "tok-1"},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    try:
        app = create_app(worker)
        # Stopped worker -> /ready is 503, /health is still 200 (liveness)
        st_h, _ = _asgi_call(app, "GET", "/health")
        assert st_h == 200
        st_r, _ = _asgi_call(app, "GET", "/ready")
        assert st_r == 503

        # Running & healthy -> /ready is 200
        worker.running = True
        st_r2, body_r2 = _asgi_call(app, "GET", "/ready")
        assert st_r2 == 200
        assert json.loads(body_r2)["status"] == "ok"

        # Running but consecutive poll errors -> /ready is 503
        worker.consecutive_poll_errors = 2
        st_r3, body_r3 = _asgi_call(app, "GET", "/ready")
        assert st_r3 == 503
        assert json.loads(body_r3)["status"] == "degraded"

        # 401 includes WWW-Authenticate: Bearer
        st_401, hdrs_401, _ = _asgi_call_full(app, "GET", "/metrics")
        assert st_401 == 401
        assert hdrs_401.get("www-authenticate") == "Bearer"

        # OpenAPI schema reflects Literal tag and response_model definitions
        schema = app.openapi()
        tag_schema = schema["components"]["schemas"]["FeedbackRequest"]["properties"]["tag"]
        assert set(tag_schema["enum"]) == {"default", "false_positive", "false_negative"}
        assert "HealthResponse" in schema["components"]["schemas"]
        assert "FeedbackResponse" in schema["components"]["schemas"]
    finally:
        worker.shutdown()


def test_worker_config_validation_and_strict_env_parsing(monkeypatch, tmp_path) -> None:
    import pytest

    # Unknown top-level and section keys fail clearly
    with pytest.raises(ValueError, match="Unknown top-level config key"):
        WorkerConfig.from_dict({"bogus_section": {}})
    with pytest.raises(ValueError, match="Unknown key\\(s\\) in config section 'api'"):
        WorkerConfig.from_dict({"api": {"unknown_flag": True}})
    with pytest.raises(ValueError, match="must be a mapping"):
        WorkerConfig.from_dict({"elastic": "not-a-dict"})

    # Invalid env var types report the RBA_LSTM_* key name
    monkeypatch.setenv("RBA_LSTM_ES_VERIFY_CERTS", "maybe")
    with pytest.raises(ValueError, match="RBA_LSTM_ES_VERIFY_CERTS"):
        WorkerConfig.from_env()
    monkeypatch.delenv("RBA_LSTM_ES_VERIFY_CERTS")

    monkeypatch.setenv("RBA_LSTM_API_PORT", "not_a_port")
    with pytest.raises(ValueError, match="RBA_LSTM_API_PORT"):
        WorkerConfig.from_env()
    monkeypatch.delenv("RBA_LSTM_API_PORT")

    monkeypatch.setenv("RBA_LSTM_POLL_INTERVAL_SEC", "abc")
    with pytest.raises(ValueError, match="RBA_LSTM_POLL_INTERVAL_SEC"):
        WorkerConfig.from_env()
    monkeypatch.delenv("RBA_LSTM_POLL_INTERVAL_SEC")

    # Bounds / enum / TLS checks in validate()
    with pytest.raises(ValueError, match="api\\.port"):
        WorkerConfig.from_dict({"api": {"port": 70000}}).validate()
    with pytest.raises(ValueError, match="detector\\.rnn_type"):
        WorkerConfig.from_dict({"detector": {"rnn_type": "transformer"}}).validate()
    with pytest.raises(ValueError, match="detector\\.out_of_order_policy"):
        WorkerConfig.from_dict({"detector": {"out_of_order_policy": "invalid"}}).validate()
    with pytest.raises(ValueError, match="elastic\\.min_alert_tier"):
        WorkerConfig.from_dict({"elastic": {"min_alert_tier": "CRITICAL"}}).validate()
    with pytest.raises(ValueError, match="dlq\\.backend"):
        WorkerConfig.from_dict({"dlq": {"backend": "kafka"}}).validate()
    with pytest.raises(FileNotFoundError, match="ca_certs"):
        WorkerConfig.from_dict({"elastic": {"ca_certs": str(tmp_path / "missing.pem")}}).validate()
    assert WorkerConfig().validate() is not None
