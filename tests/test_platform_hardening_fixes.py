"""Tests for Cluster 3 platform, API, worker lifecycle, and deploy hardening fixes."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

import cli.worker as cli_worker
from core.siem.api import create_app
from core.siem.config import WorkerConfig
from core.siem.schema import EventRecord
from core.siem.worker import SIEMWorker

ROOT = Path(__file__).resolve().parents[1]


class _MockSource:
    def __init__(self, batches: list[list[EventRecord]] | None = None) -> None:
        self._batches = list(batches or [])
        self.commits = 0

    def poll_batch(self) -> list[EventRecord]:
        return self._batches.pop(0) if self._batches else []

    def commit_cursor(self) -> None:
        self.commits += 1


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


def _asgi_call(
    app,
    method: str,
    path: str,
    body: dict | None = None,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, str]:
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
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode("utf-8")
    return status, payload


def test_ready_endpoint_and_degraded_health_snapshot(tmp_path: Path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "ready.db"), "max_active_users": 10},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )

    class _FlakySource(_MockSource):
        def __init__(self) -> None:
            super().__init__([])
            self.fail = False

        def poll_batch(self) -> list[EventRecord]:
            if self.fail:
                raise RuntimeError("ES timeout")
            return []

    src = _FlakySource()
    worker = SIEMWorker(cfg, source=src, sink=_MockSink())
    try:
        app = create_app(worker)
        # Stopped -> 503
        st_stopped, body_stopped = _asgi_call(app, "GET", "/ready")
        assert st_stopped == 503
        assert json.loads(body_stopped)["running"] is False

        # Running & healthy -> 200
        worker.running = True
        st_ok, body_ok = _asgi_call(app, "GET", "/ready")
        assert st_ok == 200
        assert json.loads(body_ok)["status"] == "ok"

        # Poll failure -> degraded & 503
        src.fail = True
        with pytest.raises(RuntimeError, match="ES timeout"):
            worker.run_once()
        snap = worker.health_snapshot()
        assert snap["status"] == "degraded"
        assert snap["consecutive_poll_errors"] == 1
        assert snap["poll_errors"] == 1
        st_deg, body_deg = _asgi_call(app, "GET", "/ready")
        assert st_deg == 503
        assert json.loads(body_deg)["status"] == "degraded"

        # Recovery -> ok & 200
        src.fail = False
        worker.run_once()
        st_rec, body_rec = _asgi_call(app, "GET", "/ready")
        assert st_rec == 200
        assert json.loads(body_rec)["status"] == "ok"
        assert json.loads(body_rec)["consecutive_poll_errors"] == 0
    finally:
        worker.shutdown()


def test_metrics_requires_bearer_token_when_configured(tmp_path: Path) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "metrics.db"), "max_active_users": 5},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
            "api": {"token": "prom-secret"},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([]), sink=_MockSink())
    try:
        app = create_app(worker)
        st_no, _ = _asgi_call(app, "GET", "/metrics")
        assert st_no == 401
        st_bad, _ = _asgi_call(app, "GET", "/metrics", extra_headers=[(b"authorization", b"Bearer wrong")])
        assert st_bad == 401
        st_ok, body = _asgi_call(app, "GET", "/metrics", extra_headers=[(b"authorization", b"Bearer prom-secret")])
        assert st_ok == 200
        assert "rba_lstm_last_poll_duration_seconds " in body
        assert "rba_lstm_last_flush_duration_seconds " in body
    finally:
        worker.shutdown()


def test_feedback_audit_log_with_analyst_id_and_reason(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "fb.db"), "max_active_users": 5},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    worker = SIEMWorker(cfg, source=_MockSource([[_ecs_event("alice", i) for i in range(7)]]), sink=_MockSink())
    try:
        worker.run_once()
        app = create_app(worker)
        with caplog.at_level(logging.INFO, logger="core.siem.api"):
            st, _ = _asgi_call(
                app,
                "POST",
                "/feedback",
                {
                    "user_id": "alice",
                    "event_index": 6,
                    "tag": "false_positive",
                    "analyst_id": "soc-analyst-42",
                    "reason": "Confirmed corporate VPN travel",
                },
            )
        assert st == 200
        audit_records = [r for r in caplog.records if r.message == "analyst_feedback_recorded"]
        assert len(audit_records) == 1
        rec = audit_records[0]
        assert rec.user_id == "alice"
        assert rec.event_index == 6
        assert rec.tag == "false_positive"
        assert rec.analyst_id == "soc-analyst-42"
        assert rec.reason == "Confirmed corporate VPN travel"
    finally:
        worker.shutdown()


def test_run_once_flushes_dirty_state_before_committing_cursor(tmp_path: Path) -> None:
    order: list[str] = []

    class _OrderedSource(_MockSource):
        def commit_cursor(self) -> None:
            order.append("commit_cursor")
            super().commit_cursor()

    cfg = WorkerConfig.from_dict(
        {
            "state": {"db_path": str(tmp_path / "order.db"), "max_active_users": 10},
            "detector": {"seq_len": 4, "warmup_events": 6, "hidden_dim": 8, "num_layers": 1},
        }
    )
    src = _OrderedSource([[_ecs_event("alice", i) for i in range(3)]])
    worker = SIEMWorker(cfg, source=src, sink=_MockSink())
    try:
        orig_flush = worker.manager.flush_user

        def _tracked_flush(uid: str) -> bool:
            order.append(f"flush_user:{uid}")
            return orig_flush(uid)

        with patch.object(worker.manager, "flush_user", side_effect=_tracked_flush):
            worker.run_once()
        assert order == ["flush_user:alice", "commit_cursor"]
        assert src.commits == 1
        snap = worker.health_snapshot()
        assert snap["last_poll_duration_seconds"] >= 0.0
        assert snap["last_flush_duration_seconds"] >= 0.0

        # If state flush fails, cursor MUST NOT be committed.
        src2 = _OrderedSource([[_ecs_event("bob", i) for i in range(2)]])
        worker.source = src2
        with patch.object(worker.manager, "flush_user", side_effect=RuntimeError("disk full")):
            with pytest.raises(RuntimeError, match="disk full"):
                worker.run_once()
        assert src2.commits == 0
    finally:
        worker.shutdown()


def test_cli_worker_drains_uvicorn_server_before_shutdown(tmp_path: Path, monkeypatch) -> None:
    events: list[str] = []
    handlers: dict[int, object] = {}

    class _FakeConfig:
        def __init__(self, app, **kwargs) -> None:
            self.app = app
            self.kwargs = kwargs

    class _FakeServer:
        def __init__(self, config) -> None:
            self.config = config
            self.should_exit = False
            self.install_signal_handlers = lambda: None

        def run(self) -> None:
            events.append("server_started")
            while not self.should_exit:
                pass
            events.append("server_drained")

    class _FakeWorker:
        def __init__(self, cfg) -> None:
            self.config = cfg
            self.source = None
            self.sink = _MockSink()

        def run_forever(self, stop_event=None, *, shutdown_on_exit=True) -> None:
            assert shutdown_on_exit is False
            events.append("worker_started")
            # Simulate SIGTERM arriving while worker and server are active.
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            assert stop_event.is_set()

        def shutdown(self) -> None:
            events.append("worker_shutdown")

    fake_uvicorn = types.SimpleNamespace(Config=_FakeConfig, Server=_FakeServer)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setattr(cli_worker, "SIEMWorker", _FakeWorker)
    monkeypatch.setattr(cli_worker, "configure_logging", lambda _cfg: None)
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    monkeypatch.setattr(
        cli_worker.WorkerConfig,
        "from_file",
        classmethod(lambda cls, _path: cls.from_dict({"state": {"db_path": str(tmp_path / "cli.db")}})),
    )

    ns = types.SimpleNamespace(config="dummy.yaml", once=False, no_api=False, ensure_template=False)
    cli_worker.run(ns)
    assert events.index("server_drained") < events.index("worker_shutdown")


def test_deploy_hardening_artifacts() -> None:
    tmpl = json.loads((ROOT / "deploy" / "elasticsearch" / "index-template.json").read_text("utf-8"))
    assert tmpl["template"]["settings"]["index.lifecycle.rollover_alias"] == "rba-lstm-alerts"

    rule = json.loads((ROOT / "deploy" / "kibana" / "detection-rule.json").read_text("utf-8"))
    assert rule["rule_id"] == "rba-lstm-ato-alert-block"
    assert rule["throttle"] == "rule"
    assert isinstance(rule["false_positives"], list) and len(rule["false_positives"]) >= 1
    assert isinstance(rule["note"], str) and len(rule["note"]) > 0

    worker_cfg = WorkerConfig.from_file(ROOT / "deploy" / "worker.yaml")
    assert worker_cfg.logging.format == "json"

    dockerfile = (ROOT / "Dockerfile").read_text("utf-8")
    assert "AS builder" in dockerfile
    assert "AS runtime" in dockerfile
    assert "uv sync --frozen --no-dev --extra elastic --extra api" in dockerfile
    assert "https://download.pytorch.org/whl/cpu" in dockerfile

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    for svc_name in ("elasticsearch", "kibana", "rba-lstm-worker"):
        svc = compose["services"][svc_name]
        assert svc["restart"] == "unless-stopped"
        assert "mem_limit" in svc
        for port in svc["ports"]:
            assert str(port).startswith("127.0.0.1:"), f"Unbound port on {svc_name}: {port}"
    assert "ALL" in compose["services"]["rba-lstm-worker"]["cap_drop"]
