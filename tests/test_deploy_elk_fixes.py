"""Focused regression tests for deploy/scripts and examples ELK bug fixes."""

from __future__ import annotations

import signal
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "deploy" / "scripts"
EXAMPLES_DIR = REPO_ROOT / "examples"
for _p in (str(SCRIPTS_DIR), str(EXAMPLES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# #19: run_elk_demo.py auto-loads elastic/elastic-start-local/.env
# ---------------------------------------------------------------------------
def test_run_elk_demo_auto_loads_default_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_elk_demo

    env_file = tmp_path / "elastic" / "elastic-start-local" / ".env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("ES_LOCAL_PORT=9201\nES_LOCAL_PASSWORD=secret\n", encoding="utf-8")

    monkeypatch.setattr(run_elk_demo, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_elk_demo, "setup_elasticsearch", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "setup_kibana", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "seed_sample_events", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "run_demo_detection", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "analyze_results", lambda **_: None)

    captured = {}

    def _fake_resolve(args):
        captured["env_file"] = args.env_file
        return types.SimpleNamespace(es_url="http://localhost:9201")

    monkeypatch.setattr(run_elk_demo, "resolve_connection", _fake_resolve)
    run_elk_demo.main(["--dry-run"])

    assert captured["env_file"] == str(env_file)


def test_run_elk_demo_respects_explicit_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_elk_demo

    default_env = tmp_path / "elastic" / "elastic-start-local" / ".env"
    default_env.parent.mkdir(parents=True)
    default_env.write_text("ES_LOCAL_PORT=9201\n", encoding="utf-8")
    explicit_env = tmp_path / "custom.env"
    explicit_env.write_text("ES_LOCAL_PORT=9299\n", encoding="utf-8")

    monkeypatch.setattr(run_elk_demo, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_elk_demo, "setup_elasticsearch", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "setup_kibana", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "seed_sample_events", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "run_demo_detection", lambda **_: None)
    monkeypatch.setattr(run_elk_demo, "analyze_results", lambda **_: None)

    captured = {}

    def _fake_resolve(args):
        captured["env_file"] = args.env_file
        return types.SimpleNamespace(es_url="http://localhost:9299")

    monkeypatch.setattr(run_elk_demo, "resolve_connection", _fake_resolve)
    run_elk_demo.main(["--env-file", str(explicit_env), "--dry-run"])

    assert captured["env_file"] == str(explicit_env)


# ---------------------------------------------------------------------------
# #31: run_demo_detection.py continuous mode stop_event + signal + shutdown
# ---------------------------------------------------------------------------
def test_run_demo_detection_continuous_passes_stop_event_and_shuts_down(monkeypatch: pytest.MonkeyPatch) -> None:
    import run_demo_detection

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    observed: dict[str, object] = {}

    class _FakeWorker:
        def __init__(self, _cfg) -> None:
            self.sink = types.SimpleNamespace()

        def run_forever(self, *, stop_event: threading.Event | None = None) -> None:
            observed["stop_event"] = stop_event
            assert stop_event is not None
            assert not stop_event.is_set()
            # Simulate SIGINT arriving while running
            handler = signal.getsignal(signal.SIGINT)
            assert callable(handler)
            handler(signal.SIGINT, None)
            observed["stop_event_set"] = stop_event.is_set()

        def shutdown(self) -> None:
            observed["shutdown_called"] = True

    monkeypatch.setattr("core.siem.worker.SIEMWorker", _FakeWorker)
    conn = types.SimpleNamespace(
        es_url="http://localhost:9200",
        api_key=None,
        username=None,
        password=None,
        verify_certs=True,
    )
    res = run_demo_detection.run_demo_detection(
        conn=conn,
        ensure_template=False,
        continuous=True,
    )

    assert res == {"mode": "continuous"}
    assert isinstance(observed["stop_event"], threading.Event)
    assert observed["stop_event_set"] is True
    assert observed["shutdown_called"] is True
    assert signal.getsignal(signal.SIGINT) == prev_sigint
    assert signal.getsignal(signal.SIGTERM) == prev_sigterm


# ---------------------------------------------------------------------------
# #32: enterprise_365d_demo_app.py surfaces env-file read/decode errors
# ---------------------------------------------------------------------------
def test_enterprise_demo_app_load_default_env_reports_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    # Load module with mocked streamlit so top-level UI calls do not fail in pytest
    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.columns.side_effect = lambda n, **_: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
    fake_st.selectbox.return_value = "Custom user_id / event_index"
    fake_st.button.return_value = False
    fake_st.text_input.return_value = ""
    fake_st.number_input.return_value = 50
    fake_st.checkbox.return_value = True
    fake_st.segmented_control.return_value = "false_positive"

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    sys.modules.pop("enterprise_365d_demo_app", None)
    app_mod = importlib.import_module("enterprise_365d_demo_app")

    missing = tmp_path / "missing.env"
    monkeypatch.setattr(app_mod, "DEFAULT_ENV_FILE", missing)
    assert app_mod._load_default_env() == ({}, None)

    bad_env = tmp_path / "bad.env"
    bad_env.write_bytes(b"\xff\xfe\x00")
    monkeypatch.setattr(app_mod, "DEFAULT_ENV_FILE", bad_env)
    env, err = app_mod._load_default_env()
    assert env == {}
    assert err is not None
    assert str(bad_env) in err

    good_env = tmp_path / "good.env"
    good_env.write_text("ES_LOCAL_PORT=9200\n", encoding="utf-8")
    monkeypatch.setattr(app_mod, "DEFAULT_ENV_FILE", good_env)
    env, err = app_mod._load_default_env()
    assert env == {"ES_LOCAL_PORT": "9200"}
    assert err is None


# ---------------------------------------------------------------------------
# #33: seed_sample_events computes real global min/max timestamps
# ---------------------------------------------------------------------------
def test_seed_sample_events_reports_true_min_max_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    import seed_sample_events

    unsorted_docs = [
        {"@timestamp": "2025-01-15T10:00:00Z", "event": {"id": "u0-0"}},
        {"@timestamp": "2025-01-15T14:00:00Z", "event": {"id": "u0-1"}},
        {"@timestamp": "2025-01-15T08:00:00Z", "event": {"id": "u1-0"}},
        {"@timestamp": "2025-01-15T12:00:00Z", "event": {"id": "u1-1"}},
    ]

    class _FakeClient:
        def bulk(self, operations, refresh):
            return {"errors": False, "items": []}

        def close(self) -> None:
            pass

    monkeypatch.setattr(seed_sample_events, "generate_ecs_events", lambda **_: unsorted_docs)
    monkeypatch.setattr(seed_sample_events, "build_es_client", lambda _conn: _FakeClient())

    res = seed_sample_events.seed_sample_events(conn=object(), users=2, events_per_user=2)
    assert res["first_ts"] == "2025-01-15T08:00:00Z"
    assert res["last_ts"] == "2025-01-15T14:00:00Z"


# ---------------------------------------------------------------------------
# #34: probe_and_fallback_auth checks status_code/exception type, not "401" text
# ---------------------------------------------------------------------------
def test_probe_and_fallback_auth_ignores_401_substring_in_generic_error() -> None:
    from _elk_common import ELKConnection
    from enterprise_365d_elk_demo import probe_and_fallback_auth

    conn = ELKConnection(es_url="http://localhost:9200", api_key="k", username="elastic", password="pw")
    fake_client = MagicMock()
    fake_client.info.side_effect = RuntimeError("proxy timeout after 4010ms")

    with patch("enterprise_365d_elk_demo.build_es_client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="4010ms"):
            probe_and_fallback_auth(conn)
    fake_client.close.assert_called_once()


def test_probe_and_fallback_auth_falls_back_on_status_401() -> None:
    from _elk_common import ELKConnection
    from enterprise_365d_elk_demo import probe_and_fallback_auth

    class _StatusError(Exception):
        status_code = 401

    conn = ELKConnection(es_url="http://localhost:9200", api_key="k", username="elastic", password="pw")
    fake_client = MagicMock()
    fake_client.info.side_effect = _StatusError("Unauthorized")

    with patch("enterprise_365d_elk_demo.build_es_client", return_value=fake_client):
        eff, fell_back = probe_and_fallback_auth(conn)
    assert fell_back is True
    assert eff.api_key is None
    assert eff.password == "pw"
    fake_client.close.assert_called_once()


# ---------------------------------------------------------------------------
# #46: _encode_multipart_file guesses Content-Type from file suffix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("filename", "expected_type"),
    [
        ("saved_objects.ndjson", "application/x-ndjson"),
        ("payload.json", "application/json"),
        ("blob.unknownext999", "application/octet-stream"),
    ],
)
def test_encode_multipart_file_content_type(tmp_path: Path, filename: str, expected_type: str) -> None:
    from _elk_common import _encode_multipart_file

    target = tmp_path / filename
    target.write_bytes(b"data")
    body, header = _encode_multipart_file("file", target)
    assert header.startswith("multipart/form-data; boundary=")
    assert f"Content-Type: {expected_type}\r\n".encode("utf-8") in body


def test_resolve_connection_warns_on_insecure_cli_secret_and_plaintext_http(monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    from _elk_common import resolve_connection

    monkeypatch.delenv("RBA_LSTM_ES_PASSWORD", raising=False)
    monkeypatch.delenv("RBA_LSTM_ES_API_KEY", raising=False)
    monkeypatch.delenv("RBA_LSTM_ES_VERIFY_CERTS", raising=False)

    ns = argparse.Namespace(
        env_file=None,
        es_url="http://remote-es.example.com:9200",
        kibana_url=None,
        username="elastic",
        password="secret",
        api_key=None,
        insecure=True,
    )
    with pytest.warns(UserWarning) as record:
        conn = resolve_connection(ns)
    assert conn.verify_certs is False
    msgs = [str(w.message) for w in record]
    assert any("--password" in m for m in msgs)
    assert any("verify_certs=False" in m for m in msgs)
    assert any("plaintext HTTP" in m for m in msgs)
