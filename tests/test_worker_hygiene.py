"""Unit tests for P2.2 worker hygiene: mTLS, JSON logging, DLQ, drill-down labels, import hygiene."""

from __future__ import annotations

import json
import logging
import ssl
import subprocess
import sys
import threading
import types
from datetime import datetime
from pathlib import Path

import pytest

from cli.worker import build_uvicorn_kwargs
from core.presets import ecs_auth_profile
from core.siem.config import ApiConfig, DlqConfig, ElasticConfig, LoggingConfig, WorkerConfig
from core.siem.dlq import (
    DeadLetterQueue,
    ElasticsearchDeadLetterQueue,
    JSONLDeadLetterQueue,
    build_dlq,
)
from core.siem.elastic_sink import ElasticsearchAlertSink
from core.siem.elastic_source import ElasticsearchEventSource
from core.siem.live_session import build_elasticsearch_client
from core.siem.logging_utils import JSONLogFormatter, RedactingTextFormatter, configure_logging
from core.siem.schema import EventRecord, SIEMAlert
from core.siem.worker import SIEMWorker

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ES = ROOT / "deploy" / "elasticsearch"


def _touch_certs(tmp_path: Path) -> tuple[str, str, str]:
    ca = tmp_path / "ca.crt"
    cert = tmp_path / "client.crt"
    key = tmp_path / "client.key"
    for p in (ca, cert, key):
        p.write_text("dummy-pem", encoding="utf-8")
    return str(ca), str(cert), str(key)


def test_mtls_env_overrides_and_fail_fast_validation(tmp_path: Path, monkeypatch) -> None:
    ca, cert, key = _touch_certs(tmp_path)
    monkeypatch.setenv("RBA_LSTM_ES_CA_CERTS", ca)
    monkeypatch.setenv("RBA_LSTM_ES_CLIENT_CERT", cert)
    monkeypatch.setenv("RBA_LSTM_ES_CLIENT_KEY", key)
    monkeypatch.setenv("RBA_LSTM_ES_SSL_FINGERPRINT", "abc123")
    monkeypatch.setenv("RBA_LSTM_API_SSL_CERTFILE", cert)
    monkeypatch.setenv("RBA_LSTM_API_SSL_KEYFILE", key)
    monkeypatch.setenv("RBA_LSTM_API_SSL_CA_CERTS", ca)
    monkeypatch.setenv("RBA_LSTM_API_REQUIRE_CLIENT_CERT", "true")
    monkeypatch.setenv("RBA_LSTM_LOG_FORMAT", "json")
    monkeypatch.setenv("RBA_LSTM_LOG_LEVEL", "debug")
    monkeypatch.setenv("RBA_LSTM_DLQ_ENABLED", "true")
    monkeypatch.setenv("RBA_LSTM_DLQ_BACKEND", "jsonl")
    monkeypatch.setenv("RBA_LSTM_DLQ_PATH", str(tmp_path / "dlq.jsonl"))
    monkeypatch.setenv("RBA_LSTM_DLQ_INDEX", "custom-dlq")

    cfg = WorkerConfig.from_env()
    assert cfg.elastic.ca_certs == ca
    assert cfg.elastic.client_cert == cert
    assert cfg.elastic.client_key == key
    assert cfg.elastic.ssl_assert_fingerprint == "abc123"
    assert cfg.api.ssl_certfile == cert
    assert cfg.api.ssl_keyfile == key
    assert cfg.api.ssl_ca_certs == ca
    assert cfg.api.require_client_cert is True
    assert cfg.logging.format == "json"
    assert cfg.logging.level == "debug"
    assert cfg.dlq.enabled is True
    assert cfg.dlq.index == "custom-dlq"

    # Mismatched client cert/key on ElasticConfig
    with pytest.raises(ValueError, match="client_cert and client_key"):
        ElasticConfig(client_cert=cert).validate_tls()
    with pytest.raises(ValueError, match="client_cert and client_key"):
        ElasticConfig(client_key=key).validate_tls()
    with pytest.raises(FileNotFoundError, match="ca_certs"):
        ElasticConfig(ca_certs=str(tmp_path / "missing.crt")).validate_tls()

    # Mismatched cert/key and missing CA when require_client_cert=True on ApiConfig
    with pytest.raises(ValueError, match="ssl_certfile and ssl_keyfile"):
        ApiConfig(ssl_certfile=cert).validate_tls()
    with pytest.raises(ValueError, match="require_client_cert requires ssl_certfile"):
        ApiConfig(require_client_cert=True, ssl_ca_certs=ca).validate_tls()
    with pytest.raises(ValueError, match="require_client_cert requires ssl_ca_certs"):
        ApiConfig(require_client_cert=True, ssl_certfile=cert, ssl_keyfile=key).validate_tls()
    with pytest.raises(FileNotFoundError, match="ssl_ca_certs"):
        ApiConfig(ssl_ca_certs=str(tmp_path / "no-ca.crt")).validate_tls()


def test_mtls_wiring_into_es_client_and_uvicorn_kwargs(tmp_path: Path, monkeypatch) -> None:
    ca, cert, key = _touch_certs(tmp_path)
    captured: dict = {}

    class _FakeES:
        def __init__(self, url: str, **kwargs) -> None:
            captured["url"] = url
            captured["kwargs"] = kwargs

    fake_mod = types.SimpleNamespace(Elasticsearch=_FakeES)
    monkeypatch.setitem(sys.modules, "elasticsearch", fake_mod)

    es_cfg = ElasticConfig(
        url="https://es.internal:9200",
        verify_certs=True,
        ca_certs=ca,
        client_cert=cert,
        client_key=key,
        ssl_assert_fingerprint="fp-sha256",
    )
    build_elasticsearch_client(es_cfg)
    assert captured["url"] == "https://es.internal:9200"
    assert captured["kwargs"]["ca_certs"] == ca
    assert captured["kwargs"]["client_cert"] == cert
    assert captured["kwargs"]["client_key"] == key
    assert captured["kwargs"]["ssl_assert_fingerprint"] == "fp-sha256"

    api_cfg = ApiConfig(
        host="127.0.0.1",
        port=8443,
        ssl_certfile=cert,
        ssl_keyfile=key,
        ssl_ca_certs=ca,
        require_client_cert=True,
    )
    uv_kwargs = build_uvicorn_kwargs(api_cfg, log_level="warning")
    assert uv_kwargs == {
        "host": "127.0.0.1",
        "port": 8443,
        "log_level": "warning",
        "log_config": None,
        "ssl_certfile": cert,
        "ssl_keyfile": key,
        "ssl_ca_certs": ca,
        "ssl_cert_reqs": ssl.CERT_REQUIRED,
    }


def test_json_and_text_logging_redact_secrets() -> None:
    json_fmt = JSONLogFormatter()
    try:
        raise RuntimeError("auth failed with Bearer super.secret.jwt and Basic dXNlcjpwYXNz")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="rba.worker",
        level=logging.ERROR,
        pathname=__file__,
        lineno=10,
        msg="request failed: Bearer tok123 ApiKey abc:def Basic xyz==",
        args=(),
        exc_info=exc_info,
    )
    record.api_key = "raw-api-key"
    record.password = "hunter2"
    record.token = "tok"
    record.authorization = "Bearer hidden"
    record.nested = {"client_secret": "shh", "note": "Bearer inline-tok", "count": 3}

    parsed = json.loads(json_fmt.format(record))
    assert parsed["level"] == "ERROR"
    assert parsed["logger"] == "rba.worker"
    assert "T" in parsed["timestamp"] and parsed["timestamp"].endswith("+00:00")
    assert parsed["message"] == "request failed: Bearer [REDACTED] ApiKey [REDACTED] Basic [REDACTED]"
    assert parsed["extra"]["api_key"] == "[REDACTED]"
    assert parsed["extra"]["password"] == "[REDACTED]"
    assert parsed["extra"]["token"] == "[REDACTED]"
    assert parsed["extra"]["authorization"] == "[REDACTED]"
    assert parsed["extra"]["nested"] == {
        "client_secret": "[REDACTED]",
        "note": "Bearer [REDACTED]",
        "count": 3,
    }
    assert "super.secret.jwt" not in parsed["exception"]
    assert "dXNlcjpwYXNz" not in parsed["exception"]
    assert "Bearer [REDACTED]" in parsed["exception"]

    text_out = RedactingTextFormatter().format(record)
    assert "tok123" not in text_out
    assert "abc:def" not in text_out
    assert "Bearer [REDACTED]" in text_out
    assert "raw-api-key" not in text_out
    assert "hunter2" not in text_out
    assert 'api_key="[REDACTED]"' in text_out
    assert 'nested=' in text_out

    url_record = logging.LogRecord(
        name="rba.worker",
        level=logging.INFO,
        pathname=__file__,
        lineno=20,
        msg="connecting to https://elastic:s3cr3tp4ss@es.internal:9200/index",
        args=(),
        exc_info=None,
    )
    url_text = RedactingTextFormatter().format(url_record)
    assert "s3cr3tp4ss" not in url_text
    assert "https://elastic:[REDACTED]@es.internal:9200/index" in url_text
    url_json = json.loads(json_fmt.format(url_record))
    assert "s3cr3tp4ss" not in url_json["message"]
    assert "https://elastic:[REDACTED]@es.internal:9200/index" in url_json["message"]

    with pytest.raises(ValueError, match="Unsupported log format"):
        configure_logging(LoggingConfig(format="xml"))
    with pytest.raises(ValueError, match="Unsupported log level"):
        configure_logging(LoggingConfig(level="NOPE"))


def test_jsonl_dlq_rotation_and_thread_safety(tmp_path: Path) -> None:
    dlq_path = tmp_path / "dlq.jsonl"
    dlq = JSONLDeadLetterQueue(dlq_path, max_bytes=220, backup_count=2)
    assert isinstance(dlq, DeadLetterQueue)

    def _writer(tid: int) -> None:
        for i in range(10):
            dlq.write({"stage": "source_parse", "error": f"t{tid}-i{i}", "pad": "x" * 20})

    threads = [threading.Thread(target=_writer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert dlq.written_count == 40
    rotated = sorted(tmp_path.glob("dlq.jsonl*"))
    assert len(rotated) == 3  # base + .1 + .2
    for p in rotated:
        for line in p.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            assert obj["stage"] == "source_parse"
            assert "@timestamp" in obj
    dlq.close()


def test_elasticsearch_dlq_stringifies_payload_and_build_dlq() -> None:
    indexed: list[tuple[str, dict]] = []

    class _FakeES:
        def index(self, *, index: str, document: dict) -> dict:
            indexed.append((index, document))
            return {"result": "created"}

    dlq = build_dlq(
        DlqConfig(enabled=True, backend="elasticsearch", index="rba-lstm-dlq"),
        client=_FakeES(),
    )
    assert isinstance(dlq, ElasticsearchDeadLetterQueue)
    dlq.write(
        {
            "stage": "sink_bulk",
            "source_index": "rba-lstm-alerts",
            "source_doc_id": "ev-99",
            "status": 400,
            "error": {"type": "mapper_parsing_exception"},
            "raw_payload": {"nested": {"bad": datetime(2024, 6, 1, 8, 0, 0)}},
        }
    )
    assert len(indexed) == 1
    idx, doc = indexed[0]
    assert idx == "rba-lstm-dlq"
    assert isinstance(doc["raw_payload"], str)
    assert doc["stage"] == "sink_bulk"
    assert doc["source_index"] == "rba-lstm-alerts"
    assert doc["source_doc_id"] == "ev-99"
    assert doc["status"] == 400
    assert dlq.written_count == 1
    assert build_dlq(DlqConfig(enabled=False)) is None
    with pytest.raises(ValueError, match="Unsupported DLQ backend"):
        build_dlq(DlqConfig(enabled=True, backend="kafka"))


def test_source_parse_sink_bulk_dlq_and_metrics(tmp_path: Path) -> None:
    dlq_records: list[dict] = []

    class _MemDLQ:
        def write(self, record: dict) -> None:
            dlq_records.append(record)

        def close(self) -> None:
            pass

    class _FakeSourceES:
        def open_point_in_time(self, *, index: str, keep_alive: str) -> dict:
            return {"id": "pit-1"}

        def close_point_in_time(self, *, id: str) -> dict:
            return {"succeeded": True}

        def search(self, *, body: dict) -> dict:
            return {
                "pit_id": "pit-1",
                "hits": {
                    "hits": [
                        {
                            "_index": "logs-auth-0001",
                            "_id": "bad-non-dict",
                            "_source": "oops",
                            "sort": ["2024-06-01T08:00:00Z", 0],
                        },
                        {
                            "_index": "logs-auth-0001",
                            "_id": "bad-ts",
                            "_source": {"@timestamp": "not-a-timestamp", "user": {"name": "alice"}},
                            "sort": ["2024-06-01T08:01:00Z", 1],
                        },
                        {
                            "_index": "logs-auth-0001",
                            "_id": "good-1",
                            "_source": {
                                "@timestamp": "2024-06-01T08:02:00.000Z",
                                "user": {"name": "alice"},
                                "source": {"ip": "10.0.0.1", "geo": {"country_iso_code": "US"}},
                                "event": {"id": "ev-good-1", "outcome": "success"},
                                "labels": {"source_index": "already-set", "team": "secops"},
                            },
                            "sort": ["2024-06-01T08:02:00Z", 2],
                        },
                    ]
                },
            }

    class _FakeBulkES:
        def bulk(self, *, operations: list[dict]) -> dict:
            doc_id = operations[0]["index"]["_id"]
            return {
                "errors": True,
                "items": [{"index": {"_id": doc_id, "status": 400, "error": {"type": "strict_dynamic_mapping_exception"}}}],
            }

    cfg = WorkerConfig.from_dict({"state": {"db_path": str(tmp_path / "w.db")}})
    worker = SIEMWorker(cfg, source=types.SimpleNamespace(poll_batch=lambda: []), sink=types.SimpleNamespace(emit=lambda a: None, flush=lambda: None), dlq=_MemDLQ())
    try:
        src = ElasticsearchEventSource(client=_FakeSourceES(), dlq=types.SimpleNamespace(write=worker.record_dlq))
        events = src.poll_batch()
        assert len(events) == 1
        assert src.malformed_hits == 2
        # Drill-down labels: preserve existing source_index, attach missing source_doc_id
        assert events[0].ecs is not None
        assert events[0].ecs.labels["source_index"] == "already-set"
        assert events[0].ecs.labels["source_doc_id"] == "good-1"
        assert events[0].ecs.labels["team"] == "secops"

        # Alert carries drill-down labels and passes strict index template top-level keys
        alert = SIEMAlert(
            event=events[0],
            event_index=0,
            score=0.5,
            scoring_mode="mse",
            percentile=0.95,
            threshold=0.2,
            tier="ALERT",
            tier_level=2,
            ml_tier="ALERT",
            escalated=False,
            triggered_rules=[],
            top_reasons=[],
            inference_ms=1.0,
            dataset_id="ecs_auth",
        )
        ecs_doc = alert.to_ecs_dict(profile=ecs_auth_profile())
        assert ecs_doc["labels"]["source_doc_id"] == "good-1"
        assert ecs_doc["labels"]["source_index"] == "already-set"
        tmpl = json.loads((DEPLOY_ES / "index-template.json").read_text("utf-8"))
        assert tmpl["template"]["mappings"]["properties"]["labels"]["type"] == "flattened"
        assert set(ecs_doc).issubset(tmpl["template"]["mappings"]["properties"])

        # Permanent bulk failure routes to DLQ via worker callback
        sink = ElasticsearchAlertSink(
            client=_FakeBulkES(),
            profile=ecs_auth_profile(),
            batch_size=1,
            max_retries=0,
            on_permanent_failure=worker._handle_permanent_sink_failure,  # noqa: SLF001
        )
        sink.emit(alert)
        sink.close()

        assert [r["stage"] for r in dlq_records] == ["source_parse", "source_parse", "sink_bulk"]
        assert dlq_records[2]["status"] == 400
        assert worker.health_snapshot()["dlq_written_total"] == 3
        assert "rba_lstm_dlq_written_total 3" in worker.render_prometheus_metrics()
    finally:
        worker.shutdown()


def test_source_hit_attaches_both_drilldown_labels_without_mutating_input() -> None:
    raw_source = {
        "@timestamp": "2024-06-01T08:00:00.000Z",
        "user": {"name": "bob"},
        "event": {"id": "ev-b1", "outcome": "success"},
    }

    class _ES:
        def open_point_in_time(self, *, index: str, keep_alive: str) -> dict:
            return {"id": "pit-1"}

        def search(self, *, body: dict) -> dict:
            return {
                "pit_id": "pit-1",
                "hits": {"hits": [{"_index": "logs-auth-2024.06", "_id": "doc-42", "_source": raw_source, "sort": ["t", 0]}]},
            }

    events = ElasticsearchEventSource(client=_ES()).poll_batch()
    assert len(events) == 1
    assert events[0].ecs is not None
    assert events[0].ecs.labels == {"source_index": "logs-auth-2024.06", "source_doc_id": "doc-42"}
    assert "labels" not in raw_source


def test_core_siem_import_hygiene_subprocess() -> None:
    script = "\n".join(
        [
            "import importlib, pkgutil, sys",
            "import core.siem, core.features",
            "for pkg in (core.siem, core.features):",
            "    for info in pkgutil.walk_packages(pkg.__path__, prefix=f'{pkg.__name__}.'):",
            "        importlib.import_module(info.name)",
            "forbidden = {'polars', 'streamlit', 'kagglehub', 'matplotlib', 'elasticsearch'}",
            "leaked = sorted(forbidden & set(sys.modules))",
            "assert not leaked, f'Forbidden imports leaked: {leaked}'",
            "print('OK')",
        ]
    )
    res = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr + res.stdout
