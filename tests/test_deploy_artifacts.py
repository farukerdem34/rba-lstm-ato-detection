"""Static and dry-run validation tests for Docker Compose, worker.yaml, Kibana pack, and ELK scripts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from core.siem.config import WorkerConfig
from core.siem.schema import EventRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "deploy" / "scripts"


def test_worker_yaml_and_docker_compose_parse() -> None:
    cfg = WorkerConfig.from_file(ROOT / "deploy" / "worker.yaml")
    assert cfg.elastic.alert_index == "rba-lstm-alerts"
    assert cfg.api.port == 8080

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    assert set(compose["services"]) >= {"elasticsearch", "kibana", "rba-lstm-worker"}


def test_kibana_detection_rule_and_dashboard_ndjson() -> None:
    rule = json.loads((ROOT / "deploy" / "kibana" / "detection-rule.json").read_text("utf-8"))
    assert rule["type"] == "query"
    assert "rba-lstm-alerts*" in rule["index"]

    lines = [ln for ln in (ROOT / "deploy" / "kibana" / "dashboard.ndjson").read_text("utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    by_id = {}
    for ln in lines:
        obj = json.loads(ln)
        assert "id" in obj and "type" in obj
        by_id[obj["id"]] = obj

    # Referential integrity: dashboard -> search -> index-pattern
    dash_ref = by_id["rba-lstm-soc-overview"]["references"][0]
    assert dash_ref["type"] == "search"
    assert dash_ref["id"] in by_id and by_id[dash_ref["id"]]["type"] == "search"

    search_ref = by_id[dash_ref["id"]]["references"][0]
    assert search_ref["type"] == "index-pattern"
    assert search_ref["id"] in by_id and by_id[search_ref["id"]]["type"] == "index-pattern"


def test_seed_sample_events_dry_run_produces_valid_ecs() -> None:
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "seed_sample_events.py"), "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert res.returncode == 0, res.stderr
    docs = json.loads(res.stdout)
    assert len(docs) == 2
    from core.ecs import validate_required_siem_fields

    for d in docs:
        assert validate_required_siem_fields(d) == []
    ev = EventRecord.from_ecs_dict(docs[0])
    assert ev.entity_id.startswith("demo_user_")


def test_elk_common_env_file_interpolation_and_precedence(tmp_path: Path, monkeypatch) -> None:
    sys.path.insert(0, str(SCRIPTS_DIR))
    import _elk_common

    env_file = tmp_path / ".env"
    env_file.write_text(
        "ES_LOCAL_PORT=9205\n"
        "ES_LOCAL_URL=http://localhost:${ES_LOCAL_PORT}\n"
        "KIBANA_LOCAL_PORT=5605\n"
        "ES_LOCAL_PASSWORD=secretpw\n",
        encoding="utf-8",
    )
    parsed = _elk_common.load_env_file(env_file)
    assert parsed["ES_LOCAL_URL"] == "http://localhost:9205"

    monkeypatch.delenv("RBA_LSTM_ES_URL", raising=False)
    monkeypatch.delenv("ES_LOCAL_URL", raising=False)
    monkeypatch.delenv("RBA_LSTM_ES_PASSWORD", raising=False)
    monkeypatch.delenv("ES_LOCAL_PASSWORD", raising=False)
    monkeypatch.delenv("RBA_LSTM_ES_USERNAME", raising=False)
    monkeypatch.delenv("RBA_LSTM_ES_API_KEY", raising=False)
    monkeypatch.delenv("ES_LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("RBA_LSTM_KIBANA_URL", raising=False)

    ns = argparse.Namespace(
        env_file=str(env_file),
        es_url=None,
        kibana_url=None,
        username=None,
        password=None,
        api_key=None,
        insecure=False,
    )
    conn = _elk_common.resolve_connection(ns)
    assert conn.es_url == "http://localhost:9205"
    assert conn.kibana_url == "http://localhost:5605"
    assert conn.username == "elastic"
    assert conn.password == "secretpw"

    # CLI overrides env and env-file
    monkeypatch.setenv("RBA_LSTM_ES_URL", "http://env-host:9200")
    conn_env = _elk_common.resolve_connection(ns)
    assert conn_env.es_url == "http://env-host:9200"

    ns.es_url = "http://cli-host:9200"
    conn_cli = _elk_common.resolve_connection(ns)
    assert conn_cli.es_url == "http://cli-host:9200"


def test_seed_sample_events_recent_and_deterministic_timestamps() -> None:
    sys.path.insert(0, str(SCRIPTS_DIR))
    import seed_sample_events

    now = datetime.now(UTC)
    recent_docs = seed_sample_events.generate_ecs_events(num_users=1, events_per_user=5, step_hours=1.0)
    ts_list = [datetime.fromisoformat(d["@timestamp"].replace("Z", "+00:00")) for d in recent_docs]
    assert ts_list == sorted(ts_list)
    assert abs((now - ts_list[-1]).total_seconds()) < 120

    fixed_start = datetime(2025, 1, 1, 8, 0, 0, tzinfo=UTC)
    det_docs = seed_sample_events.generate_ecs_events(
        num_users=1, events_per_user=3, start_time=fixed_start, step_hours=4.0
    )
    assert det_docs[0]["@timestamp"] == "2025-01-01T08:00:00.000Z"
    assert det_docs[-1]["@timestamp"] == (fixed_start + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def test_seed_sample_events_supports_core_scenarios_and_valid_ecs() -> None:
    sys.path.insert(0, str(SCRIPTS_DIR))
    import seed_sample_events
    from core.ecs import validate_required_siem_fields

    for scenario in ("impossible_travel", "brute_force_burst", "bot_legacy_ua"):
        docs = seed_sample_events.generate_ecs_events(num_users=1, events_per_user=12, scenario=scenario, seed=7)
        assert len(docs) == 12
        for d in docs:
            assert validate_required_siem_fields(d) == [], f"Missing ECS fields for {scenario}: {d}"
        ev = EventRecord.from_ecs_dict(docs[-1])
        assert ev.entity_id == "demo_user_00"


def test_all_elk_scripts_dry_run() -> None:
    scripts = [
        "setup_elasticsearch.py",
        "setup_kibana.py",
        "seed_sample_events.py",
        "run_demo_detection.py",
        "analyze_results.py",
        "run_elk_demo.py",
    ]
    for name in scripts:
        res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / name), "--dry-run"],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        assert res.returncode == 0, f"{name} --dry-run failed: {res.stderr}"
