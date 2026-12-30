"""Static and dry-run validation tests for Docker Compose, worker.yaml, Kibana pack, and ELK scripts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from core.siem.config import WorkerConfig
from core.siem.schema import EventRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "deploy" / "scripts"


@contextmanager
def _temp_sys_path(path: Path) -> Iterator[None]:
    """Temporarily prepend ``path`` to ``sys.path`` and restore it on exit."""
    orig = list(sys.path)
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    try:
        yield
    finally:
        sys.path[:] = orig


def test_worker_yaml_and_docker_compose_parse() -> None:
    cfg = WorkerConfig.from_file(ROOT / "deploy" / "worker.yaml")
    assert cfg.elastic.alert_index == "rba-lstm-alerts"
    assert cfg.elastic.min_alert_tier == "MFA"
    assert cfg.logging.format == "json"
    assert cfg.api.port == 8080

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    assert set(compose["services"]) >= {"elasticsearch", "kibana", "rba-lstm-worker"}
    for svc_name, expected_port in (("elasticsearch", "9200"), ("kibana", "5601"), ("rba-lstm-worker", "8080")):
        ports = compose["services"][svc_name]["ports"]
        assert ports == [f"127.0.0.1:{expected_port}:{expected_port}"]
        assert "no-new-privileges:true" in compose["services"][svc_name].get("security_opt", [])
    assert "es-data" in compose["volumes"]
    assert "rba-state" in compose["volumes"]
    assert "ALL" in compose["services"]["rba-lstm-worker"]["cap_drop"]

    dockerfile = (ROOT / "Dockerfile").read_text("utf-8")
    assert "python:3.12-slim" not in dockerfile
    assert "uv:latest" not in dockerfile
    assert "uv sync --frozen --no-dev --extra elastic --extra api" in dockerfile
    assert "download.pytorch.org/whl/cpu" in dockerfile
    assert "RBA_LSTM_API_SSL_CERTFILE" in dockerfile


def test_kibana_detection_rule_and_dashboard_ndjson() -> None:
    ilm = json.loads((ROOT / "deploy" / "elasticsearch" / "ilm-policy.json").read_text("utf-8"))
    tmpl = json.loads((ROOT / "deploy" / "elasticsearch" / "index-template.json").read_text("utf-8"))
    assert tmpl["template"]["settings"]["index.lifecycle.name"] == "rba-lstm-alerts-policy"
    assert tmpl["template"]["settings"]["index.lifecycle.rollover_alias"] == "rba-lstm-alerts"
    assert "number_of_replicas" in tmpl.get("_meta", {}).get("description", "")
    # No-op shrink must not be configured when primary shards == 1
    warm_actions = ilm["policy"]["phases"].get("warm", {}).get("actions", {})
    if tmpl["template"]["settings"]["number_of_shards"] == 1:
        assert "shrink" not in warm_actions

    rule = json.loads((ROOT / "deploy" / "kibana" / "detection-rule.json").read_text("utf-8"))
    assert rule["type"] == "query"
    assert "rba-lstm-alerts*" in rule["index"]
    assert 'not anomaly_engine.result_type: "bucket"' in rule["query"]
    assert "not anomaly_engine.suppressed: true" in rule["query"]
    assert rule["interval"] == "5m"
    assert rule["from"] == "now-6m"
    assert all(m.get("field") == "event.code" and m.get("value") for m in rule["risk_score_mapping"])

    raw_ndjson = (ROOT / "deploy" / "kibana" / "dashboard.ndjson").read_text("utf-8")
    assert '"NORMAL"' not in raw_ndjson and r'\"NORMAL\"' not in raw_ndjson
    assert '"WATCH"' not in raw_ndjson and r'\"WATCH\"' not in raw_ndjson
    assert r'\"ALLOW\"' in raw_ndjson and r'\"MFA\"' in raw_ndjson
    assert "source.geo.country_name" not in raw_ndjson
    assert "source.geo.country_iso_code" in raw_ndjson

    lines = [ln for ln in raw_ndjson.splitlines() if ln.strip()]
    assert len(lines) == 4
    by_id = {}
    for ln in lines:
        obj = json.loads(ln)
        assert "id" in obj and "type" in obj
        by_id[obj["id"]] = obj

    assert "rba-lstm-source-auth-dataview" in by_id
    assert by_id["rba-lstm-source-auth-dataview"]["type"] == "index-pattern"

    # event.id URL field formatter on alerts data view & column in Discover search
    fmt_map = json.loads(by_id["rba-lstm-alerts-dataview"]["attributes"]["fieldFormatMap"])
    assert fmt_map["event.id"]["id"] == "url"
    assert "rba-lstm-source-auth-dataview" in fmt_map["event.id"]["params"]["urlTemplate"]
    assert "event.id" in by_id["rba-lstm-alerts-search"]["attributes"]["columns"]

    # Referential integrity: every reference resolves to an existing object with matching type
    for obj in by_id.values():
        for ref in obj.get("references", []):
            assert ref["id"] in by_id, f"Broken reference {ref} in {obj['id']}"
            assert by_id[ref["id"]]["type"] == ref["type"], f"Type mismatch for {ref} in {obj['id']}"

    dash = by_id["rba-lstm-soc-overview"]
    dash_ref = dash["references"][0]
    assert dash_ref["type"] == "search"
    assert dash_ref["id"] == "rba-lstm-alerts-search"

    search_ref = by_id[dash_ref["id"]]["references"][0]
    assert search_ref["type"] == "index-pattern"
    assert search_ref["id"] == "rba-lstm-alerts-dataview"

    # Dashboard panels: 14 inline Lens + 1 Discover search, valid 48-col grid with no overlaps
    panels = json.loads(dash["attributes"]["panelsJSON"])
    assert len(panels) == 15
    lens_panels = [p for p in panels if p["type"] == "lens"]
    search_panels = [p for p in panels if p["type"] == "search"]
    assert len(lens_panels) == 14
    assert len(search_panels) == 1
    assert search_panels[0]["gridData"]["y"] == max(p["gridData"]["y"] for p in panels)

    ref_names = {r["name"] for r in dash["references"]}
    drilldown_panels = {}
    for p in lens_panels:
        state = p["embeddableConfig"]["attributes"]["state"]
        assert 'not anomaly_engine.result_type : "bucket"' in state["query"]["query"]
        layers = state["datasourceStates"]["formBased"]["layers"]
        assert len(layers) == 1
        layer_id = next(iter(layers))
        assert f"{p['panelIndex']}:indexpattern-datasource-layer-{layer_id}" in ref_names
        evs = p["embeddableConfig"].get("enhancements", {}).get("dynamicActions", {}).get("events", [])
        if evs:
            drilldown_panels[p["panelIndex"]] = evs

    assert set(drilldown_panels) == {
        "trend-rba-tier-volume",
        "table-top-risky-users",
        "bar-top-source-ips",
        "bar-top-source-countries",
    }
    for pid, evs in drilldown_panels.items():
        assert evs[0]["action"]["factoryId"] == "URL_DRILLDOWN", f"Missing URL_DRILLDOWN on {pid}"
        assert "rba-lstm-source-auth-dataview" in evs[0]["action"]["config"]["url"]["template"]

    for i, a in enumerate(panels):
        ga = a["gridData"]
        assert 0 <= ga["x"] and ga["w"] > 0 and ga["h"] > 0 and ga["x"] + ga["w"] <= 48
        for b in panels[i + 1 :]:
            gb = b["gridData"]
            overlap_x = ga["x"] < gb["x"] + gb["w"] and gb["x"] < ga["x"] + ga["w"]
            overlap_y = ga["y"] < gb["y"] + gb["h"] and gb["y"] < ga["y"] + ga["h"]
            assert not (overlap_x and overlap_y), f"Panels overlap: {a['panelIndex']} vs {b['panelIndex']}"

    # Controls: 4 dropdown controls with matching data view references
    ctrl_group = dash["attributes"]["controlGroupInput"]
    ctrl_panels = json.loads(ctrl_group["panelsJSON"])
    ctrl_fields = {c["explicitInput"]["fieldName"] for c in ctrl_panels.values()}
    assert ctrl_fields == {"event.code", "user.id", "rule.name", "anomaly_engine.result_type"}
    for cid in ctrl_panels:
        assert f"controlGroup_{cid}:optionsListDataView" in ref_names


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
    with _temp_sys_path(SCRIPTS_DIR):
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
    with _temp_sys_path(SCRIPTS_DIR):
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
    with _temp_sys_path(SCRIPTS_DIR):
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
