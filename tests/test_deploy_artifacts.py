"""Static validation tests for Docker Compose, worker.yaml, Kibana pack, and ECS seeder (P1.4)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from core.siem.config import WorkerConfig
from core.siem.schema import EventRecord

ROOT = Path(__file__).resolve().parents[1]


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
    assert len(lines) >= 2
    for ln in lines:
        obj = json.loads(ln)
        assert "id" in obj and "type" in obj


def test_seed_sample_events_dry_run_produces_valid_ecs() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "deploy" / "scripts" / "seed_sample_events.py"), "--dry-run"],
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
