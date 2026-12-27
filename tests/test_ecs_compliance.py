"""Comprehensive ECS 8.11 compliance tests aligned with Elastic Security SIEM field reference."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.ecs import (
    ECS_VERSION,
    ECSDocument,
    validate_required_siem_fields,
)
from core.presets import (
    ecs_auth_profile,
    rba_dataset_profile,
    splunk_cim_profile,
    transaction_fraud_profile,
)
from core.siem.schema import BucketRollupAggregator, EventRecord, SIEMAlert

REPO_ROOT = Path(__file__).resolve().parents[1]


def _validate_doc_against_mapping(doc: dict[str, Any], properties: dict[str, Any], path: str = "") -> None:
    """Recursively verify every key in doc is explicitly mapped in ES strict properties."""
    for key, val in doc.items():
        full_path = f"{path}.{key}" if path else key
        assert key in properties, f"Unmapped key under dynamic=strict: {full_path}"
        prop_spec = properties[key]
        if prop_spec.get("type") == "flattened":
            continue
        if isinstance(val, dict) and "properties" in prop_spec:
            _validate_doc_against_mapping(val, prop_spec["properties"], full_path)
        elif isinstance(val, list) and val and isinstance(val[0], dict) and "properties" in prop_spec:
            for item in val:
                _validate_doc_against_mapping(item, prop_spec["properties"], f"{full_path}[]")


def _full_ecs_siem_payload() -> dict[str, Any]:
    return {
        "@timestamp": "2026-05-01T12:00:00.000Z",
        "ecs": {"version": ECS_VERSION},
        "event": {
            "id": "evt-full-1",
            "kind": "event",
            "category": ["authentication", "network"],
            "type": ["start", "connection"],
            "action": "user_login",
            "code": "4624",
            "created": "2026-05-01T12:00:01.000Z",
            "duration": 2500000,
            "hash": "abc123",
            "original": "raw syslog line",
            "outcome": "success",
            "provider": "okta",
            "timezone": "UTC",
        },
        "message": "Successful login for alice",
        "user": {"id": "u-123", "name": "alice", "domain": "corp.example"},
        "source": {
            "ip": "203.0.113.10",
            "port": 51234,
            "bytes": 1024,
            "packets": 12,
            "domain": "client.example",
            "geo": {
                "location": {"lat": 37.7749, "lon": -122.4194},
                "city_name": "San Francisco",
                "continent_name": "North America",
                "country_iso_code": "US",
                "country_name": "United States",
                "region_iso_code": "US-CA",
                "region_name": "California",
            },
            "as": {"number": 15169, "organization": {"name": "Google LLC"}},
        },
        "destination": {
            "ip": "198.51.100.20",
            "port": 443,
            "bytes": 4096,
            "packets": 20,
            "domain": "sso.corp.example",
            "geo": {
                "location": {"lat": 40.7128, "lon": -74.0060},
                "country_iso_code": "US",
            },
            "as": {"number": 16509, "organization": {"name": "Amazon.com"}},
        },
        "host": {
            "id": "host-01",
            "name": "web-01.corp.example",
            "architecture": "x86_64",
            "ip": ["10.0.0.10"],
            "mac": ["00:11:22:33:44:55"],
            "os": {"family": "linux", "name": "Ubuntu", "platform": "ubuntu", "version": "24.04", "full": "Ubuntu 24.04"},
        },
        "cloud": {
            "instance": {"id": "i-0123456789abcdef0"},
            "machine": {"type": "m6i.large"},
            "provider": "aws",
            "region": "us-west-2",
        },
        "user_agent": {
            "original": "Mozilla/5.0 Chrome/120.0",
            "name": "Chrome",
            "version": "120.0",
            "os": {"full": "macOS 14", "name": "macOS", "version": "14"},
            "device": {"name": "desktop"},
        },
        "network": {
            "bytes": 5120,
            "community_id": "1:hash==",
            "direction": "inbound",
            "packets": 32,
            "protocol": "https",
            "transport": "tcp",
        },
        "dns": {
            "question": {"name": "sso.corp.example", "registered_domain": "corp.example", "type": "A"},
            "resolved_ip": ["198.51.100.20"],
            "response_code": "NOERROR",
        },
        "http": {
            "version": "1.1",
            "request": {"method": "POST", "referrer": "https://portal.corp.example", "body": {"bytes": 120, "content": "{}"}},
            "response": {"status_code": 200, "body": {"bytes": 400, "content": "{}"}},
        },
        "url": {"domain": "sso.corp.example", "path": "/oauth/token", "original": "https://sso.corp.example/oauth/token"},
        "tls": {
            "server": {
                "hash": {"sha1": "deadbeef"},
                "issuer": "CN=Example CA",
                "ja3s": "123456",
                "not_after": "2027-01-01T00:00:00.000Z",
                "subject": "CN=sso.corp.example",
            }
        },
        "process": {
            "name": "nginx",
            "pid": 1234,
            "ppid": 1,
            "executable": "/usr/sbin/nginx",
            "args": ["-g", "daemon off;"],
            "title": "nginx: master process",
            "working_directory": "/",
            "hash": {"md5": "a1", "sha1": "b2", "sha256": "c3"},
            "parent": {"executable": "/sbin/init", "name": "systemd", "pid": 1},
        },
        "file": {
            "name": "access.log",
            "path": "/var/log/nginx/access.log",
            "target_path": "/var/log/nginx/access.log.1",
            "extension": "log",
            "type": "file",
            "size": 2048,
            "device": "sda1",
            "inode": "99999",
            "mode": "0640",
            "uid": "0",
            "gid": "0",
            "owner": "root",
            "group": "adm",
            "ctime": "2026-05-01T00:00:00.000Z",
            "mtime": "2026-05-01T11:59:00.000Z",
        },
        "agent": {"type": "filebeat", "name": "fb-01", "version": "8.11.0"},
        "related": {"ip": ["203.0.113.10"], "user": ["alice"]},
        "tags": ["corp", "sso"],
        "labels": {"tenant": "acme", "env": "prod"},
    }


def test_ecs_document_roundtrip_and_strict_template() -> None:
    tpl = json.loads((REPO_ROOT / "deploy" / "elasticsearch" / "index-template.json").read_text(encoding="utf-8"))
    props = tpl["template"]["mappings"]["properties"]
    assert tpl["template"]["mappings"]["dynamic"] == "strict"

    raw = _full_ecs_siem_payload()
    assert validate_required_siem_fields(raw) == []

    ecs_doc = ECSDocument.from_dict(raw)
    assert ecs_doc.source is not None and ecs_doc.source.as_ is not None
    assert ecs_doc.source.as_.number == 15169
    assert isinstance(ecs_doc.source.as_.number, int)

    ev = EventRecord.from_ecs_dict(raw)
    assert ev.ecs is not None
    assert ev.entity_id == "alice"
    assert ev.fields["source.as.number"] == "15169"  # categorical string for FeatureEngine
    assert validate_required_siem_fields(ev.to_ecs_dict()) == []

    alert = SIEMAlert(
        event=ev,
        event_index=42,
        score=3.14,
        scoring_mode="mse",
        percentile=0.995,
        threshold=1.5,
        tier="BLOCK",
        tier_level=3,
        ml_tier="ALERT",
        escalated=True,
        triggered_rules=["impossible_travel"],
        top_reasons=[{"feature": "country_changed", "sq_error": 2.5, "share_pct": 60.0, "reason": "Geo jump"}],
        inference_ms=1.75,
        dataset_id="ecs_auth",
        normalized_score=94.2,
    )
    out = alert.to_ecs_dict(profile=ecs_auth_profile())
    assert validate_required_siem_fields(out) == []
    assert out["event"]["kind"] == "alert"
    assert out["event"]["code"] == "BLOCK"
    assert out["event"]["duration"] == 1_750_000
    assert out["event"]["risk_score"] == 94.2
    assert out["event"]["risk_score_norm"] == 94.2
    assert "indicator" in out["event"]["type"]
    assert out["source"]["as"]["number"] == 15169
    assert out["source"]["as"]["organization"]["name"] == "Google LLC"
    assert out["source"]["geo"]["location"] == {"lat": 37.7749, "lon": -122.4194}
    assert out["destination"]["ip"] == "198.51.100.20"
    assert out["host"]["name"] == "web-01.corp.example"
    assert out["cloud"]["provider"] == "aws"
    assert out["network"]["community_id"] == "1:hash=="
    assert out["dns"]["question"]["registered_domain"] == "corp.example"
    assert out["http"]["response"]["status_code"] == 200
    assert out["url"]["path"] == "/oauth/token"
    assert out["tls"]["server"]["hash"]["sha1"] == "deadbeef"
    assert out["process"]["hash"]["sha256"] == "c3"
    assert out["file"]["inode"] == "99999"
    assert out["rule"]["id"] == "impossible_travel"
    assert out["agent"]["type"] == "filebeat"
    assert out["user_agent"]["name"] == "Chrome"
    assert out["user_agent"]["version"] == "120.0"
    assert out["labels"]["tenant"] == "acme"
    assert "entity" not in out
    assert "inference_ms" not in out["anomaly_engine"]
    assert "normalized_score" not in out["anomaly_engine"]
    assert "fields" not in out["anomaly_engine"]
    assert "metadata" not in out["anomaly_engine"]
    _validate_doc_against_mapping(out, props)

    agg = BucketRollupAggregator(bucket_seconds=300)
    assert agg.add(alert) is None
    buckets = agg.flush()
    assert len(buckets) == 1
    assert validate_required_siem_fields(buckets[0]) == []
    _validate_doc_against_mapping(buckets[0], props)


def test_from_row_all_presets_emit_valid_ecs_and_no_leakage() -> None:
    ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    cases = [
        (
            rba_dataset_profile(),
            {
                "Login Timestamp": "2026-05-01 12:00:00.000",
                "User ID": "u1",
                "IP Address": "10.0.0.5",
                "Country": "US",
                "Region": "CA",
                "City": "Austin",
                "ASN": "15169",
                "User Agent String": "Mozilla/5.0",
                "Browser Name and Version": "Chrome 120",
                "OS Name and Version": "Windows 11",
                "Device Type": "desktop",
                "Login Successful": 1,
                "Is Attack IP": 1,
                "Is Account Takeover": 1,
            },
            "authentication",
        ),
        (
            ecs_auth_profile(),
            {
                "@timestamp": ts.isoformat(),
                "user.name": "u2",
                "source.ip": "10.0.0.6",
                "source.geo.country_iso_code": "DE",
                "source.as.number": "3320",
                "event.outcome": "failure",
            },
            "authentication",
        ),
        (
            splunk_cim_profile(),
            {
                "_time": ts.isoformat(),
                "user": "u3",
                "src_ip": "10.0.0.7",
                "src_country": "GB",
                "src_asn": "2856",
                "action": "success",
            },
            "authentication",
        ),
        (
            transaction_fraud_profile(),
            {
                "timestamp": ts.isoformat(),
                "account_id": "acct-9",
                "amount": 125.5,
                "currency": "USD",
                "merchant_category": "retail",
                "merchant_id": "m-42",
                "country": "US",
                "channel": "web",
                "is_fraud": 0,
            },
            "database",
        ),
    ]
    for profile, row, expected_cat in cases:
        ev = EventRecord.from_row(row, profile)
        if profile.label_col:
            assert profile.label_col not in ev.fields
        atk = profile.column_by_role("attack_ip")
        if atk is not None:
            assert atk.name not in ev.fields
        doc = ev.to_ecs_dict(profile=profile)
        assert validate_required_siem_fields(doc) == []
        assert expected_cat in doc["event"]["category"]
        assert "entity" not in doc


def test_ecs_edge_cases_minimal_timestamps_dirty_ints_and_bucket_category() -> None:
    # 1. Minimal ECS doc does not invent fake source/user_agent/related.ip or override outcome
    minimal = {
        "@timestamp": "2026-05-01T12:00:00.000Z",
        "ecs": {"version": ECS_VERSION},
        "event": {"kind": "event", "category": ["authentication"], "type": ["start"]},
        "user": {"name": "bob"},
    }
    ev_min = EventRecord.from_ecs_dict(minimal)
    alert_min = SIEMAlert(
        event=ev_min,
        event_index=0,
        score=0.5,
        scoring_mode="mse",
        percentile=0.5,
        threshold=1.0,
        tier="ALLOW",
        tier_level=0,
        ml_tier="ALLOW",
        escalated=False,
        triggered_rules=[],
        top_reasons=[],
        inference_ms=0.5,
    )
    out_min = alert_min.to_ecs_dict(profile=ecs_auth_profile())
    assert "source" not in out_min
    assert "user_agent" not in out_min
    assert "ip" not in out_min.get("related", {})
    assert out_min["event"]["outcome"] == "unknown"

    # 2. Epoch-millis and slash-formatted timestamps parse cleanly
    ev_epoch = EventRecord.from_ecs_dict({**minimal, "@timestamp": 1714564800000})
    assert ev_epoch.timestamp.year == 2024
    ev_slash = EventRecord.from_ecs_dict({**minimal, "@timestamp": "2026/05/01 12:00:00"})
    assert ev_slash.timestamp == datetime(2026, 5, 1, 12, 0, 0)

    # 3. Malformed integer values return None instead of raising
    for bad_int in ("--5", "²", float("nan"), float("inf")):
        parsed = ECSDocument.from_dict(
            {
                **minimal,
                "source": {"as": {"number": bad_int}, "port": bad_int},
                "http": {"response": {"status_code": bad_int}},
            }
        )
        assert parsed.source is None
        assert parsed.http is None

    # 4. BucketRollupAggregator preserves non-auth domain category
    tx_profile = transaction_fraud_profile()
    tx_ev = EventRecord.from_row(
        {
            "timestamp": "2026-05-01T12:00:00+00:00",
            "account_id": "acct-1",
            "amount": 50.0,
            "currency": "USD",
            "merchant_category": "retail",
            "merchant_id": "m-1",
            "country": "US",
            "channel": "web",
            "is_fraud": 0,
        },
        tx_profile,
    )
    tx_alert = SIEMAlert(
        event=tx_ev,
        event_index=0,
        score=2.0,
        scoring_mode="mse",
        percentile=0.95,
        threshold=1.0,
        tier="ALERT",
        tier_level=2,
        ml_tier="ALERT",
        escalated=False,
        triggered_rules=[],
        top_reasons=[],
        inference_ms=1.0,
    )
    agg = BucketRollupAggregator(bucket_seconds=300)
    agg.add(tx_alert)
    buckets = agg.flush()
    assert len(buckets) == 1
    assert buckets[0]["event"]["category"] == ["database"]


def test_as_int_parses_decimal_integer_strings() -> None:
    from core.ecs import _as_int

    assert _as_int("1.0") == 1
    assert _as_int("  42.0 ") == 42
    assert _as_int("7") == 7
    assert _as_int("nan") is None
    assert _as_int("inf") is None
    assert _as_int("not-a-number") is None
