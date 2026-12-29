"""Tests for strict ES mappings, Kibana rule mappings, bidirectional rules, equalized explainability, and bucket rollup."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.decision import decide_batch, decide_window
from core.explain import explain_all_windows, explain_window
from core.schema import AnnotationSpec, CustomRuleSpec, RuleCondition
from core.siem.elastic_sink import ElasticsearchAlertSink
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


def test_ecs_record_and_bucket_strictly_match_index_template() -> None:
    tpl = json.loads((REPO_ROOT / "deploy" / "elasticsearch" / "index-template.json").read_text(encoding="utf-8"))
    props = tpl["template"]["mappings"]["properties"]
    assert tpl["template"]["mappings"]["dynamic"] == "strict"

    ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    ev = EventRecord(
        event_id="evt-1",
        timestamp=ts,
        entity_id="user-1",
        fields={"ip": "10.0.0.5", "country": "US"},
        source="synthetic",
        anomaly_scenario="impossible_travel",
        ground_truth_anomaly=True,
        metadata={"note": "test"},
    )
    reasons = explain_window(
        np.array([0.5, 4.0, 0.1]),
        ["f1", "f2", "f3"],
        np.array([1.0, 2.0, 3.0]),
        val_feat_log_mean=np.array([-1.0, -1.0, -1.0]),
        val_feat_log_std=np.array([0.5, 0.5, 0.5]),
    )
    alert = SIEMAlert(
        event=ev,
        event_index=0,
        score=2.5,
        scoring_mode="sigma",
        percentile=0.99,
        threshold=1.5,
        tier="ALERT",
        tier_level=2,
        ml_tier="ALERT",
        escalated=False,
        triggered_rules=["r1"],
        top_reasons=reasons,
        inference_ms=1.23,
        normalized_score=87.5,
        influencers=[{"field": "user.name", "value": "user-1", "influencer_score": 87.5}],
        suppressed=False,
        suppressed_by=[],
        annotations=[{"name": "maint", "reason": "window", "start": "2026-05-01T11:00:00Z", "end": "2026-05-01T13:00:00Z", "action": "annotate"}],
    )
    ecs_doc = alert.to_ecs_dict()
    assert ecs_doc["event"]["risk_score"] == 87.5
    assert ecs_doc["event"]["risk_score_norm"] == 87.5
    assert ecs_doc["event"]["category"] == ["authentication"]
    assert "indicator" in ecs_doc["event"]["type"]
    assert "entity" not in ecs_doc
    assert ecs_doc["user"]["id"] == "user-1"
    _validate_doc_against_mapping(ecs_doc, props)

    agg = BucketRollupAggregator(bucket_seconds=300)
    assert agg.add(alert) is None
    bucket_docs = agg.flush()
    assert len(bucket_docs) == 1
    assert bucket_docs[0]["anomaly_engine"]["result_type"] == "bucket"
    assert bucket_docs[0]["anomaly_engine"]["record_count"] == 1
    assert "start" in bucket_docs[0]["event"]
    assert "end" in bucket_docs[0]["event"]
    assert bucket_docs[0]["event"]["risk_score_norm"] == 87.5
    assert "entity" not in bucket_docs[0]
    _validate_doc_against_mapping(bucket_docs[0], props)


def test_kibana_detection_rule_dynamic_mappings() -> None:
    rule = json.loads((REPO_ROOT / "deploy" / "kibana" / "detection-rule.json").read_text(encoding="utf-8"))
    assert rule["risk_score"] == 73
    assert rule["severity"] == "high"
    assert rule["risk_score_mapping"][0]["field"] == "event.code"
    risk_map = {m["value"]: m["risk_score"] for m in rule["risk_score_mapping"]}
    assert risk_map == {"ALERT": 73, "BLOCK": 95}
    assert "event.code" in rule["query"]
    assert 'not anomaly_engine.result_type: "bucket"' in rule["query"]
    assert "not anomaly_engine.suppressed: true" in rule["query"]
    assert rule["interval"] == "5m"
    assert rule["from"] == "now-6m"
    assert rule["severity_mapping"][0]["field"] == "event.code"
    sev_map = {m["value"]: m["severity"] for m in rule["severity_mapping"]}
    assert sev_map == {"ALERT": "high", "BLOCK": "critical"}


def test_bidirectional_rules_operators_and_annotations() -> None:
    rules = [
        CustomRuleSpec(
            rule_id="esc_high_risk_country",
            label="Escalate high-risk country",
            tier="BLOCK",
            action="escalate",
            conditions=(RuleCondition("country", "in", ["KP", "IR"]),),
        ),
        CustomRuleSpec(
            rule_id="cap_corp_vpn",
            label="Cap corporate VPN",
            tier="MFA",
            action="cap_tier",
            max_tier="MFA",
            conditions=(RuleCondition("ip", "cidr_match", "10.0.0.0/8"),),
        ),
        CustomRuleSpec(
            rule_id="skip_scanner",
            label="Skip model update for scanner",
            tier="MFA",
            action="skip_model_update",
            conditions=(RuleCondition("country", "not_in", ["US", "CA"]),),
        ),
    ]
    ann = AnnotationSpec(
        name="travel_window",
        start="2026-05-01T00:00:00Z",
        end="2026-05-02T00:00:00Z",
        reason="Approved travel",
        action="suppress",
        entity_id="user-1",
    )

    # Escalation + cap_tier + skip_model_update without annotation
    d1 = decide_window(
        score=10.0,
        percentile=0.999,
        val_mean=1.0,
        val_std=0.5,
        custom_rules=rules,
        raw_fields={"country": "KP", "ip": "10.1.2.3"},
    )
    assert d1["ml_tier"] == "BLOCK"
    assert d1["tier"] == "MFA"  # capped by cap_corp_vpn
    assert d1["skip_model_update"] is True
    assert d1["suppressed"] is False

    # Annotation suppresses alert
    d2 = decide_batch(
        np.array([10.0]),
        np.array([0.5, 1.0, 1.5]),
        raw_field_rows=[{"country": "US", "ip": "1.2.3.4"}],
        annotations=[ann],
        timestamps=["2026-05-01T12:00:00Z"],
        entity_ids=["user-1"],
    )[0]
    assert d2["ml_tier"] == "BLOCK"
    assert d2["suppressed"] is True
    assert d2["suppressed_by"] == ["travel_window"]
    assert d2["tier"] == "ALLOW"
    assert len(d2["annotations"]) == 1


def test_equalized_explainability_and_legacy_parity() -> None:
    errs = np.array([1.0, 2.0])
    legacy = explain_window(errs, ["f1", "f2"])
    assert [r["feature"] for r in legacy] == ["f2", "f1"]
    assert "equalized_z" not in legacy[0]

    # f1 has lower raw sq_error (1.0 vs 2.0) but much higher equalized_z
    eq = explain_all_windows(
        np.array([errs]),
        ["f1", "f2"],
        val_feat_log_mean=np.array([-5.0, 0.5]),
        val_feat_log_std=np.array([0.5, 0.5]),
    )[0]
    assert eq[0]["feature"] == "f1"
    assert "equalized_z" in eq[0]
    assert "feature_influence" in eq[0]


def test_elastic_sink_with_bucket_rollup() -> None:
    class _FakeESClient:
        def __init__(self) -> None:
            self.docs: list[dict[str, Any]] = []

        def bulk(self, *, operations: list[dict[str, Any]]) -> dict[str, Any]:
            for i in range(1, len(operations), 2):
                self.docs.append(operations[i])
            return {"errors": False, "items": []}

    client = _FakeESClient()
    sink = ElasticsearchAlertSink(client=client, enable_bucket_rollup=True, bucket_seconds=300, batch_size=10)
    t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    for i, dt in enumerate([t0, t0 + timedelta(seconds=60), t0 + timedelta(seconds=400)]):
        ev = EventRecord(event_id=f"e-{i}", timestamp=dt, entity_id="u1", fields={})
        sink.emit(
            SIEMAlert(
                event=ev,
                event_index=i,
                score=1.0 + i,
                scoring_mode="sigma",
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
        )
    sink.close()
    result_types = [d["anomaly_engine"]["result_type"] for d in client.docs]
    assert result_types.count("record") == 3
    assert result_types.count("bucket") == 2


def test_streaming_detector_propagates_suppression_fields() -> None:
    from dataclasses import replace

    from core.presets import ecs_auth_profile
    from core.siem import StreamingDetector

    suppress_rule = CustomRuleSpec(
        rule_id="suppress_corp_ip",
        label="Suppress Corp IP",
        tier="MFA",
        action="suppress",
        conditions=(RuleCondition(feature="is_private_ip", op="==", value=1),),
    )
    profile = replace(ecs_auth_profile(), rules=(suppress_rule,))
    det = StreamingDetector.from_cold_start(
        profile=profile,
        seq_len=3,
        warmup_events=5,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
        out_of_order_policy="score_only",
    )

    def _ev(i: int, dt: datetime) -> EventRecord:
        return EventRecord.from_ecs_dict(
            {
                "@timestamp": dt.isoformat(),
                "event": {"id": f"sup-{i}", "kind": "event", "category": ["authentication"], "type": ["start"], "outcome": "success"},
                "user": {"name": "u-sup"},
                "source": {"ip": "10.0.0.5", "geo": {"country_iso_code": "US"}, "as": {"number": 7922}},
            }
        )

    t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    # 1. Cold-start warmup path (_score_cold_event)
    cold_alert = det.score_event(_ev(0, t0))
    assert cold_alert.phase == "WARMUP"
    assert cold_alert.suppressed is True
    assert cold_alert.suppressed_by == ["suppress_corp_ip"]

    # Fill warmup to initialize the model, then emit an out-of-order event (_score_event_no_update)
    for i in range(1, 6):
        det.score_event(_ev(i, t0 + timedelta(hours=i)))
    ooo_alert = det.score_event(_ev(99, t0 + timedelta(minutes=30)))
    assert ooo_alert.is_out_of_order is True
    assert ooo_alert.suppressed is True
    assert ooo_alert.suppressed_by == ["suppress_corp_ip"]


def test_combinator_any_rule_matches_when_first_field_is_missing() -> None:
    rule = CustomRuleSpec(
        rule_id="any_with_missing",
        label="Any rule tolerates missing field",
        tier="ALERT",
        combinator="any",
        conditions=(
            RuleCondition("missing_field", "==", "x"),
            RuleCondition("country", "in", ["RU", "KP"]),
        ),
    )
    dec = decide_window(0.1, 0.5, 0.1, 0.1, features={"country": "RU"}, custom_rules=[rule])
    assert dec["tier"] == "ALERT"
    assert "any_with_missing" in dec["triggered_rules"]


def test_enable_rule_escalation_false_still_applies_protective_custom_controls() -> None:
    from core.decision import DecisionConfig

    rules = [
        CustomRuleSpec(
            rule_id="esc_country",
            label="Escalate KP",
            tier="BLOCK",
            action="escalate",
            conditions=(RuleCondition("country", "==", "KP"),),
        ),
        CustomRuleSpec(
            rule_id="cap_vpn",
            label="Cap VPN",
            tier="MFA",
            action="cap_tier",
            max_tier="MFA",
            conditions=(RuleCondition("ip", "cidr_match", "10.0.0.0/8"),),
        ),
        CustomRuleSpec(
            rule_id="suppress_bot",
            label="Suppress healthcheck",
            tier="MFA",
            action="suppress",
            conditions=(RuleCondition("ua", "==", "healthcheck"),),
        ),
        CustomRuleSpec(
            rule_id="skip_scanner",
            label="Skip model update",
            tier="MFA",
            action="skip_model_update",
            conditions=(RuleCondition("scanner", "==", True),),
        ),
    ]
    cfg = DecisionConfig(enable_rule_escalation=False)

    # Escalation rule must not fire when enable_rule_escalation=False
    d_esc = decide_window(
        score=0.1, percentile=0.1, val_mean=0.5, val_std=0.2, config=cfg,
        custom_rules=rules, raw_fields={"country": "KP", "ip": "1.2.3.4"},
    )
    assert d_esc["tier"] == "ALLOW"
    assert "esc_country" not in d_esc["triggered_rules"]

    # cap_tier and skip_model_update must still apply
    d_cap = decide_window(
        score=10.0, percentile=0.999, val_mean=1.0, val_std=0.5, config=cfg,
        custom_rules=rules, raw_fields={"country": "US", "ip": "10.1.2.3", "scanner": True},
    )
    assert d_cap["ml_tier"] == "BLOCK"
    assert d_cap["tier"] == "MFA"
    assert d_cap["skip_model_update"] is True
    assert set(d_cap["triggered_rules"]) == {"cap_vpn", "skip_scanner"}

    # suppress must still apply
    d_sup = decide_window(
        score=10.0, percentile=0.999, val_mean=1.0, val_std=0.5, config=cfg,
        custom_rules=rules, raw_fields={"ua": "healthcheck"},
    )
    assert d_sup["suppressed"] is True
    assert d_sup["suppressed_by"] == ["suppress_bot"]
    assert d_sup["tier"] == "ALLOW"


def test_suppressed_event_normalizes_risk_score_and_preserves_raw_risk() -> None:
    ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    ev = EventRecord(event_id="sup-risk-1", timestamp=ts, entity_id="alice", fields={})
    alert = SIEMAlert(
        event=ev,
        event_index=0,
        score=4.2,
        scoring_mode="sigma",
        percentile=0.99,
        threshold=1.5,
        tier="ALLOW",
        tier_level=0,
        ml_tier="BLOCK",
        escalated=False,
        triggered_rules=["suppress_corp"],
        top_reasons=[],
        inference_ms=1.0,
        normalized_score=92.5,
        suppressed=True,
        suppressed_by=["suppress_corp"],
    )
    doc = alert.to_ecs_dict()
    assert doc["event"]["risk_score"] == 0.0
    assert doc["event"]["risk_score_norm"] == 0.0
    assert doc["anomaly_engine"]["raw_risk_score"] == 92.5

    agg = BucketRollupAggregator(bucket_seconds=300)
    agg.add(alert)
    bucket_docs = agg.flush()
    assert bucket_docs[0]["event"]["risk_score"] == 0.0
