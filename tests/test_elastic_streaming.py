"""Tests for Elastic-inspired adaptive streaming drift, persistence, derating, and population sketches."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from core.siem.config import DetectorConfig
from core.siem.detector import StreamingDetector
from core.siem.drift import (
    MultiEventPersistenceTracker,
    PopulationSketchTracker,
    TimeDecayedStats,
    UndoableChangePointDetector,
    compute_outlier_derate_weight,
)
from core.siem.manager import DetectorManager
from core.siem.schema import EventRecord


def _make_event(
    user_id: str = "u1",
    ts: datetime | None = None,
    *,
    ip: str = "198.51.100.10",
    asn: str = "64512",
    country: str = "US",
    login_ok: bool = True,
    event_id: str | None = None,
) -> EventRecord:
    t = ts or datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    return EventRecord(
        entity_id=user_id,
        timestamp=t,
        event_id=event_id,
        fields={
            "IP Address": ip,
            "ASN": asn,
            "Country": country,
            "Region": "CA",
            "City": "San Jose",
            "OS Name and Version": "macOS 15",
            "Browser Name and Version": "Chrome 130",
            "Device Type": "desktop",
            "Login Successful": login_ok,
        },
    )


def test_outlier_derate_weight_smooth_and_bounded() -> None:
    assert compute_outlier_derate_weight(0.5) == 1.0
    assert compute_outlier_derate_weight(1.0) == 1.0
    assert compute_outlier_derate_weight(3.0) == 0.0
    assert compute_outlier_derate_weight(5.0) == 0.0
    w_mid = compute_outlier_derate_weight(1.8)
    assert 0.0 < w_mid < 1.0
    assert compute_outlier_derate_weight(2.5) < w_mid


def test_time_decayed_stats_and_cv_floor() -> None:
    stats = TimeDecayedStats(decay_half_life_sec=14.0 * 86_400.0, c_min=0.15)
    t0 = 1_700_000_000.0
    for i in range(10):
        stats.update(10.0, t0 + i * 60.0, weight=1.0)
    # Zero variance -> CV floor should keep std >= 0.15 * 10.0 = 1.5
    assert stats.mean == pytest.approx(10.0, rel=1e-3)
    assert stats.std >= 1.5

    # After 30 days, a new regime at 20.0 should pull mean up significantly
    stats.update(20.0, t0 + 30.0 * 86_400.0, weight=1.0)
    assert stats.mean > 10.5


def test_undoable_change_point_shift_and_rollback() -> None:
    cp = UndoableChangePointDetector(window_size=6, probation_events=5, z_threshold=2.0)
    # Baseline regime ~ 1.0
    for _ in range(6):
        res = cp.update(1.0)
        assert not res.shift_detected

    # Shifted regime ~ 5.0
    detected = False
    for _ in range(6):
        res = cp.update(5.0)
        if res.shift_detected:
            detected = True
            cp.attach_snapshot({"model": "v1"})
            break
    assert detected
    assert cp.in_probation

    # Reversion back to 1.0 triggers undo
    undone = False
    for _ in range(6):
        res = cp.update(1.0)
        if res.should_undo:
            undone = True
            snap = cp.consume_snapshot()
            assert snap == {"model": "v1"}
            break
    assert undone
    assert not cp.in_probation


def test_multi_event_persistence_escalation_and_poisoning_halt() -> None:
    tracker = MultiEventPersistenceTracker(window_size=8, min_fill_ratio=0.75, z_persist_threshold=1.8)
    # Feed normal events first
    for _ in range(5):
        res = tracker.update(0.2)
        assert not res.should_escalate
        assert not res.suppress_train

    # Feed sustained moderate anomalies (slow-and-low)
    escalated = False
    for _ in range(6):
        res = tracker.update(1.8)
        if res.should_escalate:
            escalated = True
            assert res.suppress_train
    assert escalated


def test_detector_config_defaults() -> None:
    cfg = DetectorConfig()
    assert cfg.enable_change_point is True
    assert cfg.enable_persistence_tracker is True
    assert cfg.enable_outlier_derating is True
    assert cfg.enable_progressive_cold_start is True
    assert cfg.enable_population_sketch is True
    assert cfg.population_spray_threshold == 5
    assert cfg.decay_half_life_sec == pytest.approx(14.0 * 86_400.0)


def test_progressive_cold_start_and_state_roundtrip() -> None:
    det = StreamingDetector.from_cold_start(
        seq_len=4,
        warmup_events=12,
        enable_progressive_cold_start=True,
    )
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    for i in range(15):
        alert = det.score_event(_make_event("u1", t0 + timedelta(minutes=i)))
        if i < 4:  # Stage 1: ALLOW ceiling (unless rule-escalated)
            if not alert.escalated:
                assert alert.tier == "ALLOW"

    payload = det.save_state()
    restored = StreamingDetector.from_state(payload)
    assert restored.enable_change_point is True
    assert restored.enable_persistence_tracker is True
    assert restored.enable_outlier_derating is True
    assert restored.enable_progressive_cold_start is True


def test_population_sketch_password_spray_across_users() -> None:
    mgr = DetectorManager(
        detector_kwargs={"seq_len": 4, "warmup_events": 10},
        enable_population_sketch=True,
        population_spray_threshold=4,
    )
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    spray_ip = "203.0.113.99"
    # 4 different users fail from the same IP during WARMUP
    for idx in range(4):
        alert = mgr.score_event(
            _make_event(f"user_{idx}", t0 + timedelta(seconds=idx * 10), ip=spray_ip, login_ok=False)
        )
        assert alert.phase == "WARMUP"

    # 5th user from the same IP should be escalated even during WARMUP
    alert_5 = mgr.score_event(
        _make_event("user_4", t0 + timedelta(seconds=50), ip=spray_ip, login_ok=False)
    )
    assert alert_5.tier_level >= 2
    assert "population_password_spray" in alert_5.triggered_rules


def test_monitoring_normalized_score_cp_snapshot_skip_rule_and_scaler_floor() -> None:
    from dataclasses import replace

    from core.presets import rba_dataset_profile
    from core.schema import CustomRuleSpec, RuleCondition

    # (a) normalized_score is populated in [0, 100] and (d) scaler.scale_ has >= 1e-3 floor
    det = StreamingDetector.from_cold_start(seq_len=4, warmup_events=10)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    last_alert = None
    for i in range(13):
        last_alert = det.score_event(_make_event("u1", t0 + timedelta(minutes=i), event_id=f"n-{i}"))
    assert last_alert is not None
    assert last_alert.phase == "MONITORING"
    assert last_alert.normalized_score is not None
    assert 0.0 <= last_alert.normalized_score <= 100.0
    assert det.scaler is not None
    assert float(det.scaler.scale_.min()) >= 1e-3

    # (c) CP snapshot survives save_state / from_state while in probation
    det._change_point.in_probation = True
    det._change_point.probation_remaining = 5
    det._cp_snapshot_bytes = det.save_state()
    reloaded = StreamingDetector.from_state(det.save_state())
    assert reloaded._change_point.in_probation is True
    assert reloaded._cp_snapshot_bytes is not None

    # (b) skip_model_update custom rule prevents training update during MONITORING
    skip_rule = CustomRuleSpec(
        rule_id="skip_always",
        label="Skip update for all events",
        tier="MFA",
        action="skip_model_update",
        conditions=(RuleCondition("log_time_delta", ">=", 0.0),),
    )
    prof = replace(rba_dataset_profile(), rules=(skip_rule,))
    det_skip = StreamingDetector.from_cold_start(profile=prof, seq_len=4, warmup_events=8)
    for i in range(9):
        a = det_skip.score_event(_make_event("u1", t0 + timedelta(minutes=i), country="US", event_id=f"s-{i}"))
    assert a.phase == "MONITORING"
    assert a.model_updated is False


def test_population_sketch_expires_stale_failures() -> None:
    tracker = PopulationSketchTracker(window_sec=3600.0)
    t0 = 1_700_000_000.0
    for i in range(4):
        tracker.update(ip="198.51.100.77", asn="64512", user_id=f"u{i}", failed=True, timestamp_sec=t0 + i * 10)
    assert tracker.query_ip("198.51.100.77", timestamp_sec=t0 + 60)["distinct_failed_users"] == 4
    # After > 1 hour, those failures expire
    assert tracker.query_ip("198.51.100.77", timestamp_sec=t0 + 4000)["distinct_failed_users"] == 0


def test_normalized_score_and_ecs_risk_score_monotonic_by_tier() -> None:
    import numpy as np

    det = StreamingDetector.from_cold_start(seq_len=4, warmup_events=10)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    # Rule-escalated WARMUP alert must carry tier floor >= 72
    ev_rule = _make_event("u_warmup", t0, ip="203.0.113.1", asn="64500", country="RU", login_ok=True, event_id="w-0")
    det.score_event(ev_rule)
    ev_rule2 = _make_event(
        "u_warmup",
        t0 + timedelta(minutes=2),
        ip="198.51.100.200",
        asn="64599",
        country="CN",
        login_ok=True,
        event_id="w-1",
    )
    a_warmup_esc = det.score_event(ev_rule2)
    assert a_warmup_esc.phase == "WARMUP"
    assert a_warmup_esc.tier == "ALERT"
    assert a_warmup_esc.normalized_score is not None and a_warmup_esc.normalized_score >= 70.0
    assert a_warmup_esc.to_ecs_document().event.risk_score >= 70.0

    # MONITORING monotonic calibration across ALLOW / MFA / ALERT / BLOCK
    det_mon = StreamingDetector.from_cold_start(seq_len=4, warmup_events=10)
    for i in range(12):
        det_mon.score_event(_make_event("u_mon", t0 + timedelta(hours=1, minutes=i), event_id=f"m-{i}"))
    assert det_mon.current_phase == "MONITORING"
    val_errs = det_mon.active_val_errors
    thrs = det_mon.tier_thresholds
    v_mean = float(np.mean(val_errs))

    s_allow = det_mon._compute_normalized_score(v_mean * 0.9, val_errs, "ALLOW")
    s_mfa = det_mon._compute_normalized_score(float(thrs["MFA"]) * 1.01, val_errs, "MFA")
    s_alert = det_mon._compute_normalized_score(float(thrs["ALERT"]) * 1.01, val_errs, "ALERT")
    s_block = det_mon._compute_normalized_score(float(thrs["BLOCK"]) * 2.0, val_errs, "BLOCK")
    assert s_allow < 35.0
    assert 40.0 <= s_mfa < 70.0
    assert 70.0 <= s_alert < 90.0
    assert 90.0 <= s_block <= 100.0
    assert s_allow < s_mfa < s_alert < s_block

    # Rule-escalated ALERT with low raw ML score still hits ECS risk_score floor
    low_score_alert = det_mon.score_event(
        _make_event("u_mon", t0 + timedelta(hours=1, minutes=20), event_id="m-last")
    )
    from dataclasses import replace as _replace

    esc_ecs = _replace(low_score_alert, tier="ALERT", tier_level=2, escalated=True, normalized_score=12.0).to_ecs_document()
    blk_ecs = _replace(low_score_alert, tier="BLOCK", tier_level=3, escalated=True, normalized_score=3.1).to_ecs_document()
    assert esc_ecs.event.risk_score >= 70.0
    assert blk_ecs.event.risk_score >= 90.0


def test_normal_stream_has_low_far_without_persistence_lockout() -> None:
    import numpy as np

    det = StreamingDetector.from_cold_start(
        seq_len=6,
        warmup_events=25,
        hidden_dim=16,
        num_layers=1,
        adaptive_threshold=True,
        enable_persistence_tracker=True,
    )
    rng = np.random.default_rng(42)
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    alerts = 0
    total = 150
    for i in range(total):
        ts = t0 + timedelta(days=i, hours=int(rng.integers(0, 4)))
        ev = _make_event("u_normal", ts, login_ok=bool(rng.random() > 0.03), event_id=f"norm-{i}")
        a = det.score_event(ev)
        if a.tier in ("ALERT", "BLOCK"):
            alerts += 1
    assert alerts / total < 0.05, f"Expected <5% FAR on normal stream, got {alerts}/{total}"


def test_score_out_of_order_empty_window_returns_allow() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    det = StreamingDetector.from_cold_start(
        seq_len=4,
        warmup_events=8,
        hidden_dim=8,
        num_layers=1,
        out_of_order_policy="score_only",
    )
    for i in range(8):
        det.score_event(_make_event("u_ooo", t0 + timedelta(hours=i), event_id=f"w-{i}"))
    assert det.is_initialized
    det._window_num.clear()
    det._window_cat.clear()
    alert = det.score_event(_make_event("u_ooo", t0 - timedelta(hours=1), event_id="late-0"))
    assert alert.is_out_of_order is True
    assert alert.tier == "ALLOW"
    assert alert.model_updated is False


def test_cold_start_alert_does_not_advance_last_timestamp() -> None:
    from core.presets import ecs_auth_profile
    from core.schema import CustomRuleSpec, RuleCondition

    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    profile = ecs_auth_profile()
    profile_with_rule = type(profile)(
        **{
            **profile.__dict__,
            "rules": (
                CustomRuleSpec(
                    rule_id="force_alert",
                    label="Force alert on new country",
                    tier="ALERT",
                    conditions=(RuleCondition(feature="is_new_country", op="==", value=1.0),),
                ),
            ),
        }
    )
    det = StreamingDetector.from_cold_start(
        profile=profile_with_rule,
        seq_len=4,
        warmup_events=10,
        hidden_dim=8,
        num_layers=1,
        out_of_order_policy="score_only",
    )
    a0 = det.score_event(_make_event("u_cold", t0, country="US", event_id="c-0"))
    assert a0.tier == "ALERT"
    assert det._last_timestamp is None
    # Anti-poisoning: a blocked cold-start event must not teach US into feature_state
    t1 = t0 + timedelta(hours=1)
    a1 = det.score_event(_make_event("u_cold", t1, country="US", event_id="c-1"))
    assert a1.tier == "ALERT"
    assert det._last_timestamp is None
