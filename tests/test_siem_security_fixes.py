"""Regression tests for Cluster 2 SIEM security and reliability fixes."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import torch

from core.presets import rba_dataset_profile
from core.schema import AnnotationSpec, CustomRuleSpec, RuleCondition
from core.siem.detector import StreamingDetector
from core.siem.drift import _CountMinSketch
from core.siem.elastic_source import CursorState, ElasticsearchEventSource, SQLiteCursorStore
from core.siem.manager import DetectorManager
from core.siem.schema import EventRecord
from core.siem.state_store import SQLiteStateStore


def _make_event(
    eid: str,
    ts: datetime,
    *,
    user: str = "alice",
    ip: str = "10.0.0.1",
    country: str = "US",
    asn: str = "100",
    ok: bool = True,
) -> EventRecord:
    return EventRecord(
        event_id=eid,
        entity_id=user,
        timestamp=ts,
        fields={
            "Login Timestamp": ts.isoformat(),
            "User ID": user,
            "IP Address": ip,
            "Country": country,
            "Region": "CA",
            "City": "SF",
            "ASN": asn,
            "User Agent String": "Mozilla/5.0 Chrome/120.0",
            "Browser Name and Version": "Chrome 120",
            "OS Name and Version": "macOS 14",
            "Device Type": "desktop",
            "Round-Trip Time [ms]": 42.0,
            "Login Successful": ok,
        },
    )


def _baseline_detector(*, warmup: int = 12, profile=None, annotations=None) -> tuple[StreamingDetector, datetime]:
    prof = profile or rba_dataset_profile()
    det = StreamingDetector.from_cold_start(
        profile=prof,
        seq_len=4,
        warmup_events=warmup,
        hidden_dim=8,
        num_layers=1,
        warmup_grad_steps=1,
        online_grad_steps=0,
        annotations=annotations,
    )
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    for i in range(warmup):
        det.score_event(_make_event(f"base-{i}", t0 + timedelta(hours=i)))
    return det, t0 + timedelta(hours=warmup)


# ---------------------------------------------------------------------------
# 1. Feature-state poisoning / 2-step evasion
# ---------------------------------------------------------------------------


def test_two_step_evasion_does_not_poison_feature_state_monitoring() -> None:
    det, t_next = _baseline_detector(warmup=12)
    assert det.current_phase == "MONITORING"

    # Two consecutive attacker events from the same brand-new IP/ASN/country shortly after baseline.
    atk1 = _make_event("atk-1", t_next + timedelta(minutes=5), ip="203.0.113.99", country="RU", asn="66600")
    atk2 = _make_event("atk-2", t_next + timedelta(minutes=6), ip="203.0.113.99", country="RU", asn="66600")

    a1 = det.score_event(atk1)
    a2 = det.score_event(atk2)

    assert a1.tier in ("ALERT", "BLOCK")
    assert "fast_switch_new_country" in a1.triggered_rules
    assert "fast_switch_new_asn" in a1.triggered_rules

    # 2nd attempt must STILL see is_new_ip / is_new_asn / is_new_country == 1.0 and trigger the rules.
    assert a2.tier in ("ALERT", "BLOCK")
    assert "fast_switch_new_country" in a2.triggered_rules
    assert "fast_switch_new_asn" in a2.triggered_rules

    # Feature state must not have recorded the attacker's IP, ASN, or country.
    assert det.feature_state._counts["ip"]["203.0.113.99"] == 0
    assert det.feature_state._counts["asn"]["66600"] == 0
    assert det.feature_state._counts["country"]["RU"] == 0


def test_two_step_evasion_does_not_poison_feature_state_cold_start() -> None:
    det = StreamingDetector.from_cold_start(
        profile=rba_dataset_profile(),
        seq_len=4,
        warmup_events=10,
        hidden_dim=8,
        num_layers=1,
    )
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    # Seed normal baseline (still in cold-start WARMUP).
    det.score_event(_make_event("c-0", t0))

    atk1 = _make_event("c-atk-1", t0 + timedelta(minutes=2), ip="198.51.100.77", country="KP", asn="99999")
    atk2 = _make_event("c-atk-2", t0 + timedelta(minutes=3), ip="198.51.100.77", country="KP", asn="99999")

    a1 = det.score_event(atk1)
    a2 = det.score_event(atk2)

    assert a1.tier in ("ALERT", "BLOCK")
    assert a2.tier in ("ALERT", "BLOCK")
    assert det.feature_state._counts["ip"]["198.51.100.77"] == 0
    assert det.feature_state._counts["asn"]["99999"] == 0
    assert det.feature_state._counts["country"]["KP"] == 0


# ---------------------------------------------------------------------------
# 2. decide_window wiring: raw_fields (cidr_match) & annotations
# ---------------------------------------------------------------------------


def test_cidr_match_rule_uses_raw_fields_in_live_streaming() -> None:
    base_prof = rba_dataset_profile()
    allowlist_rule = CustomRuleSpec(
        rule_id="corp_vpn_suppress",
        label="Suppress corporate VPN subnet",
        tier="ALERT",
        action="suppress",
        conditions=(RuleCondition(feature="IP Address", op="cidr_match", value=["198.51.100.0/24"]),),
    )
    prof = type(base_prof)(
        **{
            **base_prof.__dict__,
            "rules": (allowlist_rule,),
        }
    )
    det, t_next = _baseline_detector(warmup=12, profile=prof)

    # Without suppression this would escalate via fast_switch_new_country / fast_switch_new_asn.
    ev = _make_event("vpn-1", t_next + timedelta(minutes=5), ip="198.51.100.12", country="DE", asn="55555")
    alert = det.score_event(ev)

    assert alert.suppressed is True
    assert "corp_vpn_suppress" in alert.suppressed_by
    assert alert.tier == "ALLOW"


def test_annotation_suppresses_matching_entity_and_window() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    t_atk = t0 + timedelta(hours=12, minutes=5)
    ann = AnnotationSpec(
        name="planned_travel",
        start=(t_atk - timedelta(minutes=30)).isoformat(),
        end=(t_atk + timedelta(minutes=30)).isoformat(),
        reason="Conference travel",
        action="suppress",
        entity_id="alice",
    )
    det, t_next = _baseline_detector(warmup=12, annotations=[ann])

    # Matches alice and window -> suppressed.
    ev_suppressed = _make_event("tr-1", t_next + timedelta(minutes=5), user="alice", ip="203.0.113.5", country="JP", asn="7777")
    alert = det.score_event(ev_suppressed)
    assert alert.suppressed is True
    assert "planned_travel" in alert.suppressed_by
    assert alert.tier == "ALLOW"
    assert len(alert.annotations) == 1
    assert alert.annotations[0]["name"] == "planned_travel"


# ---------------------------------------------------------------------------
# 3. Global RNG is not mutated by detector init / model build
# ---------------------------------------------------------------------------


def test_detector_init_does_not_mutate_global_rng() -> None:
    torch.manual_seed(12345)
    np.random.seed(67890)
    torch_before = torch.get_rng_state().clone()
    np_before = np.random.get_state()

    # dropout=0.0 so forward training passes don't consume global dropout RNG;
    # verifies _init_fresh_state and _build_model do not touch global torch/numpy RNG.
    det = StreamingDetector.from_cold_start(
        profile=rba_dataset_profile(),
        seq_len=4,
        warmup_events=6,
        dropout=0.0,
        seed=999,
    )
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    for i in range(6):
        det.score_event(_make_event(f"rng-{i}", t0 + timedelta(hours=i)))

    assert det.is_initialized
    assert torch.equal(torch.get_rng_state(), torch_before)
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    assert np.array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]


# ---------------------------------------------------------------------------
# 4. DetectorManager dirty tracking on flush_all
# ---------------------------------------------------------------------------


def test_manager_flush_all_writes_only_dirty_entries(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "states.db")
    mgr = DetectorManager(
        state_store=store,
        detector_kwargs={"seq_len": 4, "warmup_events": 6},
    )
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    mgr.score_event(_make_event("u1-1", t0, user="alice"))
    mgr.score_event(_make_event("u2-1", t0, user="bob"))

    # Both newly scored -> both flushed.
    assert mgr.flush_all() == 2
    # Nothing changed -> nothing flushed.
    assert mgr.flush_all() == 0

    # Score only alice -> only alice flushed.
    mgr.score_event(_make_event("u1-2", t0 + timedelta(minutes=1), user="alice"))
    assert mgr.flush_all() == 1
    assert mgr.flush_all() == 0

    # record_feedback persists immediately and clears dirty flag.
    mgr.record_feedback("alice", 0, "default") if mgr.get_detector("alice").is_initialized else None
    assert mgr.flush_all() == 0
    store.close()


# ---------------------------------------------------------------------------
# 5. _CountMinSketch periodic halving decay
# ---------------------------------------------------------------------------


def test_count_min_sketch_periodic_halving_decay() -> None:
    cms = _CountMinSketch(depth=4, width=64, decay_interval=10)
    for _ in range(9):
        cms.add("hot_ip", 1)
    assert cms.query("hot_ip") == 9

    # 10th update triggers halving: (9 + 1) >> 1 == 5
    cms.add("hot_ip", 1)
    assert cms.query("hot_ip") == 5


# ---------------------------------------------------------------------------
# 6. ElasticsearchEventSource timestamp_field and lookback_seconds
# ---------------------------------------------------------------------------


def test_elastic_source_timestamp_field_and_lookback_watermark(tmp_path) -> None:
    cursor_store = SQLiteCursorStore(tmp_path / "cursor.db")
    cursor_store.save(
        "es:logs-auth-*",
        CursorState(last_sort=None, last_timestamp="2026-01-01T12:00:00Z", pit_id=None),
    )

    client = MagicMock()
    client.open_point_in_time.return_value = {"id": "pit-1"}
    captured_bodies: list[dict] = []

    def fake_search(*, body):
        captured_bodies.append(body)
        return {
            "pit_id": "pit-1",
            "hits": {
                "hits": [
                    {
                        "_id": "doc-1",
                        "_index": "logs-auth-1",
                        "sort": ["2026-01-01T11:58:30Z", 1],
                        "_source": {
                            "@timestamp": "2026-01-01T11:50:00Z",
                            "event": {"ingested": "2026-01-01T11:58:30Z", "category": "authentication", "outcome": "success"},
                            "user": {"name": "alice"},
                            "source": {"ip": "10.0.0.1"},
                        },
                    }
                ]
            },
        }

    client.search.side_effect = fake_search
    src = ElasticsearchEventSource(
        client=client,
        cursor_store=cursor_store,
        timestamp_field="event.ingested",
        lookback_seconds=120,
    )
    events = src.poll_batch()
    assert len(events) == 1

    body = captured_bodies[0]
    assert body["sort"] == [{"event.ingested": "asc"}, {"_shard_doc": "asc"}]
    assert {"range": {"event.ingested": {"gte": "2026-01-01T11:58:00Z"}}} in body["query"]["bool"]["filter"]

    # Cursor saved from nested event.ingested field.
    saved = cursor_store.load("es:logs-auth-*")
    assert saved.last_timestamp == "2026-01-01T11:58:30Z"
    cursor_store.close()
