"""P0.5: Production hardening tests (private IP, dedup, out-of-order, store-backed feedback, 1K users)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
import torch

from core.features.parsing import is_private_ip_value
from core.presets import ecs_auth_profile
from core.siem import DetectorManager, EventRecord, SQLiteStateStore, StreamingDetector


def _ecs_ev(uid: str, i: int, *, ts: datetime | None = None, event_id: str | None = None) -> EventRecord:
    base = datetime(2024, 6, 1, 8, 0, 0) + timedelta(hours=4 * i)
    ev = EventRecord.from_ecs_dict(
        {
            "@timestamp": (ts or base).isoformat() + "Z",
            "user": {"name": uid},
            "source": {
                "ip": f"10.0.{i % 3}.{1 + (i % 5)}",
                "geo": {"country_iso_code": "US", "region_name": "CA", "city_name": "San Jose"},
                "as": {"number": "7922"},
            },
            "user_agent": {
                "original": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
                "name": "Chrome 120",
                "os": {"full": "Windows 10"},
                "device": {"name": "desktop"},
            },
            "event": {"id": event_id or f"{uid}-ev-{i}", "outcome": "success"},
        }
    )
    return ev


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("10.0.0.1", 1.0),
        ("172.16.0.1", 1.0),
        ("172.31.255.254", 1.0),
        ("192.168.1.100", 1.0),
        ("127.0.0.1", 1.0),
        ("100.64.0.1", 1.0),  # CGNAT
        ("169.254.1.1", 1.0),  # link-local
        ("::1", 1.0),
        ("fc00::1", 1.0),
        ("fd12:3456::1", 1.0),
        ("fe80::1", 1.0),
        ("::ffff:10.0.0.1", 1.0),
        ("  10.1.2.3  ", 1.0),
        ("8.8.8.8", 0.0),
        ("172.15.255.255", 0.0),
        ("172.32.0.1", 0.0),
        ("::ffff:8.8.8.8", 0.0),
        ("2001:4860:4860::8888", 0.0),
        ("", 0.0),
        ("not-an-ip", 0.0),
    ],
)
def test_is_private_ip_value(ip: str, expected: float) -> None:
    assert is_private_ip_value(ip) == expected


def test_event_id_dedup_and_checkpoint_roundtrip() -> None:
    profile = ecs_auth_profile()
    det = StreamingDetector.from_cold_start(
        profile=profile, seq_len=4, warmup_events=8, hidden_dim=8, num_layers=1, dedup_cache_size=50
    )
    for i in range(10):
        a = det.score_event(_ecs_ev("alice", i))
        assert not a.is_duplicate
        assert a.event_index == i

    dup = det.score_event(_ecs_ev("alice", 5, event_id="alice-ev-5"))
    assert dup.is_duplicate is True
    assert dup.event_index == -1
    assert dup.model_updated is False
    assert det.duplicates_skipped == 1
    assert det._event_counter == 10

    restored = StreamingDetector.from_state(det.save_state())
    dup2 = restored.score_event(_ecs_ev("alice", 5, event_id="alice-ev-5"))
    assert dup2.is_duplicate is True
    assert restored.duplicates_skipped == 2
    assert restored._event_counter == 10


def test_dedup_cache_lru_eviction() -> None:
    profile = ecs_auth_profile()
    det = StreamingDetector.from_cold_start(
        profile=profile, seq_len=4, warmup_events=6, hidden_dim=8, num_layers=1, dedup_cache_size=3
    )
    for i in range(5):
        det.score_event(_ecs_ev("bob", i))
    # Only last 3 event_ids (2, 3, 4) remain in cache; 0 was evicted
    assert det.score_event(_ecs_ev("bob", 4, event_id="bob-ev-4")).is_duplicate is True
    assert det.score_event(_ecs_ev("bob", 5, event_id="bob-ev-0")).is_duplicate is False


@pytest.mark.parametrize("policy", ["score_only", "drop"])
def test_out_of_order_timestamp_policies(policy: str) -> None:
    profile = ecs_auth_profile()
    det = StreamingDetector.from_cold_start(
        profile=profile, seq_len=4, warmup_events=8, hidden_dim=8, num_layers=1, out_of_order_policy=policy
    )
    for i in range(10):
        det.score_event(_ecs_ev("carol", i))

    last_ts_before = det._last_timestamp
    total_seen_before = det.feature_state.total_seen
    counter_before = det._event_counter
    params_before = [p.detach().clone() for p in det.model.parameters()]

    old_ts = datetime(2024, 6, 1, 9, 0, 0)  # earlier than event 9
    ooo = det.score_event(_ecs_ev("carol", 99, ts=old_ts, event_id="carol-ooo"))
    assert ooo.is_out_of_order is True
    assert ooo.event_index == -1
    assert ooo.model_updated is False
    assert det.out_of_order_events == 1
    assert det._last_timestamp == last_ts_before
    assert det.feature_state.total_seen == total_seen_before
    assert det._event_counter == counter_before
    for p0, p1 in zip(params_before, det.model.parameters()):
        assert torch.equal(p0, p1)


def test_record_feedback_reloads_evicted_user_from_store(tmp_path) -> None:
    profile = ecs_auth_profile()
    store = SQLiteStateStore(tmp_path / "fb.db")
    mgr = DetectorManager(
        max_active_users=1,
        detector_kwargs={"profile": profile, "seq_len": 4, "warmup_events": 8, "hidden_dim": 8, "num_layers": 1},
        state_store=store,
    )
    for i in range(10):
        mgr.score_event(_ecs_ev("u1", i))
    # Evict u1 by scoring u2
    mgr.score_event(_ecs_ev("u2", 0))
    assert "u1" not in mgr

    res = mgr.record_feedback("u1", 9, "false_positive")
    assert res["tag"] == "false_positive"
    assert "u1" in mgr

    # Feedback must be persisted in SQLite across restart
    store.close()
    store2 = SQLiteStateStore(tmp_path / "fb.db")
    det = StreamingDetector.from_state(store2.load("u1"))
    assert det._feedback_tags.get(9) == "false_positive"
    store2.close()


def test_phase0_dod_1000_users_restart_parity(tmp_path) -> None:
    """Phase 0 DoD: 1,000 synthetic users, no Parquet, LRU eviction + SQLite restart parity."""
    profile = ecs_auth_profile()
    db_path = tmp_path / "phase0_1k.db"
    store = SQLiteStateStore(db_path)
    kw = {
        "profile": profile,
        "seq_len": 4,
        "warmup_events": 6,
        "hidden_dim": 8,
        "num_layers": 1,
        "warmup_grad_steps": 1,
        "online_grad_steps": 0,
    }
    mgr = DetectorManager(max_active_users=100, detector_kwargs=kw, state_store=store)

    n_users = 1000
    events_per_user = 8
    for u_idx in range(n_users):
        for step in range(events_per_user):
            mgr.score_event(_ecs_ev(f"user_{u_idx:04d}", step))

    assert mgr.stats()["total_events"] == n_users * events_per_user
    assert mgr.stats()["evictions_lru"] > 0
    mgr.flush_all()
    assert len(store.list_users()) == n_users
    store.close()

    # Simulated process restart: fresh DetectorManager on same SQLite DB
    store2 = SQLiteStateStore(db_path)
    mgr2 = DetectorManager(max_active_users=100, detector_kwargs=kw, state_store=store2)
    for u_idx in (0, 499, 999):
        alert = mgr2.score_event(_ecs_ev(f"user_{u_idx:04d}", events_per_user))
        assert alert.event_index == events_per_user
        assert alert.phase == "MONITORING"
    store2.close()
