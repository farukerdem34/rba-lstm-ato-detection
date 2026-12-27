"""P0.3: multi-user DetectorManager (isolation, LRU, idle-TTL, concurrency, feedback)."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import torch

from core.presets import rba_dataset_profile
from core.siem import DetectorManager, EventRecord, StreamingDetector

PROFILE = rba_dataset_profile()
KW = {"seq_len": 4, "warmup_events": 8, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0}
T0 = datetime(2024, 1, 1, 8, 0, 0)


def _ev(uid: str, i: int, *, ts: datetime | None = None, country: str = "US") -> EventRecord:
    ts_val = ts or T0 + timedelta(hours=20 * i)
    return EventRecord.from_row(
        {
            "Login Timestamp": ts_val,
            "User ID": uid,
            "IP Address": f"10.{len(uid)}.0.{1 + i % 3}",
            "Country": country,
            "Region": "CA",
            "City": "San Francisco",
            "ASN": "7922",
            "User Agent String": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
            "Browser Name and Version": "Chrome 120",
            "OS Name and Version": "Windows 10",
            "Device Type": "desktop",
            "Login Successful": True,
        },
        PROFILE,
        entity_id=uid,
    )


def test_full_isolation_matches_standalone_detectors() -> None:
    users = [f"user{k}" for k in range(12)]
    counts = {u: 6 + 2 * k for k, u in enumerate(users)}  # different stream lengths per user
    stream = [_ev(u, i) for i in range(max(counts.values())) for u in users if i < counts[u]]
    mgr = DetectorManager(detector_kwargs=KW)
    alerts: dict[str, list] = {u: [] for u in users}
    for ev in stream:
        alerts[ev.entity_id].append(mgr.score_event(ev))

    for u in users:
        ref = StreamingDetector.from_cold_start(**KW)
        ref_alerts = [ref.score_event(_ev(u, i)) for i in range(counts[u])]
        got = alerts[u]
        assert [a.event_index for a in got] == list(range(counts[u]))
        assert [a.phase for a in got] == [a.phase for a in ref_alerts]
        det = mgr.get_detector(u)
        assert det is not None and det.feature_state.total_seen == counts[u]
        assert det.current_phase == ref.current_phase
        if det.is_initialized:
            for p1, p2 in zip(det.model.parameters(), ref.model.parameters()):
                assert torch.equal(p1, p2)
    s = mgr.stats()
    assert s["active_users"] == 12 and s["total_events"] == len(stream)
    assert s["warmup_users"] + s["monitoring_users"] == 12 and s["monitoring_users"] > 0


def test_lru_cap_and_on_evict_pairs() -> None:
    evicted: list[tuple[str, StreamingDetector]] = []
    mgr = DetectorManager(max_active_users=3, detector_kwargs=KW, on_evict=lambda u, d: evicted.append((u, d)))
    dets = {}
    for i, u in enumerate(["a", "b", "c"]):
        mgr.score_event(_ev(u, i))
        dets[u] = mgr.get_detector(u)
    mgr.score_event(_ev("a", 5))  # touch a -> b is now LRU
    for i, u in enumerate(["d", "e"]):
        mgr.score_event(_ev(u, 10 + i))
        dets[u] = mgr.get_detector(u)
        assert len(mgr) <= 3
    assert [u for u, _ in evicted] == ["b", "c"]
    assert all(d is dets[u] for u, d in evicted)
    assert {"a", "d", "e"} == {u for u in "abcde" if u in mgr}
    assert mgr.stats()["evictions_lru"] == 2


def test_prune_idle_uses_event_clock() -> None:
    evicted: list[str] = []
    mgr = DetectorManager(idle_ttl_sec=3600, detector_kwargs=KW, on_evict=lambda u, d: evicted.append(u))
    mgr.score_event(_ev("old", 0, ts=T0))
    mgr.score_event(_ev("fresh", 0, ts=T0 + timedelta(minutes=90)))
    assert mgr.prune_idle(now=T0 + timedelta(minutes=30)) == []
    assert mgr.prune_idle() == ["old"]  # default ref = newest event timestamp
    assert evicted == ["old"] and "fresh" in mgr and "old" not in mgr
    assert mgr.prune_idle(now=T0 + timedelta(hours=10)) == ["fresh"]
    assert mgr.stats()["evictions_ttl"] == 2
    assert DetectorManager(detector_kwargs=KW).prune_idle() == []


def test_concurrent_mixed_and_same_user_events() -> None:
    users = [f"u{k}" for k in range(6)]
    per_user = 15
    events = [_ev(u, i) for u in users for i in range(per_user)]
    mgr = DetectorManager(detector_kwargs=KW)
    with ThreadPoolExecutor(max_workers=8) as pool:
        alerts = list(pool.map(mgr.score_event, events))
    assert len(alerts) == len(events)
    assert mgr.stats()["total_events"] == len(events)
    for u in users:
        idx = sorted(a.event_index for a in alerts if a.event.entity_id == u)
        assert idx == list(range(per_user))  # no lost / duplicated per-user updates
        assert mgr.get_detector(u).feature_state.total_seen == per_user


def test_concurrent_with_eviction_pressure() -> None:
    evicted: list[str] = []
    mgr = DetectorManager(max_active_users=2, detector_kwargs=KW, on_evict=lambda u, d: evicted.append(u))
    events = [_ev(f"u{k % 5}", k) for k in range(60)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        alerts = list(pool.map(mgr.score_event, events))
    assert len(alerts) == 60 and mgr.stats()["total_events"] == 60
    assert len(mgr) <= 2 and len(evicted) == mgr.stats()["evictions_lru"]


def test_record_feedback_routing() -> None:
    mgr = DetectorManager(detector_kwargs=KW)
    for i in range(12):
        mgr.score_event(_ev("alice", i))
        mgr.score_event(_ev("bob", i))
    bob_before = mgr.get_detector("bob")._feedback_tags.copy()
    out = mgr.record_feedback("alice", 11, "false_positive")
    assert isinstance(out, dict)
    assert mgr.get_detector("alice")._feedback_tags.get(11) == "false_positive"
    assert mgr.get_detector("bob")._feedback_tags == bob_before
    try:
        mgr.record_feedback("nobody", 0, "false_positive")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown user")
    assert mgr.evict_user("alice") and not mgr.evict_user("alice")


def test_manager_import_leaks_no_heavy_modules() -> None:
    code = (
        "import sys\n"
        "from tests.test_detector_manager import _ev, KW\n"
        "from core.siem.manager import DetectorManager\n"
        "m = DetectorManager(detector_kwargs=KW)\n"
        "[m.score_event(_ev('x', i)) for i in range(12)]\n"
        "LEAKED_MODULES = [n for n in ('polars', 'pyarrow', 'pandas', 'kagglehub', 'sdv', 'streamlit') if n in sys.modules]\n"
        "assert LEAKED_MODULES == [], LEAKED_MODULES\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1]
    )
    assert res.returncode == 0, res.stderr


def test_record_feedback_evicted_user_loads_state_once(tmp_path: Path) -> None:
    from core.siem.state_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "mgr.db")
    mgr = DetectorManager(detector_kwargs=KW, state_store=store)
    for i in range(12):
        mgr.score_event(_ev("alice", i))
    assert mgr.evict_user("alice")

    load_calls = 0
    orig_load = store.load

    def _counting_load(uid: str) -> bytes | None:
        nonlocal load_calls
        load_calls += 1
        return orig_load(uid)

    store.load = _counting_load  # type: ignore[method-assign]
    out = mgr.record_feedback("alice", 11, "false_positive")
    assert out["tag"] == "false_positive"
    assert load_calls == 1
    store.close()


def test_acquire_entry_waits_and_discards_when_evicting_set_during_load(tmp_path: Path) -> None:
    import threading

    from core.siem.state_store import SQLiteStateStore

    store = SQLiteStateStore(tmp_path / "race.db")
    load_started = threading.Event()
    allow_load_finish = threading.Event()
    load_count = 0

    orig_load = store.load

    def _delayed_load(uid: str) -> bytes | None:
        nonlocal load_count
        load_count += 1
        if load_count == 1:
            load_started.set()
            allow_load_finish.wait(timeout=5.0)
        return orig_load(uid)

    store.load = _delayed_load  # type: ignore[method-assign]
    mgr = DetectorManager(detector_kwargs=KW, state_store=store)
    result: list = []
    t = threading.Thread(target=lambda: result.append(mgr._acquire_entry("alice")))
    t.start()
    assert load_started.wait(timeout=5.0)

    evict_barrier = threading.Event()
    with mgr._registry_lock:
        mgr._evicting["alice"] = evict_barrier
    allow_load_finish.set()
    # Thread should block on evict_barrier rather than inserting stale candidate.
    t.join(timeout=0.1)
    assert t.is_alive()
    with mgr._registry_lock:
        mgr._evicting.pop("alice", None)
    evict_barrier.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert load_count == 2
    assert len(result) == 1
    store.close()


def test_population_ip_asn_uses_none_check_not_truthiness() -> None:
    mgr = DetectorManager(detector_kwargs=KW, population_spray_threshold=2)
    for i in range(3):
        ev = EventRecord.from_row(
            {
                "Login Timestamp": T0 + timedelta(minutes=i),
                "User ID": f"u{i}",
                "IP Address": "",
                "ip": "198.51.100.99",
                "Country": "US",
                "Region": "CA",
                "City": "San Francisco",
                "ASN": 0,
                "asn": "7922",
                "User Agent String": "Mozilla/5.0 Chrome/120.0",
                "Browser Name and Version": "Chrome 120",
                "OS Name and Version": "Windows 10",
                "Device Type": "desktop",
                "Login Successful": False,
            },
            PROFILE,
            entity_id=f"u{i}",
        )
        alert = mgr.score_event(ev)
        assert "population_password_spray" not in alert.triggered_rules
