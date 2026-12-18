"""P0.4: pickle-free detector checkpoints, SQLiteStateStore and DetectorManager persistence."""

from __future__ import annotations

import io
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from core.features import CausalStreamState, FeatureEngine
from core.presets import rba_dataset_profile
from core.siem import (
    DetectorManager,
    EventRecord,
    SQLiteStateStore,
    StateStore,
    StreamingDetector,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = rba_dataset_profile()
KW = {"seq_len": 5, "warmup_events": 30, "hidden_dim": 8, "num_layers": 1}
T0 = datetime(2024, 3, 1, 8, 0, 0)


def _ev(uid: str, i: int) -> EventRecord:
    rng = np.random.default_rng(i)
    ts = T0 + timedelta(hours=float(6 * i + rng.integers(0, 5)))
    return EventRecord.from_row(
        {
            "Login Timestamp": ts,
            "User ID": uid,
            "IP Address": f"10.0.{i % 2}.{1 + i % 4}",
            "Country": "US",
            "Region": "CA",
            "City": "San Francisco" if i % 5 else "Oakland",
            "ASN": "7922",
            "User Agent String": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
            "Browser Name and Version": "Chrome 120",
            "OS Name and Version": "Windows 10",
            "Device Type": "desktop" if i % 6 else "mobile",
            "Login Successful": bool(i % 9),
        },
        PROFILE,
        entity_id=uid,
    )


def _sig(a) -> tuple:
    return (a.event_index, a.tier, a.phase, round(a.score, 10), round(a.percentile, 10), a.model_updated)


def _run_tail(det: StreamingDetector, events: list[EventRecord]) -> list[tuple]:
    torch.manual_seed(1234)  # dropout uses torch's process-global RNG -> align both runs
    return [_sig(det.score_event(e)) for e in events]


def test_feature_state_roundtrip() -> None:
    st = FeatureEngine(PROFILE, fail_window=3).create_stream_state()
    for i in range(20):
        ev = _ev("u", i)
        st.update_and_extract(ev.fields, timestamp=ev.timestamp)
    clone = CausalStreamState.from_state_dict(st.to_state_dict())
    for i in range(20, 30):
        ev = _ev("u", i)
        assert st.update_and_extract(ev.fields, timestamp=ev.timestamp) == clone.update_and_extract(
            ev.fields, timestamp=ev.timestamp
        )


def test_monitoring_restart_parity() -> None:
    events = [_ev("u", i) for i in range(50)]
    det = StreamingDetector.from_cold_start(**KW)
    for e in events[:40]:
        det.score_event(e)
    assert det.current_phase == "MONITORING"
    restored = StreamingDetector.from_state(det.save_state())
    assert restored.current_phase == "MONITORING" and restored.is_initialized
    assert _run_tail(restored, events[40:]) == _run_tail(det, events[40:])
    for p1, p2 in zip(det.model.parameters(), restored.model.parameters()):
        assert torch.equal(p1, p2)


def test_adam_momentum_is_restored() -> None:
    det = StreamingDetector.from_cold_start(**KW)
    for i in range(35):
        det.score_event(_ev("u", i))
    restored = StreamingDetector.from_state(det.save_state())
    s1, s2 = det.optimizer.state_dict()["state"], restored.optimizer.state_dict()["state"]
    assert s1 and s1.keys() == s2.keys()
    for k in s1:
        assert torch.equal(s1[k]["exp_avg"], s2[k]["exp_avg"])
        assert torch.equal(s1[k]["exp_avg_sq"], s2[k]["exp_avg_sq"])


def test_warmup_mid_restart_continues() -> None:
    events = [_ev("u", i) for i in range(30)]
    det = StreamingDetector.from_cold_start(**KW)
    for e in events[:10]:
        det.score_event(e)
    assert not det.is_initialized
    restored = StreamingDetector.from_state(det.save_state())
    assert not restored.is_initialized and len(restored._cold_buffer) == len(det._cold_buffer)
    tail = _run_tail(restored, events[10:])
    assert restored.is_initialized and restored.current_phase == "MONITORING"
    assert tail[0][0] == 10  # event_index continues, no rewind
    assert tail == _run_tail(det, events[10:])


def test_feedback_history_survives_restart() -> None:
    det = StreamingDetector.from_cold_start(**KW)
    for i in range(40):
        det.score_event(_ev("u", i))
    det.record_feedback(38, "false_positive")
    restored = StreamingDetector.from_state(det.save_state())
    assert restored._feedback_tags == {38: "false_positive"}
    restored.record_feedback(39, "false_positive")


def test_invalid_payloads_raise_value_error() -> None:
    with pytest.raises(ValueError):
        StreamingDetector.from_state(b"not a checkpoint")
    buf = io.BytesIO()
    torch.save({"schema_version": 999, "state_json": "{}", "tensors": {}}, buf)
    with pytest.raises(ValueError, match="schema_version"):
        StreamingDetector.from_state(buf.getvalue())


def test_codebase_has_no_unsafe_deserialisation() -> None:
    bad = re.compile(r"weights_only\s*=\s*False|pickle\.loads?\(|import pickle")
    hits = [
        str(p) for d in ("core", "cli", "app") for p in (ROOT / d).rglob("*.py") if bad.search(p.read_text("utf-8"))
    ]
    assert hits == []


def test_sqlite_store_basics(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "s.db")
    assert isinstance(store, StateStore)
    assert store.load("a") is None
    store.save("a", b"1")
    store.save("a", b"2")  # upsert
    store.save("b", b"3")
    assert store.load("a") == b"2" and store.list_users() == ["a", "b"]
    assert store.delete("a") and not store.delete("a")
    mode = sqlite3.connect(tmp_path / "s.db").execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    store.close()
    reopened = SQLiteStateStore(tmp_path / "s.db")
    assert reopened.load("b") == b"3"
    reopened.close()


def test_lru_evict_then_reload_from_store(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "s.db")
    mgr = DetectorManager(max_active_users=2, detector_kwargs=KW, state_store=store)
    for i in range(35):
        mgr.score_event(_ev("u1", i))
    assert mgr.get_detector("u1").current_phase == "MONITORING"
    mgr.score_event(_ev("u2", 0))
    mgr.score_event(_ev("u3", 0))  # evicts u1 -> saved
    assert "u1" not in mgr and store.load("u1") is not None
    alert = mgr.score_event(_ev("u1", 35))
    assert alert.phase == "MONITORING" and alert.event_index == 35
    store.close()


def test_manager_restart_parity_and_flush_all(tmp_path) -> None:
    events = [_ev("u", i) for i in range(50)]
    store = SQLiteStateStore(tmp_path / "s.db")
    mgr = DetectorManager(detector_kwargs=KW, state_store=store)
    ref = StreamingDetector.from_cold_start(**KW)
    for e in events[:40]:
        mgr.score_event(e)
        ref.score_event(e)
    mgr.score_event(_ev("other", 0))
    assert mgr.flush_all() == 2 and sorted(store.list_users()) == ["other", "u"]
    store.close()

    store2 = SQLiteStateStore(tmp_path / "s.db")  # simulated process restart
    mgr2 = DetectorManager(detector_kwargs=KW, state_store=store2)
    torch.manual_seed(1234)
    got = [_sig(mgr2.score_event(e)) for e in events[40:]]
    assert got == _run_tail(ref, events[40:])
    store2.close()


def test_concurrent_evict_reload_no_stale_state(tmp_path) -> None:
    store = SQLiteStateStore(tmp_path / "s.db")
    mgr = DetectorManager(max_active_users=2, detector_kwargs=dict(KW, warmup_events=6), state_store=store)
    users = [f"u{k}" for k in range(5)]
    per_user = 12
    # Each user's events are submitted in order but interleaved with others -> constant evict/reload churn.
    events = [_ev(u, i) for i in range(per_user) for u in users]
    with ThreadPoolExecutor(max_workers=6) as pool:
        alerts = list(pool.map(mgr.score_event, events))
    assert mgr.stats()["total_events"] == len(events)
    for u in users:
        idx = sorted(a.event_index for a in alerts if a.event.entity_id == u)
        assert idx == list(range(per_user)), (u, idx)  # stale reload would duplicate / skip indices
    mgr.flush_all()
    for u in users:
        det = StreamingDetector.from_state(store.load(u))
        assert det.feature_state.total_seen == per_user
    store.close()


def test_persistence_leaks_no_heavy_modules(tmp_path) -> None:
    code = (
        "import sys\n"
        "from tests.test_state_store import _ev, KW\n"
        "from core.siem import DetectorManager, SQLiteStateStore\n"
        f"s = SQLiteStateStore({str(tmp_path / 'x.db')!r})\n"
        "m = DetectorManager(max_active_users=1, detector_kwargs=KW, state_store=s)\n"
        "[m.score_event(_ev(u, i)) for i in range(8) for u in ('a', 'b')]\n"
        "m.flush_all()\n"
        "LEAKED_MODULES = [n for n in ('polars', 'pyarrow', 'pandas', 'kagglehub', 'sdv', 'streamlit') if n in sys.modules]\n"
        "assert LEAKED_MODULES == [], LEAKED_MODULES\n"
    )
    res = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
