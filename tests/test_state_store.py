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


def test_sqlite_store_schema_mismatch_does_not_mutate_journal_mode(tmp_path) -> None:
    db_path = tmp_path / "bad_ver.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
    conn.execute("INSERT INTO schema_version (version) VALUES (999)")
    conn.commit()
    conn.close()

    with pytest.raises(ValueError, match="schema_version 999"):
        SQLiteStateStore(db_path)

    check = sqlite3.connect(db_path)
    mode = check.execute("PRAGMA journal_mode").fetchone()[0]
    check.close()
    assert mode.lower() == "delete"


def test_sqlite_store_concurrent_init_single_schema_row_and_prune(tmp_path) -> None:
    import time

    db_path = tmp_path / "concurrent_init.db"

    def _open_and_close(_: int) -> None:
        with SQLiteStateStore(db_path) as st:
            assert isinstance(st, StateStore)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_open_and_close, range(16)))

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT id, version FROM schema_version").fetchall()
        assert rows == [(1, 1)]
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO schema_version (id, version) VALUES (2, 1)")
        idx = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_detector_state_updated_at'"
        ).fetchone()
        assert idx is not None

    with SQLiteStateStore(db_path) as store:
        store.save("old_user", b"old")
        cutoff = time.time() + 0.01
        time.sleep(0.02)
        store.save("new_user", b"new")
        assert store.prune_older_than(cutoff) == 1
        assert store.list_users() == ["new_user"]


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
        assert det._event_counter == per_user
        assert 0 < det.feature_state.total_seen <= per_user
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


def test_compact_window_reconstruction_and_boundary_parity() -> None:
    det = StreamingDetector.from_cold_start(seq_len=5, warmup_events=15, hidden_dim=8, num_layers=1, max_event_history=64)
    for i in range(90):
        det.score_event(_ev("u", i))
    assert len(det._event_records) == 64

    reloaded = StreamingDetector.from_state(det.save_state())
    assert list(reloaded._event_record_order) == list(det._event_record_order)
    assert len(reloaded._replay_windows) == len(det._replay_windows)
    for w1, w2 in zip(det._replay_windows, reloaded._replay_windows):
        assert w1[0] == w2[0] and w1[3] == w2[3]
        assert np.array_equal(w1[1], w2[1]) and np.array_equal(w1[2], w2[2])
    for idx in det._event_record_order:
        orig_rec = det._event_records[idx]
        rel_rec = reloaded._event_records[idx]
        assert np.array_equal(orig_rec["num_seq"], rel_rec["num_seq"])
        assert np.array_equal(orig_rec["cat_seq"], rel_rec["cat_seq"])
        assert np.array_equal(orig_rec["scaled_num"], rel_rec["scaled_num"])
        assert np.array_equal(orig_rec["cat_vec"], rel_rec["cat_vec"])
        assert orig_rec["window_ids"] == rel_rec["window_ids"]
        assert orig_rec["tier"] == rel_rec["tier"]
        assert orig_rec["trained_as_normal"] == rel_rec["trained_as_normal"]

    # Boundary (earliest retained) and latest feedback parity
    early_idx = det._event_record_order[0]
    latest_idx = det._event_counter - 1
    assert reloaded._event_records[latest_idx]["event_fields"] is not None
    assert det.record_feedback(early_idx, "false_positive")["action"] == reloaded.record_feedback(
        early_idx, "false_positive"
    )["action"]
    reloaded._last_baseline_fields = None
    res_latest = reloaded.record_feedback(latest_idx, "false_positive")
    assert res_latest["action"] == "trained_fp_as_normal"
    assert reloaded._last_baseline_fields is not None


def test_hot_user_payload_size_and_cp_probation_rollback() -> None:
    from core.siem._state_codec import save_detector_state

    det = StreamingDetector.from_cold_start(
        seq_len=8, warmup_events=15, hidden_dim=16, num_layers=1, max_event_history=2000
    )
    for i in range(2000):
        det.score_event(_ev("hot", i))

    det._change_point.in_probation = True
    det._change_point.probation_remaining = 5
    det._cp_snapshot_bytes = save_detector_state(det, include_history=False)

    payload = det.save_state()
    assert len(payload) < 550_000, f"Expected compact hot-user payload < 550 KB, got {len(payload)} bytes"

    reloaded = StreamingDetector.from_state(payload)
    assert reloaded._change_point.in_probation is True
    assert reloaded._cp_snapshot_bytes is not None
    reloaded._restore_cp_snapshot()
    assert reloaded._change_point.in_probation is False
    assert reloaded._cp_snapshot_bytes is None


def test_legacy_v1_state_payload_backward_compatibility() -> None:
    import base64
    import json
    import zlib

    from core.siem._state_codec import _ZLIB_MAGIC

    det = StreamingDetector.from_cold_start(**KW)
    for i in range(36):
        det.score_event(_ev("legacy", i))

    # Build a legacy v1 payload (uncompressed list-of-tensors + record_num/record_cat + cp_snapshot_b64)
    raw_bytes = det.save_state()
    if raw_bytes.startswith(_ZLIB_MAGIC):
        raw_bytes = zlib.decompress(raw_bytes[len(_ZLIB_MAGIC) :])
    raw_env = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    state = json.loads(raw_env["state_json"])
    records = [det._event_records[i] for i in det._event_record_order if i in det._event_records]

    def t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).clone()

    cp_bytes = b"legacy-cp-snapshot"
    state["cp_snapshot_b64"] = base64.b64encode(cp_bytes).decode("ascii")
    state["change_point"]["in_probation"] = True
    state["change_point"]["probation_remaining"] = 3
    state.pop("extra_wids", None)
    state["records_meta"] = [
        [
            r["event_index"],
            list(r["window_ids"]),
            r["tier"],
            bool(r["trained_as_normal"]),
            bool(r.get("popped_from_window", False)),
            None,
        ]
        for r in records
    ]
    legacy_tensors = {
        "window_num": [t(x) for x in det._window_num],
        "window_cat": [t(x) for x in det._window_cat],
        "replay_num": [t(w[1]) for w in det._replay_windows],
        "replay_cat": [t(w[2]) for w in det._replay_windows],
        "attack_num": [t(w[1]) for w in det._attack_windows],
        "attack_cat": [t(w[2]) for w in det._attack_windows],
        "anchor_num": [t(w[1]) for w in det._anchor_windows],
        "anchor_cat": [t(w[2]) for w in det._anchor_windows],
        "slow_weights": (
            None
            if det._slow_weights is None
            else {k: v.detach().cpu().clone() for k, v in det._slow_weights.items()}
        ),
        "res_buffer": [t(x) for x in det._res_buffer],
        "calibrated_mse": t(det._calibrated_mse_errors),
        "calibrated_maha": t(det._calibrated_maha_errors),
        "maha_mu": None if det._maha_mu is None else t(det._maha_mu),
        "maha_precision": None if det._maha_precision is None else t(det._maha_precision),
        "cold_raw": [t(raw) for _, raw, _ in det._cold_buffer],
        "record_num": [t(r["num_seq"]) for r in records],
        "record_cat": [t(r["cat_seq"]) for r in records],
        "record_scaled_num": [t(r["scaled_num"]) for r in records],
        "record_cat_vec": [t(r["cat_vec"]) for r in records],
        "model": det.model.state_dict(),
        "optimizer": det.optimizer.state_dict(),
    }
    buf = io.BytesIO()
    torch.save(
        {"schema_version": 1, "state_json": json.dumps(state), "tensors": legacy_tensors},
        buf,
        _use_new_zipfile_serialization=True,
    )
    reloaded = StreamingDetector.from_state(buf.getvalue())
    assert reloaded._event_counter == det._event_counter
    assert reloaded._cp_snapshot_bytes == cp_bytes
    assert reloaded._change_point.in_probation is True
    assert list(reloaded._event_record_order) == list(det._event_record_order)
    assert len(reloaded._replay_windows) == len(det._replay_windows)
    for w1, w2 in zip(det._replay_windows, reloaded._replay_windows):
        assert w1[0] == w2[0] and w1[3] == w2[3]
        assert np.array_equal(w1[1], w2[1]) and np.array_equal(w1[2], w2[2])
    assert len(reloaded._anchor_windows) == len(det._anchor_windows)
    for w1, w2 in zip(det._anchor_windows, reloaded._anchor_windows):
        assert w1[0] == w2[0] and w1[3] == w2[3]
        assert np.array_equal(w1[1], w2[1]) and np.array_equal(w1[2], w2[2])
    for idx in det._event_record_order:
        assert np.array_equal(det._event_records[idx]["num_seq"], reloaded._event_records[idx]["num_seq"])
        assert np.array_equal(det._event_records[idx]["cat_seq"], reloaded._event_records[idx]["cat_seq"])


def test_state_codec_rejects_zip_bomb_and_truncated_rbz1() -> None:
    import zlib

    from core.siem._state_codec import _ZLIB_MAGIC, _reconstruct_window, load_detector_state

    # Zip-bomb: 2 MiB of zeros compresses to ~2 KiB, far exceeding a 64 KiB cap.
    bomb = _ZLIB_MAGIC + zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
    with pytest.raises(ValueError, match="maximum allowed size"):
        load_detector_state(StreamingDetector, bomb, max_decompressed_bytes=64 * 1024)

    # Truncated zlib stream
    full = zlib.compress(b"x" * 1000, level=1)
    truncated = _ZLIB_MAGIC + full[:-4]
    with pytest.raises(ValueError, match="Truncated zlib"):
        load_detector_state(StreamingDetector, truncated, max_decompressed_bytes=64 * 1024)

    # Oversized uncompressed payload
    with pytest.raises(ValueError, match="maximum allowed size"):
        load_detector_state(StreamingDetector, b"A" * 2048, max_decompressed_bytes=1024)

    # Empty window_ids raises ValueError instead of IndexError
    with pytest.raises(ValueError, match="empty window_ids"):
        _reconstruct_window([], {}, {}, 4)


def test_state_codec_filters_unexpected_config_keys() -> None:
    import io
    import json
    import zlib

    from core.siem._state_codec import _ZLIB_MAGIC, load_detector_state

    det = StreamingDetector.from_cold_start(
        profile=rba_dataset_profile(), seq_len=4, warmup_events=6, hidden_dim=8, num_layers=1
    )
    det.score_event(_ev("cfg", 0))
    raw = det.save_state()
    if raw.startswith(_ZLIB_MAGIC):
        raw = zlib.decompress(raw[len(_ZLIB_MAGIC) :])
    env = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    state = json.loads(env["state_json"])
    state["config"]["unexpected_injected_key"] = "boom"
    env["state_json"] = json.dumps(state)
    buf = io.BytesIO()
    torch.save(env, buf, _use_new_zipfile_serialization=True)
    restored = load_detector_state(StreamingDetector, _ZLIB_MAGIC + zlib.compress(buf.getvalue()))
    assert restored._event_counter == 1
    assert not hasattr(restored, "unexpected_injected_key")


def test_sqlite_state_store_permissions_and_payload_cap(tmp_path: Path) -> None:
    import stat

    db_path = tmp_path / "priv.db"
    with SQLiteStateStore(db_path, max_payload_bytes=128) as store:
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        store.save("alice", b"x" * 64)
        with pytest.raises(ValueError, match="max_payload_bytes"):
            store.save("alice", b"x" * 256)
        with pytest.raises(ValueError, match="max_payload_bytes"):
            store.save_many([("bob", b"y" * 256)])
