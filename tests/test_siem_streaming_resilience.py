"""Regression & resilience tests for GitHub Issue #51: SIEM streaming hardening."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from core.presets import rba_dataset_profile
from core.siem._state_codec import save_detector_state
from core.siem.config import ElasticConfig, StateConfig, WorkerConfig
from core.siem.detector import StreamingDetector
from core.siem.dlq import ElasticsearchDeadLetterQueue
from core.siem.drift import PopulationSketchTracker, _CountMinSketch
from core.siem.live_session import LiveElasticSession
from core.siem.manager import DetectorManager
from core.siem.schema import EventRecord
from core.siem.state_store import SQLiteStateStore
from core.siem.worker import SIEMWorker

PROFILE = rba_dataset_profile()
KW = {"seq_len": 4, "warmup_events": 8, "hidden_dim": 8, "num_layers": 1, "dropout": 0.0}
T0 = datetime(2025, 1, 1, 8, 0, 0, tzinfo=UTC)


def _ev(
    uid: str,
    idx: int,
    *,
    ts: datetime | None = None,
    ip: str | None = None,
    login_ok: bool = True,
) -> EventRecord:
    ts_val = ts or (T0 + timedelta(minutes=idx * 10))
    return EventRecord.from_row(
        {
            "Login Timestamp": ts_val.replace(tzinfo=None),
            "User ID": uid,
            "IP Address": ip or f"10.0.0.{1 + (idx % 3)}",
            "Country": "US",
            "Region": "CA",
            "City": "San Francisco",
            "ASN": "7922",
            "User Agent String": "Mozilla/5.0 Chrome/120.0",
            "Browser Name and Version": "Chrome 120",
            "OS Name and Version": "Windows 10",
            "Device Type": "desktop",
            "Login Successful": login_ok,
        },
        PROFILE,
        entity_id=uid,
    )


def test_worker_sink_flush_failure_retries_without_silent_drops(tmp_path: Path) -> None:
    events = [_ev("alice", i) for i in range(4)]
    call_log: list[str] = []

    class _ReplaySource:
        def __init__(self) -> None:
            self.committed = False
            self.delivered = False

        def poll_batch(self) -> list[EventRecord]:
            if self.committed or self.delivered:
                return []
            self.delivered = True
            return list(events)

        def commit_cursor(self) -> None:
            call_log.append("commit_cursor")
            self.committed = True

    class _FlakySink:
        def __init__(self) -> None:
            self.buffer: list[Any] = []
            self.flushed: list[Any] = []
            self.fail_once = True

        def emit(self, alert: Any) -> None:
            self.buffer.append(alert)

        def flush(self) -> None:
            call_log.append("sink_flush")
            if self.fail_once:
                self.fail_once = False
                self.buffer.clear()
                raise RuntimeError("transient sink outage")
            self.flushed.extend(self.buffer)
            self.buffer.clear()

    class _SpyStore(SQLiteStateStore):
        def save(self, user_id: str, payload: bytes) -> None:
            call_log.append(f"state_save:{user_id}")
            super().save(user_id, payload)

    src = _ReplaySource()
    sink = _FlakySink()
    store = _SpyStore(tmp_path / "worker.db")
    cfg = WorkerConfig(
        state=StateConfig(db_path=str(tmp_path / "worker.db")),
        elastic=ElasticConfig(batch_size=10),
    )
    worker = SIEMWorker(cfg, source=src, sink=sink, state_store=store)
    try:
        with pytest.raises(RuntimeError, match="transient sink outage"):
            worker.run_once()
        # Neither state nor cursor should have been committed on sink flush failure.
        assert not src.committed
        assert "commit_cursor" not in call_log
        assert "state_save:alice" not in call_log

        # Second run retries pending alerts, flushes state BEFORE committing cursor.
        res = worker.run_once()
        assert src.committed
        assert len(sink.flushed) == 4
        assert {a.event.event_id for a in sink.flushed} == {e.event_id for e in events}
        assert res["emitted"] == 4
        state_idx = call_log.index("state_save:alice")
        cursor_idx = call_log.index("commit_cursor")
        assert state_idx < cursor_idx
    finally:
        worker.shutdown()
        store.close()


def test_population_sketch_persists_across_manager_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "pop.db"
    store1 = SQLiteStateStore(db_path)
    mgr1 = DetectorManager(
        detector_kwargs=KW,
        state_store=store1,
        population_spray_threshold=3,
    )
    for i in range(3):
        mgr1.score_event(_ev(f"u{i}", i, ip="203.0.113.55", login_ok=False))
    mgr1.flush_all()
    store1.close()

    store2 = SQLiteStateStore(db_path)
    mgr2 = DetectorManager(
        detector_kwargs=KW,
        state_store=store2,
        population_spray_threshold=3,
    )
    try:
        assert mgr2.population_tracker is not None
        stats = mgr2.population_tracker.query_ip(
            "203.0.113.55",
            timestamp_sec=(T0 + timedelta(minutes=30)).timestamp(),
        )
        assert stats["distinct_failed_users"] == 3
    finally:
        store2.close()


def test_evict_gen_bounded_under_high_user_churn() -> None:
    mgr = DetectorManager(max_active_users=4, detector_kwargs=KW, max_evict_gen=32)
    for i in range(200):
        mgr.score_event(_ev(f"churn_u{i}", i))
    assert len(mgr) <= 4
    assert len(mgr._evict_gen) <= 32
    assert mgr.stats()["evictions_lru"] == 196


def test_count_min_sketch_and_population_tracker_roundtrip() -> None:
    cms = _CountMinSketch(depth=4, width=64, decay_interval=10)
    for _ in range(9):
        cms.add("hot_ip", 1)
    assert cms.query("hot_ip") == 9
    cms.add("hot_ip", 1)
    assert cms.query("hot_ip") == 5
    cms2 = _CountMinSketch.from_dict(cms.to_dict())
    assert cms2.query("hot_ip") == 5

    tracker = PopulationSketchTracker(cms_width=64, decay_interval=10)
    ts = T0.timestamp()
    tracker.update(ip="198.51.100.7", asn="64500", user_id="u1", failed=True, timestamp_sec=ts)
    restored = PopulationSketchTracker.from_dict(tracker.to_dict())
    assert restored.query_ip("198.51.100.7", timestamp_sec=ts)["distinct_failed_users"] == 1
    assert restored.query_asn("64500", timestamp_sec=ts)["distinct_users"] == 1


def test_concurrent_stress_score_config_feedback_prune(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "stress.db")
    mgr = DetectorManager(
        max_active_users=4,
        idle_ttl_sec=600.0,
        detector_kwargs=KW,
        state_store=store,
    )
    errors: list[BaseException] = []
    stop = threading.Event()

    def _scorer() -> None:
        try:
            for i in range(40):
                mgr.score_event(_ev(f"u{i % 6}", i))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _reconfig() -> None:
        try:
            for k in range(15):
                mgr.configure_all(sigma=3.0 + (k % 3) * 0.5)
                time.sleep(0.001)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _feedback() -> None:
        try:
            for i in range(25):
                try:
                    mgr.record_feedback(f"u{i % 6}", 0, "default")
                except KeyError:
                    pass
                time.sleep(0.001)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _pruner() -> None:
        try:
            while not stop.is_set():
                mgr.prune_idle(now=(T0 + timedelta(minutes=200)).replace(tzinfo=None))
                time.sleep(0.002)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_scorer),
        threading.Thread(target=_scorer),
        threading.Thread(target=_reconfig),
        threading.Thread(target=_feedback),
        threading.Thread(target=_pruner),
    ]
    for t in threads:
        t.start()
    for t in threads[:4]:
        t.join(timeout=20.0)
    stop.set()
    threads[4].join(timeout=5.0)
    store.close()
    assert errors == [], f"Unexpected concurrency errors: {errors!r}"


def test_restore_cp_snapshot_restores_mahalanobis_and_regularization() -> None:
    det = StreamingDetector.from_cold_start(
        seq_len=4, warmup_events=12, hidden_dim=8, num_layers=1, dropout=0.0
    )
    for i in range(24):
        det.score_event(_ev("cp_user", i))
    det._update_mahalanobis_stats()
    assert det.has_mahalanobis_stats
    assert det._slow_weights is not None

    snap_mu = det._maha_mu.copy()
    snap_prec = det._maha_precision.copy()
    snap_cal_mse = det._calibrated_mse_errors.copy()
    snap_cal_maha = det._calibrated_maha_errors.copy()
    snap_slow = {k: v.detach().clone() for k, v in det._slow_weights.items()}
    snap_ewma = det._drift_ewma
    snap_win_ids = list(det._window_ids)
    snap_total_seen = det.feature_state.total_seen

    det._cp_snapshot_bytes = save_detector_state(det, include_history=False)
    det._change_point.in_probation = True
    det._change_point.probation_remaining = 5
    det._in_drift_recovery = 5

    # Mutate all tracked state after snapshot
    det._maha_mu = np.zeros_like(snap_mu)
    det._maha_precision = np.eye(snap_prec.shape[0])
    det._calibrated_mse_errors = np.array([999.0])
    det._calibrated_maha_errors = np.array([999.0])
    for v in det._slow_weights.values():
        v.zero_()
    det._drift_ewma = 999.0
    det.score_event(_ev("cp_user", 24))
    assert det.feature_state.total_seen != snap_total_seen

    det._restore_cp_snapshot()
    assert np.allclose(det._maha_mu, snap_mu)
    assert np.allclose(det._maha_precision, snap_prec)
    assert np.allclose(det._calibrated_mse_errors, snap_cal_mse)
    assert np.allclose(det._calibrated_maha_errors, snap_cal_maha)
    for k, v in snap_slow.items():
        assert torch.allclose(det._slow_weights[k], v)
    assert det._drift_ewma == snap_ewma
    assert list(det._window_ids) == snap_win_ids
    assert det.feature_state.total_seen == snap_total_seen
    assert det._in_drift_recovery == 0
    assert det._cp_snapshot_bytes is None


def test_worker_shutdown_idempotent_and_logs_errors(tmp_path: Path, caplog) -> None:
    close_calls = 0

    class _ExplodingStore(SQLiteStateStore):
        def save(self, user_id: str, payload: bytes) -> None:
            raise RuntimeError("flush boom")

        def save_many(self, items) -> int:
            raise RuntimeError("flush boom")

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            super().close()

    store = _ExplodingStore(tmp_path / "sd.db")
    cfg = WorkerConfig(state=StateConfig(db_path=str(tmp_path / "sd.db")))
    worker = SIEMWorker(
        cfg,
        source=type("S", (), {"poll_batch": lambda self: []})(),
        sink=type("K", (), {"emit": lambda self, a: None, "flush": lambda self: None})(),
        state_store=store,
    )
    worker._owns_store = True
    worker.manager.score_event(_ev("u1", 0))

    with caplog.at_level(logging.ERROR):
        worker.shutdown()
        worker.shutdown()  # second call must be a no-op

    assert close_calls == 1
    assert "failed to flush detector state" in caplog.text


def test_live_session_init_failure_closes_client(tmp_path: Path) -> None:
    closed = False

    class _FakeClient:
        def close(self) -> None:
            nonlocal closed
            closed = True

    class _FailEnsureSink:
        def __init__(self, **kwargs) -> None:
            pass

        def ensure_ilm_policy(self) -> None:
            raise RuntimeError("template fail")

        def close(self) -> None:
            pass

    cfg = WorkerConfig(state=StateConfig(db_path=str(tmp_path / "init_fail.db")))
    import core.siem.live_session as ls_mod

    orig_build = ls_mod.build_elasticsearch_client
    orig_sink = ls_mod.ElasticsearchAlertSink
    try:
        ls_mod.build_elasticsearch_client = lambda _cfg: _FakeClient()
        ls_mod.ElasticsearchAlertSink = _FailEnsureSink
        with pytest.raises(RuntimeError, match="template fail"):
            LiveElasticSession(cfg, ensure_template=True)
        assert closed is True
    finally:
        ls_mod.build_elasticsearch_client = orig_build
        ls_mod.ElasticsearchAlertSink = orig_sink


def test_elasticsearch_dlq_bulk_batching_fallback_and_metric(tmp_path: Path) -> None:
    fallback_file = tmp_path / "dlq_fallback.jsonl"
    bulk_calls: list[list[dict[str, Any]]] = []

    class _FlakyBulkES:
        def bulk(self, *, operations: list[dict[str, Any]]) -> dict[str, Any]:
            bulk_calls.append(operations)
            return {
                "errors": True,
                "items": [
                    {"index": {"status": 201}},
                    {"index": {"status": 400, "error": {"type": "mapper_parsing_exception"}}},
                ],
            }

    dlq = ElasticsearchDeadLetterQueue(
        index="rba-lstm-dlq",
        client=_FlakyBulkES(),
        batch_size=2,
        fallback_path=fallback_file,
    )
    dlq.write({"stage": "source_parse", "error": "bad1", "raw_payload": {"a": 1}})
    assert len(bulk_calls) == 0  # buffered
    dlq.write({"stage": "source_parse", "error": "bad2", "raw_payload": {"a": 2}})
    assert len(bulk_calls) == 1
    assert dlq.written_count == 1
    assert dlq.errors_total == 1
    assert dlq.fallback_written_count == 1

    lines = fallback_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["error"] == "bad2"

    cfg = WorkerConfig(state=StateConfig(db_path=str(tmp_path / "m.db")))
    worker = SIEMWorker(
        cfg,
        source=type("S", (), {"poll_batch": lambda self: []})(),
        sink=type("K", (), {"emit": lambda self, a: None, "flush": lambda self: None})(),
        dlq=dlq,
    )
    try:
        assert worker.health_snapshot()["dlq_errors_total"] == 1
        assert "rba_lstm_dlq_errors_total 1" in worker.render_prometheus_metrics()
    finally:
        worker.shutdown()
        dlq.close()
