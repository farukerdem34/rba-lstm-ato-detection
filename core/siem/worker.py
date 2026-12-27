"""Long-running SIEMWorker orchestrating EventSource -> DetectorManager -> AlertSink (P1.3)."""

from __future__ import annotations  # noqa: I001

import logging
import threading
import time
from datetime import UTC, datetime
from typing import Any

from core.presets import ecs_auth_profile
from core.schema import DatasetProfile
from core.siem.config import WorkerConfig
from core.siem.dlq import DeadLetterQueue, build_dlq
from core.siem.manager import DetectorManager
from core.siem.state_store import SQLiteStateStore
import contextlib

logger = logging.getLogger(__name__)


class _CountingDLQProxy:
    def __init__(self, worker: SIEMWorker) -> None:
        self._worker = worker

    def write(self, record: dict[str, Any]) -> None:
        self._worker.record_dlq(record)

    def close(self) -> None:
        pass


class SIEMWorker:
    """Sidecar worker loop with thread-safe Prometheus metrics and graceful shutdown."""

    def __init__(
        self,
        config: WorkerConfig,
        *,
        source: Any | None = None,
        sink: Any | None = None,
        state_store: SQLiteStateStore | None = None,
        profile: DatasetProfile | None = None,
        dlq: DeadLetterQueue | None = None,
    ) -> None:
        self.config = config
        self.profile = profile or ecs_auth_profile()
        self._owns_store = state_store is None
        self.state_store = state_store or SQLiteStateStore(config.state.db_path)

        if dlq is not None:
            self.dlq: DeadLetterQueue | None = dlq
            self._owns_dlq = False
        else:
            self.dlq = build_dlq(config.dlq, config.elastic)
            self._owns_dlq = self.dlq is not None
        dlq_proxy = _CountingDLQProxy(self) if self.dlq is not None else None

        det_cfg = config.detector
        self.manager = DetectorManager(
            max_active_users=config.state.max_active_users,
            idle_ttl_sec=config.state.idle_ttl_sec,
            detector_kwargs={
                "profile": self.profile,
                "seq_len": det_cfg.seq_len,
                "warmup_events": det_cfg.warmup_events,
                "hidden_dim": det_cfg.hidden_dim,
                "num_layers": det_cfg.num_layers,
                "rnn_type": det_cfg.rnn_type,
                "sigma": det_cfg.sigma,
                "scoring_mode": det_cfg.scoring_mode,
                "enable_rule_escalation": det_cfg.enable_rule_escalation,
                "adaptive_threshold": det_cfg.adaptive_threshold,
                "dedup_cache_size": det_cfg.dedup_cache_size,
                "out_of_order_policy": det_cfg.out_of_order_policy,
                "decay_half_life_sec": det_cfg.decay_half_life_sec,
                "enable_change_point": det_cfg.enable_change_point,
                "enable_persistence_tracker": det_cfg.enable_persistence_tracker,
                "enable_outlier_derating": det_cfg.enable_outlier_derating,
                "enable_progressive_cold_start": det_cfg.enable_progressive_cold_start,
            },
            state_store=self.state_store,
            enable_population_sketch=det_cfg.enable_population_sketch,
            population_spray_threshold=det_cfg.population_spray_threshold,
        )

        self._cursor_store: Any | None = None
        if source is not None:
            self.source = source
            self._owns_source = False
        else:
            from core.siem.elastic_source import (
                ElasticsearchEventSource,
                SQLiteCursorStore,
            )

            cursor_store = SQLiteCursorStore(config.state.db_path)
            self._cursor_store = cursor_store
            self.source = ElasticsearchEventSource(
                index=config.elastic.source_index,
                es_url=config.elastic.url,
                api_key=config.elastic.api_key,
                username=config.elastic.username,
                password=config.elastic.password,
                verify_certs=config.elastic.verify_certs,
                ca_certs=config.elastic.ca_certs,
                client_cert=config.elastic.client_cert,
                client_key=config.elastic.client_key,
                ssl_assert_fingerprint=config.elastic.ssl_assert_fingerprint,
                batch_size=config.elastic.batch_size,
                pit_keep_alive=config.elastic.pit_keep_alive,
                cursor_store=cursor_store,
                auto_commit=False,
                dlq=dlq_proxy,
            )
            self._owns_source = True

        if sink is not None:
            self.sink = sink
            self._owns_sink = False
        else:
            from core.siem.elastic_sink import ElasticsearchAlertSink

            self.sink = ElasticsearchAlertSink(
                index=config.elastic.alert_index,
                es_url=config.elastic.url,
                api_key=config.elastic.api_key,
                username=config.elastic.username,
                password=config.elastic.password,
                verify_certs=config.elastic.verify_certs,
                ca_certs=config.elastic.ca_certs,
                client_cert=config.elastic.client_cert,
                client_key=config.elastic.client_key,
                ssl_assert_fingerprint=config.elastic.ssl_assert_fingerprint,
                profile=self.profile,
                min_tier=config.elastic.min_alert_tier,
                batch_size=config.elastic.batch_size,
                on_permanent_failure=self._handle_permanent_sink_failure if self.dlq is not None else None,
            )
            self._owns_sink = True

        self._metrics_lock = threading.Lock()
        self.running: bool = False
        self.last_poll_at: str | None = None
        self.events_processed: int = 0
        self.duplicates_skipped: int = 0
        self.alerts_emitted: int = 0
        self.feedback_total: int = 0
        self.poll_errors: int = 0
        self.consecutive_poll_errors: int = 0
        self.dlq_written_total: int = 0
        self.last_poll_duration_seconds: float = 0.0
        self.last_flush_duration_seconds: float = 0.0
        self._dirty_users: set[str] = set()

    def record_dlq(self, record: dict[str, Any]) -> None:
        if self.dlq is None:
            return
        try:
            self.dlq.write(record)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write record to DLQ")
            return
        with self._metrics_lock:
            self.dlq_written_total += 1

    def _handle_permanent_sink_failure(self, doc: dict[str, Any], action_res: dict[str, Any]) -> None:
        self.record_dlq(
            {
                "stage": "sink_bulk",
                "source_index": action_res.get("_index") or self.config.elastic.alert_index,
                "source_doc_id": action_res.get("_id") or (doc.get("event") or {}).get("id"),
                "status": action_res.get("status"),
                "error": action_res.get("error"),
                "raw_payload": doc,
            }
        )

    def run_once(self) -> dict[str, int]:
        poll_start = time.perf_counter()
        try:
            events = self.source.poll_batch() if hasattr(self.source, "poll_batch") else []
            processed = 0
            dups = 0
            emitted = 0
            dirty_users: set[str] = set()
            for ev in events:
                alert = self.manager.score_event(ev)
                processed += 1
                if alert.is_duplicate:
                    dups += 1
                    continue
                dirty_users.add(str(ev.entity_id))
                self.sink.emit(alert)
                emitted += 1
            if emitted > 0:
                self.sink.flush()
            with self._metrics_lock:
                self._dirty_users.update(dirty_users)
                pending_dirty = set(self._dirty_users)
            if pending_dirty and self.manager.state_store is not None:
                flush_start = time.perf_counter()
                for uid in pending_dirty:
                    self.manager.flush_user(uid)
                flush_dur = time.perf_counter() - flush_start
                with self._metrics_lock:
                    self._dirty_users.difference_update(pending_dirty)
                    self.last_flush_duration_seconds = flush_dur
            if hasattr(self.source, "commit_cursor"):
                self.source.commit_cursor()
        except Exception:
            poll_dur = time.perf_counter() - poll_start
            with self._metrics_lock:
                self.poll_errors += 1
                self.consecutive_poll_errors += 1
                self.last_poll_duration_seconds = poll_dur
            raise
        poll_dur = time.perf_counter() - poll_start
        with self._metrics_lock:
            self.last_poll_at = datetime.now(UTC).isoformat()
            self.events_processed += processed
            self.duplicates_skipped += dups
            self.alerts_emitted += emitted
            self.consecutive_poll_errors = 0
            self.last_poll_duration_seconds = poll_dur
        return {"processed": processed, "duplicates_skipped": dups, "emitted": emitted}

    def run_forever(
        self,
        stop_event: threading.Event | None = None,
        *,
        shutdown_on_exit: bool = True,
    ) -> None:
        stop = stop_event or threading.Event()
        with self._metrics_lock:
            self.running = True
        last_flush = time.monotonic()
        try:
            while not stop.is_set():
                try:
                    self.run_once()
                except Exception:
                    logger.exception("SIEMWorker poll error")
                now = time.monotonic()
                if now - last_flush >= self.config.state.flush_interval_sec:
                    try:
                        flush_start = time.perf_counter()
                        self.manager.prune_idle()
                        self.manager.flush_all()
                        flush_dur = time.perf_counter() - flush_start
                        with self._metrics_lock:
                            self._dirty_users.clear()
                            self.last_flush_duration_seconds = flush_dur
                        last_flush = now
                    except Exception:
                        logger.exception("SIEMWorker state flush error")
                stop.wait(self.config.elastic.poll_interval_sec)
        finally:
            with self._metrics_lock:
                self.running = False
            if shutdown_on_exit:
                self.shutdown()

    def submit_feedback(self, user_id: str, event_index: int, tag: str) -> dict[str, Any]:
        res = self.manager.record_feedback(user_id, event_index, tag)
        with self._metrics_lock:
            self.feedback_total += 1
        return res

    def health_snapshot(self) -> dict[str, Any]:
        st = self.manager.stats()
        with self._metrics_lock:
            status = "degraded" if self.consecutive_poll_errors > 0 else "ok"
            return {
                "status": status,
                "running": self.running,
                "active_users": st["active_users"],
                "total_events": st["total_events"],
                "events_processed": self.events_processed,
                "duplicates_skipped": self.duplicates_skipped,
                "alerts_emitted": self.alerts_emitted,
                "feedback_total": self.feedback_total,
                "poll_errors": self.poll_errors,
                "consecutive_poll_errors": self.consecutive_poll_errors,
                "dlq_written_total": self.dlq_written_total,
                "last_poll_at": self.last_poll_at,
                "last_poll_duration_seconds": self.last_poll_duration_seconds,
                "last_flush_duration_seconds": self.last_flush_duration_seconds,
            }

    def render_prometheus_metrics(self) -> str:
        snap = self.health_snapshot()
        lines = [
            "# HELP rba_lstm_active_users Number of active user detectors in memory",
            "# TYPE rba_lstm_active_users gauge",
            f"rba_lstm_active_users {snap['active_users']}",
            "# HELP rba_lstm_events_processed_total Total events processed by the worker",
            "# TYPE rba_lstm_events_processed_total counter",
            f"rba_lstm_events_processed_total {snap['events_processed']}",
            "# HELP rba_lstm_duplicates_skipped_total Total duplicate event_ids skipped",
            "# TYPE rba_lstm_duplicates_skipped_total counter",
            f"rba_lstm_duplicates_skipped_total {snap['duplicates_skipped']}",
            "# HELP rba_lstm_alerts_emitted_total Total alerts emitted to AlertSink",
            "# TYPE rba_lstm_alerts_emitted_total counter",
            f"rba_lstm_alerts_emitted_total {snap['alerts_emitted']}",
            "# HELP rba_lstm_feedback_total Total SOC analyst feedback updates",
            "# TYPE rba_lstm_feedback_total counter",
            f"rba_lstm_feedback_total {snap['feedback_total']}",
            "# HELP rba_lstm_poll_errors_total Total poll loop errors",
            "# TYPE rba_lstm_poll_errors_total counter",
            f"rba_lstm_poll_errors_total {snap['poll_errors']}",
            "# HELP rba_lstm_dlq_written_total Total records written to the Dead-Letter Queue",
            "# TYPE rba_lstm_dlq_written_total counter",
            f"rba_lstm_dlq_written_total {snap['dlq_written_total']}",
            "# HELP rba_lstm_last_poll_duration_seconds Duration of the most recent poll cycle in seconds",
            "# TYPE rba_lstm_last_poll_duration_seconds gauge",
            f"rba_lstm_last_poll_duration_seconds {snap['last_poll_duration_seconds']:.6f}",
            "# HELP rba_lstm_last_flush_duration_seconds Duration of the most recent state flush in seconds",
            "# TYPE rba_lstm_last_flush_duration_seconds gauge",
            f"rba_lstm_last_flush_duration_seconds {snap['last_flush_duration_seconds']:.6f}",
        ]
        return "\n".join(lines) + "\n"

    def shutdown(self) -> None:
        with contextlib.suppress(Exception):
            self.manager.flush_all()
        if self._owns_sink and hasattr(self.sink, "close"):
            with contextlib.suppress(Exception):
                self.sink.close()
        if self._owns_source and hasattr(self.source, "close"):
            with contextlib.suppress(Exception):
                self.source.close()
        if self._cursor_store is not None:
            with contextlib.suppress(Exception):
                self._cursor_store.close()
        if self._owns_store:
            with contextlib.suppress(Exception):
                self.state_store.close()
        if self._owns_dlq and self.dlq is not None:
            with contextlib.suppress(Exception):
                self.dlq.close()
