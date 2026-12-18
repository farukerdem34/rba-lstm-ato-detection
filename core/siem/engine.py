"""SIEM simulation orchestration, alert summarization, and session/CLI runners."""

from __future__ import annotations

import os
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, TextIO

from core.schema import DatasetProfile
from core.siem.adapters import (
    AlertSink,
    AnomalyInjectorFactory,
    EventSource,
    InMemorySink,
    JsonlFileSink,
    ParquetReplaySource,
)
from core.siem.detector import StreamingDetector, preprocess_siem_stream
from core.siem.schema import EventRecord, SIEMAlert


class SIEMSimulationEngine:
    """Orchestrates an EventSource, live anomaly injection queue, StreamingDetector, and AlertSinks."""

    def __init__(
        self,
        source: EventSource,
        detector: StreamingDetector,
        sinks: Sequence[AlertSink] = (),
        *,
        populate_window_on_warmup: bool = True,
        auto_soc_analyst: bool = False,
    ) -> None:
        self.source = source
        self.detector = detector
        self.sinks: list[AlertSink] = list(sinks)
        self.populate_window_on_warmup = bool(populate_window_on_warmup)
        self.auto_soc_analyst: bool = bool(auto_soc_analyst)
        self._injection_queue: deque[EventRecord] = deque()
        self.warmup_count: int = 0
        self.processed_count: int = 0
        self._warmed_up: bool = False

    @property
    def pending_injections(self) -> int:
        return len(self._injection_queue)

    @property
    def remaining_source_events(self) -> int | None:
        return self.source.peek_remaining()

    @property
    def is_exhausted(self) -> bool:
        rem = self.source.peek_remaining()
        return self.pending_injections == 0 and rem == 0

    def warmup(self) -> int:
        if self._warmed_up:
            return self.warmup_count
        if isinstance(self.source, ParquetReplaySource) and self.source.warmup_events:
            self.warmup_count = self.detector.warmup(
                self.source.warmup_events,
                populate_window=self.populate_window_on_warmup,
            )
        self._warmed_up = True
        return self.warmup_count

    def inject(self, events: EventRecord | Sequence[EventRecord]) -> int:
        if isinstance(events, EventRecord):
            self._injection_queue.append(events)
            return 1
        for ev in events:
            self._injection_queue.append(ev)
        return len(events)

    @staticmethod
    def _simulate_soc_verdict(alert: SIEMAlert) -> str:
        ev = alert.event
        has_label = ev.ground_truth_anomaly is not None or ev.source == "injected"
        if not has_label:
            return "default"
        is_anom = bool(ev.ground_truth_anomaly) or ev.source == "injected"
        if is_anom and alert.tier == "ALLOW":
            return "false_negative"
        if (not is_anom) and alert.tier in ("ALERT", "BLOCK"):
            return "false_positive"
        return "default"

    def step(self) -> SIEMAlert | None:
        if not self._warmed_up:
            self.warmup()
        if self._injection_queue:
            event = self._injection_queue.popleft()
        else:
            event = self.source.next_event()
        if event is None:
            return None

        alert = self.detector.score_event(event)
        self.processed_count += 1
        if self.auto_soc_analyst and alert.phase == "MONITORING":
            tag = self._simulate_soc_verdict(alert)
            if tag != "default":
                fb = self.detector.record_feedback(alert.event_index, tag)
                fb_loss = fb["train_loss"]
                alert = replace(
                    alert,
                    analyst_tag=tag,
                    model_updated=alert.model_updated or fb_loss is not None,
                    train_loss=fb_loss if fb_loss is not None else alert.train_loss,
                )
        for sink in self.sinks:
            sink.emit(alert)
        return alert

    def tag_event(self, event_index: int, tag: str) -> dict[str, Any]:
        result = self.detector.record_feedback(event_index, tag)
        for sink in self.sinks:
            if isinstance(sink, InMemorySink):
                sink.update_tag(event_index, result["tag"])
        return result

    def reset(self) -> None:
        self.source.reset()
        self.detector.reset_state()
        self._injection_queue.clear()
        self.processed_count = 0
        self.warmup_count = 0
        self._warmed_up = False
        self.warmup()

    def run_all(self, *, delay_sec: float = 0.0, max_events: int | None = None) -> int:
        if not self._warmed_up:
            self.warmup()
        emitted = 0
        while max_events is None or emitted < max_events:
            alert = self.step()
            if alert is None:
                break
            emitted += 1
            if delay_sec > 0.0:
                time.sleep(delay_sec)
        for sink in self.sinks:
            sink.flush()
        return emitted


def summarize_siem_alerts(alerts: Sequence[SIEMAlert]) -> dict[str, Any]:
    """Compute tier counts, high-severity totals, latency, and SCL plasticity/stability metrics."""
    tier_counts = Counter(a.tier for a in alerts)
    total = len(alerts)
    avg_ms = (sum(a.inference_ms for a in alerts) / total) if total else 0.0
    mon_alerts = [a for a in alerts if a.phase == "MONITORING"]
    mon_allow_rate = (sum(1 for a in mon_alerts if a.tier == "ALLOW") / len(mon_alerts)) if mon_alerts else 0.0
    escalated = sum(1 for a in alerts if getattr(a, "escalated", False))
    recovery_runs: list[int] = []
    in_spike = False
    spike_len = 0
    for a in mon_alerts:
        if a.tier in ("ALERT", "BLOCK"):
            in_spike = True
            spike_len += 1
        elif in_spike:
            if a.tier == "ALLOW":
                recovery_runs.append(spike_len)
                in_spike = False
                spike_len = 0
            else:
                spike_len += 1
    mean_recovery = (sum(recovery_runs) / len(recovery_runs)) if recovery_runs else 0.0
    return {
        "total_processed": total,
        "tier_counts": dict(tier_counts),
        "high_alerts": tier_counts.get("ALERT", 0) + tier_counts.get("BLOCK", 0),
        "mfa_count": tier_counts.get("MFA", 0),
        "escalated_count": escalated,
        "avg_inference_ms": round(avg_ms, 3),
        "monitoring_allow_rate": round(mon_allow_rate, 4),
        "mean_recovery_events": round(mean_recovery, 2),
    }


def create_siem_session(
    parquet_path: str,
    profile: DatasetProfile,
    siem_meta: dict[str, Any],
    *,
    extra_sinks: Sequence[AlertSink] = (),
    max_memory_events: int | None = None,
    auto_soc_analyst: bool = False,
    **detector_kwargs: Any,
) -> tuple[SIEMSimulationEngine, InMemorySink]:
    detector = StreamingDetector(siem_meta, **detector_kwargs)
    source = ParquetReplaySource(parquet_path, profile, replay_all=True)
    mem_sink = InMemorySink(max_events=max_memory_events)
    engine = SIEMSimulationEngine(
        source=source,
        detector=detector,
        sinks=[mem_sink, *extra_sinks],
        auto_soc_analyst=auto_soc_analyst,
    )
    return engine, mem_sink


def run_siem_simulation(
    parquet_path: str,
    profile: DatasetProfile,
    *,
    siem_dir: str | None = None,
    seq_len: int = 10,
    warmup_events: int = 30,
    hidden_dim: int = 32,
    num_layers: int = 2,
    rnn_type: str = "lstm",
    lr: float = 0.005,
    seed: int = 42,
    siem_format: str = "ecs",
    output: str | TextIO = "-",
    sigma: float = 3.0,
    scoring_mode: str = "mse",
    decision_mode: str = "sigma",
    enable_rule_escalation: bool = True,
    adaptive_threshold: bool = True,
    adaptive_window: int = 100,
    threshold_clamp_min: float = 0.5,
    threshold_clamp_max: float = 3.0,
    fn_ttl: int = 20,
    feedback_lr_scale: float = 0.5,
    speed: float = 0.0,
    inject: str | None = None,
    max_events: int | None = None,
    splunk_index: str = "anomaly_alerts",
) -> dict[str, Any]:
    """Run an end-to-end from-scratch SIEM replay for any DatasetProfile."""
    if adaptive_window < 10:
        raise ValueError("adaptive_window must be >= 10.")
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path!r}.")

    siem_meta = preprocess_siem_stream(
        parquet_path,
        profile,
        output_dir=siem_dir,
        seq_len=seq_len,
        warmup_events=warmup_events,
    )
    jsonl_sink = JsonlFileSink(
        output,
        profile=profile,
        siem_format=siem_format,
        splunk_index=splunk_index,
    )
    engine, mem_sink = create_siem_session(
        parquet_path,
        profile,
        siem_meta,
        extra_sinks=[jsonl_sink],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        lr=lr,
        seed=seed,
        sigma=sigma,
        scoring_mode=scoring_mode,
        decision_mode=decision_mode,
        enable_rule_escalation=enable_rule_escalation,
        adaptive_threshold=adaptive_threshold,
        adaptive_window=adaptive_window,
        threshold_clamp_min=threshold_clamp_min,
        threshold_clamp_max=threshold_clamp_max,
        fn_ttl=fn_ttl,
        feedback_lr_scale=feedback_lr_scale,
    )

    delay_sec = (1.0 / speed) if speed and speed > 0 else 0.0
    try:
        if inject:
            pre_budget = (
                min(engine.detector.warmup_events, max_events)
                if max_events is not None
                else engine.detector.warmup_events
            )
            emitted = engine.run_all(delay_sec=delay_sec, max_events=pre_budget)
            remaining_budget = None if max_events is None else max(0, max_events - emitted)
            if remaining_budget is None or remaining_budget > 0:
                injected = AnomalyInjectorFactory.generate(
                    inject,
                    profile=profile,
                    entity_id=engine.source.entity_id,
                    last_timestamp=engine.detector.last_timestamp,
                    baseline_fields=engine.detector.last_baseline_fields,
                )
                engine.inject(injected)
                emitted += engine.run_all(delay_sec=delay_sec, max_events=remaining_budget)
        else:
            emitted = engine.run_all(delay_sec=delay_sec, max_events=max_events)
    finally:
        jsonl_sink.close()

    stats = summarize_siem_alerts(mem_sink.alerts)
    return {
        "dataset_id": profile.profile_id,
        "entity_id": engine.source.entity_id,
        "warmup_events": engine.detector.warmup_events,
        "train_steps": engine.detector.train_steps,
        "emitted_events": emitted,
        "tier_counts": stats["tier_counts"],
        "avg_inference_ms": stats["avg_inference_ms"],
        "format": siem_format,
        "output": output if isinstance(output, str) else "<stream>",
    }
