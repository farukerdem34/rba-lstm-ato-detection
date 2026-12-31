"""Pluggable SIEM EventSource/AlertSink adapters and profile-aware + generic anomaly injectors."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from core.ecs import ROLE_TO_ECS_FIELD
from core.schema import DatasetProfile
from core.siem.schema import EventRecord, SIEMAlert, parse_timestamp


@runtime_checkable
class EventSource(Protocol):
    """Protocol for any single-entity event stream source (Parquet, Elastic, Splunk, Kafka)."""

    def peek_remaining(self) -> int | None: ...
    def next_event(self) -> EventRecord | None: ...
    def reset(self) -> None: ...


@runtime_checkable
class AlertSink(Protocol):
    """Protocol for any SIEM alert destination (in-memory UI feed, JSONL file, HTTP sink)."""

    def emit(self, alert: SIEMAlert) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class ParquetReplaySource:
    """Chronological single-entity Parquet replay source driven by DatasetProfile."""

    def __init__(
        self,
        parquet_path: str,
        profile: DatasetProfile,
        *,
        val_end_idx: int = 0,
        replay_all: bool = False,
    ) -> None:
        self.parquet_path = parquet_path
        self.profile = profile
        from core.preprocess import (
            load_sorted_entity_parquet,  # lazy: polars is a research extra
        )

        df = load_sorted_entity_parquet(parquet_path, profile)
        if profile.entity_col and profile.entity_col in df.columns and df.height > 0:
            eid = str(df[profile.entity_col][0])
        else:
            eid = Path(parquet_path).stem
        self.entity_id = eid

        all_rows = df.to_dicts()
        split_idx = 0 if replay_all else max(0, min(int(val_end_idx), len(all_rows)))
        self._warmup_events: list[EventRecord] = [
            EventRecord.from_row(r, profile, entity_id=eid, source="replay")
            for r in all_rows[:split_idx]
        ]
        self._replay_events: list[EventRecord] = [
            EventRecord.from_row(r, profile, entity_id=eid, source="replay")
            for r in all_rows[split_idx:]
        ]
        self._cursor = 0

    @property
    def warmup_events(self) -> list[EventRecord]:
        return list(self._warmup_events)

    @property
    def total_replay_events(self) -> int:
        return len(self._replay_events)

    @property
    def cursor(self) -> int:
        return self._cursor

    def peek_remaining(self) -> int | None:
        return max(0, len(self._replay_events) - self._cursor)

    def next_event(self) -> EventRecord | None:
        if self._cursor >= len(self._replay_events):
            return None
        ev = self._replay_events[self._cursor]
        self._cursor += 1
        return ev

    def reset(self) -> None:
        self._cursor = 0


def _seed_fields(
    profile: DatasetProfile,
    entity_id: str,
    timestamp: datetime,
    baseline_fields: dict[str, Any] | None,
) -> dict[str, Any]:
    fields = dict(baseline_fields) if baseline_fields else {}
    fields[profile.timestamp_col] = timestamp
    if profile.entity_col:
        fields[profile.entity_col] = entity_id
    for col in profile.feature_columns():
        if col.name not in fields:
            if col.dtype == "numeric":
                fields[col.name] = 10.0
            elif col.dtype == "binary":
                fields[col.name] = 1
            else:
                fields[col.name] = "Unknown"
    return fields


_SPLUNK_ROLE_FIELDS: dict[str, str] = {
    "ip": "src_ip",
    "country": "src_country",
    "region": "src_region",
    "city": "src_city",
    "asn": "src_asn",
    "user_agent": "http_user_agent",
    "browser": "browser",
    "os": "os",
    "device": "device_type",
    "outcome": "action",
}


def _map_fields_to_profile(
    raw_fields: dict[str, Any],
    role_field_map: dict[str, str],
    *,
    profile: DatasetProfile,
    entity_id: str,
    timestamp: datetime,
    baseline_fields: dict[str, Any] | None,
) -> dict[str, Any]:
    mapped = _seed_fields(profile, entity_id, timestamp, baseline_fields)
    for col in profile.feature_columns():
        if col.name in raw_fields:
            mapped[col.name] = raw_fields[col.name]
    for role, src_key in role_field_map.items():
        if src_key in raw_fields and (col := profile.column_by_role(role)) is not None:
            mapped[col.name] = raw_fields[src_key]
    return mapped


class AnomalyInjectorFactory:
    """Builds profile-aware semantic attacks AND schema-agnostic generic anomaly events."""

    @staticmethod
    def available_scenarios(profile: DatasetProfile) -> list[str]:
        scenarios: list[str] = []
        packs = set(profile.active_semantic_packs())
        if "geo" in packs:
            scenarios.append("impossible_travel")
        if "outcome" in packs:
            scenarios.append("brute_force_burst")
        if "user_agent" in packs:
            scenarios.append("bot_legacy_ua")
        if any(c.dtype == "numeric" for c in profile.feature_columns()):
            scenarios.append("numeric_spike")
        if profile.categorical_feature_columns():
            scenarios.append("unseen_category_burst")
        scenarios.append("cadence_shift")
        return scenarios

    @staticmethod
    def generate(
        scenario: str,
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
    ) -> list[EventRecord]:
        fn = getattr(AnomalyInjectorFactory, scenario, None)
        if fn is None:
            raise ValueError(
                f"Unknown injection scenario {scenario!r}. "
                f"Available for profile {profile.profile_id!r}: {AnomalyInjectorFactory.available_scenarios(profile)}."
            )
        return fn(
            profile=profile,
            entity_id=entity_id,
            last_timestamp=last_timestamp,
            baseline_fields=baseline_fields,
        )

    @staticmethod
    def impossible_travel(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
    ) -> list[EventRecord]:
        ts = last_timestamp + timedelta(minutes=3)
        fields = _seed_fields(profile, entity_id, ts, baseline_fields)
        cty_col = profile.column_by_role("country")
        home_cty = str(fields.get(cty_col.name, "US")).upper() if cty_col else "US"
        foreign_cty = "RU" if home_cty != "RU" else "BR"
        if cty_col:
            fields[cty_col.name] = foreign_cty
        if (col := profile.column_by_role("region")) is not None:
            fields[col.name] = "Moscow" if foreign_cty == "RU" else "Sao Paulo"
        if (col := profile.column_by_role("city")) is not None:
            fields[col.name] = "Moscow" if foreign_cty == "RU" else "Sao Paulo"
        if (col := profile.column_by_role("ip")) is not None:
            fields[col.name] = "185.220.101.47"
        if (col := profile.column_by_role("asn")) is not None:
            fields[col.name] = "49505"
        if (col := profile.column_by_role("outcome")) is not None:
            fields[col.name] = 1
        return [
            EventRecord(
                timestamp=ts,
                entity_id=entity_id,
                fields=fields,
                source="injected",
                anomaly_scenario="impossible_travel",
                ground_truth_anomaly=True,
                metadata={"is_attack_ip": True},
            )
        ]

    @staticmethod
    def brute_force_burst(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
        failed_attempts: int = 4,
    ) -> list[EventRecord]:
        events: list[EventRecord] = []
        cty_col = profile.column_by_role("country")
        home_cty = str((baseline_fields or {}).get(cty_col.name, "US")).upper() if cty_col else "US"
        foreign_cty = "CN" if home_cty != "CN" else "RU"
        for i in range(failed_attempts + 1):
            is_final = i == failed_attempts
            ts = last_timestamp + timedelta(seconds=20 * (i + 1))
            fields = _seed_fields(profile, entity_id, ts, baseline_fields)
            if cty_col:
                fields[cty_col.name] = foreign_cty
            if (col := profile.column_by_role("ip")) is not None:
                fields[col.name] = "91.240.118.172"
            if (col := profile.column_by_role("asn")) is not None:
                fields[col.name] = "4134"
            if (col := profile.column_by_role("outcome")) is not None:
                fields[col.name] = 1 if is_final else 0
            events.append(
                EventRecord(
                    timestamp=ts,
                    entity_id=entity_id,
                    fields=fields,
                    source="injected",
                    anomaly_scenario="brute_force_burst",
                    ground_truth_anomaly=is_final,
                    metadata={"is_attack_ip": True},
                )
            )
        return events

    @staticmethod
    def bot_legacy_ua(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
    ) -> list[EventRecord]:
        ts = last_timestamp + timedelta(minutes=8)
        fields = _seed_fields(profile, entity_id, ts, baseline_fields)
        if (col := profile.column_by_role("ip")) is not None:
            fields[col.name] = "45.155.205.93"
        if (col := profile.column_by_role("asn")) is not None:
            fields[col.name] = "202425"
        if (col := profile.column_by_role("country")) is not None:
            cur = str(fields.get(col.name, "US")).upper()
            fields[col.name] = "NL" if cur != "NL" else "DE"
        if (col := profile.column_by_role("user_agent")) is not None:
            fields[col.name] = "python-requests/2.31.0 (Windows NT 5.1; headless)"
        if (col := profile.column_by_role("browser")) is not None:
            fields[col.name] = "python-requests 2.31"
        if (col := profile.column_by_role("os")) is not None:
            fields[col.name] = "Windows XP"
        if (col := profile.column_by_role("device")) is not None:
            fields[col.name] = "bot"
        if (col := profile.column_by_role("outcome")) is not None:
            fields[col.name] = 1
        return [
            EventRecord(
                timestamp=ts,
                entity_id=entity_id,
                fields=fields,
                source="injected",
                anomaly_scenario="bot_legacy_ua",
                ground_truth_anomaly=True,
                metadata={"is_attack_ip": True},
            )
        ]

    @staticmethod
    def numeric_spike(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
        multiplier: float = 20.0,
    ) -> list[EventRecord]:
        """Schema-agnostic anomaly: spike all numeric feature columns sharply above baseline."""
        ts = last_timestamp + timedelta(minutes=2)
        fields = _seed_fields(profile, entity_id, ts, baseline_fields)
        for col in profile.feature_columns():
            if col.dtype == "numeric":
                base_val = float(fields.get(col.name, 10.0) or 10.0)
                spiked = max(abs(base_val) * multiplier, base_val + 1000.0)
                fields[col.name] = round(spiked, 4)
        return [
            EventRecord(
                timestamp=ts,
                entity_id=entity_id,
                fields=fields,
                source="injected",
                anomaly_scenario="numeric_spike",
                ground_truth_anomaly=True,
            )
        ]

    @staticmethod
    def unseen_category_burst(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
        count: int = 3,
    ) -> list[EventRecord]:
        """Schema-agnostic anomaly: emit rapid events with never-before-seen categorical values."""
        events: list[EventRecord] = []
        for i in range(max(1, int(count))):
            ts = last_timestamp + timedelta(seconds=15 * (i + 1))
            fields = _seed_fields(profile, entity_id, ts, baseline_fields)
            for col in profile.categorical_feature_columns():
                if col.role == "ip":
                    fields[col.name] = f"198.51.100.{100 + i}"
                elif col.role == "country":
                    fields[col.name] = "ZZ"
                else:
                    fields[col.name] = f"__unseen_{col.slug}_{i}__"
            events.append(
                EventRecord(
                    timestamp=ts,
                    entity_id=entity_id,
                    fields=fields,
                    source="injected",
                    anomaly_scenario="unseen_category_burst",
                    ground_truth_anomaly=True,
                )
            )
        return events

    @staticmethod
    def cadence_shift(
        *,
        profile: DatasetProfile,
        entity_id: str,
        last_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
        count: int = 5,
        gap_seconds: int = 2,
    ) -> list[EventRecord]:
        """Schema-agnostic anomaly: off-hours high-velocity event burst."""
        shifted_start = last_timestamp + timedelta(hours=12)
        events: list[EventRecord] = []
        for i in range(max(1, int(count))):
            ts = shifted_start + timedelta(seconds=gap_seconds * (i + 1))
            fields = _seed_fields(profile, entity_id, ts, baseline_fields)
            events.append(
                EventRecord(
                    timestamp=ts,
                    entity_id=entity_id,
                    fields=fields,
                    source="injected",
                    anomaly_scenario="cadence_shift",
                    ground_truth_anomaly=(i == count - 1),
                )
            )
        return events

    @staticmethod
    def from_custom_payload(
        payload: dict[str, Any],
        *,
        profile: DatasetProfile,
        entity_id: str,
        default_timestamp: datetime,
        baseline_fields: dict[str, Any] | None = None,
    ) -> EventRecord:
        """Accept ECS, Splunk, or arbitrary JSON matching DatasetProfile and return a custom EventRecord."""
        if "source" in payload and isinstance(payload.get("source"), dict):
            ev = EventRecord.from_ecs_dict(payload, entity_id=entity_id)
            mapped = _map_fields_to_profile(
                ev.fields,
                ROLE_TO_ECS_FIELD,
                profile=profile,
                entity_id=entity_id,
                timestamp=ev.timestamp,
                baseline_fields=baseline_fields,
            )
            return replace(ev, fields=mapped, source="custom", anomaly_scenario="custom_ecs")
        if ("event" in payload and isinstance(payload.get("event"), dict)) or (
            "src_ip" in payload and profile.column_by_name("src_ip") is None
        ):
            ev = EventRecord.from_splunk_dict(payload, entity_id=entity_id)
            mapped = _map_fields_to_profile(
                ev.fields,
                _SPLUNK_ROLE_FIELDS,
                profile=profile,
                entity_id=entity_id,
                timestamp=ev.timestamp,
                baseline_fields=baseline_fields,
            )
            return replace(ev, fields=mapped, source="custom", anomaly_scenario="custom_splunk")

        ts_raw = payload.get(profile.timestamp_col) or payload.get("timestamp") or default_timestamp
        ts = parse_timestamp(ts_raw, profile.timestamp_format)
        merged = _seed_fields(profile, entity_id, ts, baseline_fields)
        merged.update(payload)
        merged[profile.timestamp_col] = ts
        if profile.entity_col:
            merged[profile.entity_col] = str(merged.get(profile.entity_col) or entity_id)
        return EventRecord.from_row(
            merged,
            profile,
            entity_id=entity_id,
            source="custom",
            anomaly_scenario="custom_event",
        )


class InMemorySink:
    """Stores emitted SIEMAlerts in memory for UI rendering and automated tests."""

    def __init__(self, max_events: int | None = None) -> None:
        self.max_events = max_events
        self.alerts: list[SIEMAlert] = []
        self._tier_counts: Counter[str] = Counter()
        self._inference_ms_sum: float = 0.0
        self._escalated_count: int = 0
        self._mon_count: int = 0
        self._mon_allow_count: int = 0

    def _add_stats(self, alert: SIEMAlert) -> None:
        self._tier_counts[alert.tier] += 1
        self._inference_ms_sum += alert.inference_ms
        if getattr(alert, "escalated", False):
            self._escalated_count += 1
        if alert.phase == "MONITORING":
            self._mon_count += 1
            if alert.tier == "ALLOW":
                self._mon_allow_count += 1

    def _remove_stats(self, alert: SIEMAlert) -> None:
        new_cnt = self._tier_counts[alert.tier] - 1
        if new_cnt <= 0:
            self._tier_counts.pop(alert.tier, None)
        else:
            self._tier_counts[alert.tier] = new_cnt
        self._inference_ms_sum -= alert.inference_ms
        if getattr(alert, "escalated", False):
            self._escalated_count -= 1
        if alert.phase == "MONITORING":
            self._mon_count -= 1
            if alert.tier == "ALLOW":
                self._mon_allow_count -= 1

    def emit(self, alert: SIEMAlert) -> None:
        self.alerts.append(alert)
        self._add_stats(alert)
        if self.max_events is not None and len(self.alerts) > self.max_events:
            drop_n = len(self.alerts) - self.max_events
            for old in self.alerts[:drop_n]:
                self._remove_stats(old)
            del self.alerts[:drop_n]

    def summary(self) -> dict[str, Any]:
        """Return O(1) incremental summary metrics over the retained alert buffer."""
        total = len(self.alerts)
        avg_ms = (self._inference_ms_sum / total) if total else 0.0
        mon_allow_rate = (self._mon_allow_count / self._mon_count) if self._mon_count else 0.0
        return {
            "total_processed": total,
            "tier_counts": dict(self._tier_counts),
            "high_alerts": self._tier_counts.get("ALERT", 0) + self._tier_counts.get("BLOCK", 0),
            "mfa_count": self._tier_counts.get("MFA", 0),
            "escalated_count": self._escalated_count,
            "avg_inference_ms": round(avg_ms, 3),
            "monitoring_allow_rate": round(mon_allow_rate, 4),
        }

    def clear(self) -> None:
        self.alerts.clear()
        self._tier_counts.clear()
        self._inference_ms_sum = 0.0
        self._escalated_count = 0
        self._mon_count = 0
        self._mon_allow_count = 0

    def update_tag(self, event_index: int, analyst_tag: str) -> bool:
        for i in range(len(self.alerts) - 1, -1, -1):
            if self.alerts[i].event_index == event_index:
                self.alerts[i] = replace(self.alerts[i], analyst_tag=analyst_tag)
                return True
        return False

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class JsonlFileSink:
    """Writes SIEMAlerts as newline-delimited JSON in Elasticsearch ECS or Splunk HEC format."""

    def __init__(
        self,
        output: str | TextIO,
        *,
        profile: DatasetProfile | None = None,
        siem_format: str = "ecs",
        splunk_index: str = "anomaly_alerts",
        splunk_sourcetype: str = "adaptive_lstm:alert",
    ) -> None:
        fmt = siem_format.lower()
        if fmt not in ("ecs", "splunk", "splunk_hec"):
            raise ValueError(f"Unsupported SIEM format: {siem_format!r}. Use 'ecs' or 'splunk'.")
        self.profile = profile
        self.siem_format = "ecs" if fmt == "ecs" else "splunk"
        self.splunk_index = splunk_index
        self.splunk_sourcetype = splunk_sourcetype
        if output == "-":
            self._owns_stream = False
            self._stream: TextIO = sys.stdout
        elif isinstance(output, str):
            self._owns_stream = True
            parent = os.path.dirname(output)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._stream = open(output, "w", encoding="utf-8")  # noqa: SIM115
        else:
            self._owns_stream = False
            self._stream = output

    def emit(self, alert: SIEMAlert) -> None:
        if self.siem_format == "ecs":
            doc = alert.to_ecs_dict(profile=self.profile)
        else:
            doc = alert.to_splunk_hec_dict(
                profile=self.profile,
                index=self.splunk_index,
                sourcetype=self.splunk_sourcetype,
            )
        self._stream.write(json.dumps(doc, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        self._stream.flush()

    def close(self) -> None:
        self._stream.flush()
        if self._owns_stream:
            self._stream.close()
