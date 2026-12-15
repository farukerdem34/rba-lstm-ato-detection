"""Pluggable SIEM EventSource and AlertSink adapters plus live attack event factories."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from core.siem.schema import LoginEvent, SIEMAlert, parse_timestamp


@runtime_checkable
class EventSource(Protocol):
    """Protocol for any single-user login event stream source (Parquet, Elastic, Splunk, Kafka)."""

    def peek_remaining(self) -> int | None:
        """Return number of remaining events if bounded, or None for unbounded live streams."""
        ...

    def next_event(self) -> LoginEvent | None:
        """Return the next chronological LoginEvent, or None when exhausted."""
        ...

    def reset(self) -> None:
        """Reset stream cursor to the beginning (if supported)."""
        ...


@runtime_checkable
class AlertSink(Protocol):
    """Protocol for any SIEM alert destination (in-memory UI feed, JSONL file, Elastic/Splunk HTTP)."""

    def emit(self, alert: SIEMAlert) -> None:
        """Consume a scored SIEMAlert."""
        ...

    def flush(self) -> None:
        """Flush buffered alerts."""
        ...

    def close(self) -> None:
        """Release underlying resources."""
        ...


class ParquetReplaySource:
    """Chronological single-user Parquet replay source with Train+Val warm-up split support."""

    def __init__(
        self,
        parquet_path: str,
        *,
        val_end_idx: int = 0,
        replay_all: bool = False,
    ) -> None:
        self.parquet_path = parquet_path
        from core.preprocess import load_sorted_user_parquet  # lazy: polars is a research extra

        df = load_sorted_user_parquet(parquet_path)
        uid = str(df["User ID"][0]) if "User ID" in df.columns and df.height > 0 else Path(parquet_path).stem
        self.user_id = uid

        all_rows = df.to_dicts()
        split_idx = 0 if replay_all else max(0, min(int(val_end_idx), len(all_rows)))
        self._warmup_events: list[LoginEvent] = [
            LoginEvent.from_rba_row(r, user_id=uid, source="replay") for r in all_rows[:split_idx]
        ]
        self._replay_events: list[LoginEvent] = [
            LoginEvent.from_rba_row(r, user_id=uid, source="replay") for r in all_rows[split_idx:]
        ]
        self._cursor = 0

    @property
    def warmup_events(self) -> list[LoginEvent]:
        return list(self._warmup_events)

    @property
    def total_replay_events(self) -> int:
        return len(self._replay_events)

    @property
    def cursor(self) -> int:
        return self._cursor

    def peek_remaining(self) -> int | None:
        return max(0, len(self._replay_events) - self._cursor)

    def next_event(self) -> LoginEvent | None:
        if self._cursor >= len(self._replay_events):
            return None
        ev = self._replay_events[self._cursor]
        self._cursor += 1
        return ev

    def reset(self) -> None:
        self._cursor = 0


class SyntheticAttackFactory:
    """Builds realistic live attack LoginEvents relative to a user's latest timestamp and baseline."""

    @staticmethod
    def impossible_travel(
        *,
        user_id: str,
        last_timestamp: datetime,
        home_country: str = "US",
    ) -> list[LoginEvent]:
        """Single login 3 minutes after last activity from a distant foreign country & unseen ASN."""
        foreign_country = "RU" if home_country.upper() != "RU" else "BR"
        foreign_city = "Moscow" if foreign_country == "RU" else "Sao Paulo"
        foreign_region = "Moscow" if foreign_country == "RU" else "Sao Paulo"
        return [
            LoginEvent(
                timestamp=last_timestamp + timedelta(minutes=3),
                user_id=user_id,
                ip_address="185.220.101.47",
                country=foreign_country,
                region=foreign_region,
                city=foreign_city,
                asn="49505",
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                browser="Chrome 120.0",
                os_name="Linux x86_64",
                device_type="desktop",
                login_successful=True,
                source="injected",
                attack_scenario="impossible_travel",
                ground_truth_ato=True,
                is_attack_ip=True,
            )
        ]

    @staticmethod
    def brute_force_burst(
        *,
        user_id: str,
        last_timestamp: datetime,
        home_country: str = "US",
        failed_attempts: int = 4,
    ) -> list[LoginEvent]:
        """Rapid sequence of failed logins from an attack IP followed by a successful compromise."""
        foreign_country = "CN" if home_country.upper() != "CN" else "RU"
        events: list[LoginEvent] = []
        for i in range(failed_attempts):
            events.append(
                LoginEvent(
                    timestamp=last_timestamp + timedelta(seconds=20 * (i + 1)),
                    user_id=user_id,
                    ip_address="91.240.118.172",
                    country=foreign_country,
                    region="Unknown",
                    city="Unknown",
                    asn="4134",
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Firefox/118.0",
                    browser="Firefox 118.0",
                    os_name="Windows 10",
                    device_type="desktop",
                    login_successful=False,
                    source="injected",
                    attack_scenario="brute_force_burst",
                    ground_truth_ato=False,
                    is_attack_ip=True,
                )
            )
        events.append(
            LoginEvent(
                timestamp=last_timestamp + timedelta(seconds=20 * (failed_attempts + 1)),
                user_id=user_id,
                ip_address="91.240.118.172",
                country=foreign_country,
                region="Unknown",
                city="Unknown",
                asn="4134",
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Firefox/118.0",
                browser="Firefox 118.0",
                os_name="Windows 10",
                device_type="desktop",
                login_successful=True,
                source="injected",
                attack_scenario="brute_force_burst",
                ground_truth_ato=True,
                is_attack_ip=True,
            )
        )
        return events

    @staticmethod
    def bot_legacy_ua(
        *,
        user_id: str,
        last_timestamp: datetime,
        home_country: str = "US",
    ) -> list[LoginEvent]:
        """Automated script / legacy OS login from an unseen network."""
        foreign_country = "NL" if home_country.upper() != "NL" else "DE"
        return [
            LoginEvent(
                timestamp=last_timestamp + timedelta(minutes=8),
                user_id=user_id,
                ip_address="45.155.205.93",
                country=foreign_country,
                region="North Holland",
                city="Amsterdam",
                asn="202425",
                user_agent="python-requests/2.31.0 (Windows NT 5.1; headless)",
                browser="python-requests 2.31",
                os_name="Windows XP",
                device_type="bot",
                login_successful=True,
                source="injected",
                attack_scenario="bot_legacy_ua",
                ground_truth_ato=True,
                is_attack_ip=True,
            )
        ]

    @staticmethod
    def from_custom_payload(
        payload: dict[str, Any],
        *,
        user_id: str,
        default_timestamp: datetime,
    ) -> LoginEvent:
        """Auto-detect ECS, Splunk CIM/HEC, or flat RBA dict and return a custom LoginEvent."""
        if "source" in payload and isinstance(payload.get("source"), dict):
            ev = LoginEvent.from_ecs_dict(payload, user_id=user_id)
            return LoginEvent(
                **{**ev.__dict__, "source": "custom", "attack_scenario": "custom_ecs"}
            )
        if "event" in payload and isinstance(payload.get("event"), dict) or "src_ip" in payload:
            ev = LoginEvent.from_splunk_dict(payload, user_id=user_id)
            return LoginEvent(
                **{**ev.__dict__, "source": "custom", "attack_scenario": "custom_splunk"}
            )

        ts_raw = payload.get("Login Timestamp") or payload.get("timestamp") or default_timestamp
        return LoginEvent(
            timestamp=parse_timestamp(ts_raw),
            user_id=str(payload.get("User ID") or payload.get("user_id") or user_id),
            ip_address=str(payload.get("IP Address") or payload.get("ip_address") or "198.51.100.42"),
            country=str(payload.get("Country") or payload.get("country") or "US"),
            region=str(payload.get("Region") or payload.get("region") or "Unknown"),
            city=str(payload.get("City") or payload.get("city") or "Unknown"),
            asn=str(payload.get("ASN") or payload.get("asn") or "64512"),
            user_agent=str(payload.get("User Agent String") or payload.get("user_agent") or "Mozilla/5.0"),
            browser=str(payload.get("Browser Name and Version") or payload.get("browser") or "Chrome 120.0"),
            os_name=str(payload.get("OS Name and Version") or payload.get("os_name") or "Windows 10"),
            device_type=str(payload.get("Device Type") or payload.get("device_type") or "desktop"),
            login_successful=bool(payload.get("Login Successful", payload.get("login_successful", True))),
            source="custom",
            attack_scenario="custom_event",
        )


class InMemorySink:
    """Stores emitted SIEMAlerts in memory for UI rendering and automated tests."""

    def __init__(self, max_events: int | None = None) -> None:
        self.max_events = max_events
        self.alerts: list[SIEMAlert] = []

    def emit(self, alert: SIEMAlert) -> None:
        self.alerts.append(alert)
        if self.max_events is not None and len(self.alerts) > self.max_events:
            del self.alerts[: len(self.alerts) - self.max_events]

    def clear(self) -> None:
        self.alerts.clear()

    def update_tag(self, event_index: int, analyst_tag: str) -> bool:
        """Update the analyst_tag on the stored SIEMAlert matching event_index."""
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
        siem_format: str = "ecs",
        splunk_index: str = "rba_alerts",
        splunk_sourcetype: str = "rba_lstm:alert",
    ) -> None:
        fmt = siem_format.lower()
        if fmt not in ("ecs", "splunk", "splunk_hec"):
            raise ValueError(f"Unsupported SIEM format: {siem_format!r}. Use 'ecs' or 'splunk'.")
        self.siem_format = "ecs" if fmt == "ecs" else "splunk"
        self.splunk_index = splunk_index
        self.splunk_sourcetype = splunk_sourcetype
        self._owns_stream = isinstance(output, str)
        if isinstance(output, str):
            parent = os.path.dirname(output)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._stream: TextIO = open(output, "w", encoding="utf-8")
        else:
            self._stream = output

    def emit(self, alert: SIEMAlert) -> None:
        if self.siem_format == "ecs":
            doc = alert.to_ecs_dict()
        else:
            doc = alert.to_splunk_hec_dict(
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
