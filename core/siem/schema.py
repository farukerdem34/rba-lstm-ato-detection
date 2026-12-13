"""Canonical SIEM-ready event and alert schemas with Elasticsearch ECS & Splunk HEC mappers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


_TIER_TO_ECS_SEVERITY: dict[str, int] = {
    "ALLOW": 1,
    "MFA": 40,
    "ALERT": 70,
    "BLOCK": 95,
}

ANALYST_TAGS: tuple[str, ...] = ("default", "false_positive", "false_negative")


def parse_timestamp(value: Any) -> datetime:
    """Parse ISO-8601, RBA string, epoch seconds, or datetime into a naive UTC-like datetime."""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc).replace(tzinfo=None)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported timestamp format: {value!r}")


def _clean_geo(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return "Unknown" if text in ("", "-", "None", "nan") else text


@dataclass(frozen=True)
class LoginEvent:
    """Canonical single-login event decoupled from raw RBA Parquet or SIEM wire formats.

    Security / ML integrity note:
    ``ground_truth_ato`` and ``is_attack_ip`` are strictly post-hoc evaluation metadata
    and are NEVER passed into feature extraction or model inference.
    """

    timestamp: datetime
    user_id: str
    ip_address: str
    country: str
    region: str
    city: str
    asn: str
    user_agent: str
    browser: str
    os_name: str
    device_type: str
    login_successful: bool
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source: str = "replay"  # "replay" | "injected" | "custom" | "elasticsearch" | "splunk"
    attack_scenario: str | None = None
    ground_truth_ato: bool | None = None
    is_attack_ip: bool | None = None

    @classmethod
    def from_rba_row(
        cls,
        row: dict[str, Any],
        *,
        user_id: str | None = None,
        source: str = "replay",
        attack_scenario: str | None = None,
    ) -> "LoginEvent":
        """Construct a canonical LoginEvent from an RBA Parquet / DataFrame row dict."""
        uid = str(user_id if user_id is not None else row.get("User ID", "unknown"))
        ato_raw = row.get("Is Account Takeover")
        attack_ip_raw = row.get("Is Attack IP")
        return cls(
            timestamp=parse_timestamp(row["Login Timestamp"]),
            user_id=uid,
            ip_address=str(row.get("IP Address", "0.0.0.0")),
            country=str(row.get("Country", "Unknown") or "Unknown"),
            region=_clean_geo(row.get("Region")),
            city=_clean_geo(row.get("City")),
            asn=str(row.get("ASN", "0")),
            user_agent=str(row.get("User Agent String", "") or ""),
            browser=str(row.get("Browser Name and Version", "Unknown") or "Unknown"),
            os_name=str(row.get("OS Name and Version", "Unknown") or "Unknown"),
            device_type=str(row.get("Device Type", "desktop") or "desktop"),
            login_successful=bool(row.get("Login Successful", True)),
            source=source,
            attack_scenario=attack_scenario,
            ground_truth_ato=None if ato_raw is None else bool(ato_raw),
            is_attack_ip=None if attack_ip_raw is None else bool(attack_ip_raw),
        )

    @classmethod
    def from_ecs_dict(cls, doc: dict[str, Any], *, user_id: str | None = None) -> "LoginEvent":
        """Map an Elasticsearch Common Schema (ECS) authentication document into a LoginEvent."""
        src = doc.get("source", {}) or {}
        geo = src.get("geo", {}) or {}
        as_info = src.get("as", {}) or {}
        user = doc.get("user", {}) or {}
        ua = doc.get("user_agent", {}) or {}
        event_meta = doc.get("event", {}) or {}
        host = doc.get("host", {}) or {}

        outcome = str(event_meta.get("outcome", "success")).lower()
        success = outcome not in ("failure", "failed", "false", "0")

        ua_os = ua.get("os", {}) or {}
        os_name = ua_os.get("full") or ua_os.get("name") or (host.get("os", {}) or {}).get("full") or "Unknown"
        ua_name = ua.get("name") or "Unknown"
        ua_ver = ua.get("version") or ""
        browser = f"{ua_name} {ua_ver}".strip() if ua_ver else str(ua_name)
        device_name = (ua.get("device", {}) or {}).get("name") or "desktop"

        return cls(
            event_id=str(event_meta.get("id") or uuid.uuid4()),
            timestamp=parse_timestamp(doc.get("@timestamp") or datetime.now(timezone.utc)),
            user_id=str(user_id or user.get("name") or user.get("id") or "unknown"),
            ip_address=str(src.get("ip", "0.0.0.0")),
            country=str(geo.get("country_iso_code") or geo.get("country_name") or "Unknown"),
            region=_clean_geo(geo.get("region_name")),
            city=_clean_geo(geo.get("city_name")),
            asn=str(as_info.get("number", "0")),
            user_agent=str(ua.get("original", "")),
            browser=browser,
            os_name=str(os_name),
            device_type=str(device_name).lower(),
            login_successful=success,
            source="elasticsearch",
        )

    @classmethod
    def from_splunk_dict(cls, doc: dict[str, Any], *, user_id: str | None = None) -> "LoginEvent":
        """Map a Splunk CIM Authentication / HEC event dict into a LoginEvent."""
        payload = doc.get("event", doc) if isinstance(doc.get("event"), dict) else doc
        ts_raw = doc.get("time") or payload.get("_time") or payload.get("timestamp") or datetime.now(timezone.utc)
        action = str(payload.get("action", "success")).lower()
        success = action not in ("failure", "failed", "blocked", "false", "0")

        return cls(
            event_id=str(payload.get("event_id") or uuid.uuid4()),
            timestamp=parse_timestamp(ts_raw),
            user_id=str(user_id or payload.get("user") or payload.get("user_id") or "unknown"),
            ip_address=str(payload.get("src_ip") or payload.get("src") or "0.0.0.0"),
            country=str(payload.get("src_country") or payload.get("country") or "Unknown"),
            region=_clean_geo(payload.get("src_region") or payload.get("region")),
            city=_clean_geo(payload.get("src_city") or payload.get("city")),
            asn=str(payload.get("src_asn") or payload.get("asn") or "0"),
            user_agent=str(payload.get("http_user_agent") or payload.get("user_agent") or ""),
            browser=str(payload.get("browser") or "Unknown"),
            os_name=str(payload.get("os") or payload.get("os_name") or "Unknown"),
            device_type=str(payload.get("device_type") or "desktop").lower(),
            login_successful=success,
            source="splunk",
        )

    def to_rba_dict(self) -> dict[str, Any]:
        """Convert back to RBA column naming for display or tabular logging."""
        return {
            "Login Timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "User ID": self.user_id,
            "IP Address": self.ip_address,
            "Country": self.country,
            "Region": self.region,
            "City": self.city,
            "ASN": self.asn,
            "User Agent String": self.user_agent,
            "Browser Name and Version": self.browser,
            "OS Name and Version": self.os_name,
            "Device Type": self.device_type,
            "Login Successful": self.login_successful,
        }


@dataclass(frozen=True)
class SIEMAlert:
    """Canonical scored output emitted by StreamingDetector and consumed by AlertSinks."""

    event: LoginEvent
    event_index: int
    score: float
    scoring_mode: str
    percentile: float
    threshold: float
    tier: str
    tier_level: int
    ml_tier: str
    escalated: bool
    triggered_rules: list[str]
    top_reasons: list[dict[str, Any]]
    inference_ms: float
    is_warmup_padded: bool = False
    phase: str = "MONITORING"
    model_updated: bool = False
    train_loss: float | None = None
    analyst_tag: str = "default"

    def to_ecs_dict(self) -> dict[str, Any]:
        """Format this alert as an Elastic Common Schema (ECS 8.11) JSON document."""
        ev = self.event
        ts_iso = ev.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        severity = _TIER_TO_ECS_SEVERITY.get(self.tier, 1)
        risk_score = round(min(100.0, max(0.0, self.percentile * 100.0)), 2)

        as_number: int | str = int(ev.asn) if ev.asn.isdigit() else ev.asn

        doc: dict[str, Any] = {
            "@timestamp": ts_iso,
            "ecs": {"version": "8.11.0"},
            "event": {
                "id": ev.event_id,
                "kind": "alert" if self.tier_level >= 2 else "event",
                "category": ["authentication"],
                "type": ["start"],
                "action": "user-login",
                "outcome": "success" if ev.login_successful else "failure",
                "severity": severity,
                "risk_score": risk_score,
                "module": "rba_lstm",
                "dataset": "rba_lstm.siem_stream",
            },
            "user": {"name": ev.user_id},
            "source": {
                "ip": ev.ip_address,
                "as": {"number": as_number},
                "geo": {
                    "country_iso_code": ev.country,
                    "region_name": ev.region,
                    "city_name": ev.city,
                },
            },
            "user_agent": {
                "original": ev.user_agent,
                "name": ev.browser,
                "os": {"full": ev.os_name},
                "device": {"name": ev.device_type},
            },
            "rba_lstm": {
                "event_index": self.event_index,
                "source": ev.source,
                "attack_scenario": ev.attack_scenario,
                "scoring_mode": self.scoring_mode,
                "anomaly_score": round(float(self.score), 6),
                "threshold": round(float(self.threshold), 6),
                "percentile": round(float(self.percentile), 4),
                "rba_tier": self.tier,
                "ml_tier": self.ml_tier,
                "rule_escalated": self.escalated,
                "triggered_rules": list(self.triggered_rules),
                "top_reasons": list(self.top_reasons),
                "inference_ms": round(float(self.inference_ms), 3),
                "is_warmup_padded": self.is_warmup_padded,
                "phase": self.phase,
                "model_updated": self.model_updated,
                "analyst_tag": self.analyst_tag,
            },
        }
        if self.train_loss is not None:
            doc["rba_lstm"]["train_loss"] = round(float(self.train_loss), 6)
        if ev.ground_truth_ato is not None:
            doc["rba_lstm"]["ground_truth_ato"] = ev.ground_truth_ato
        if ev.is_attack_ip is not None:
            doc["rba_lstm"]["is_attack_ip"] = ev.is_attack_ip
        return doc

    def to_splunk_hec_dict(
        self,
        *,
        index: str = "rba_alerts",
        sourcetype: str = "rba_lstm:alert",
        host: str = "rba-lstm-engine",
    ) -> dict[str, Any]:
        """Format this alert as a Splunk HTTP Event Collector (HEC) JSON envelope."""
        ev = self.event
        epoch = ev.timestamp.replace(tzinfo=timezone.utc).timestamp()

        event_body: dict[str, Any] = {
            "event_id": ev.event_id,
            "event_index": self.event_index,
            "user": ev.user_id,
            "src_ip": ev.ip_address,
            "src_country": ev.country,
            "src_region": ev.region,
            "src_city": ev.city,
            "src_asn": ev.asn,
            "http_user_agent": ev.user_agent,
            "browser": ev.browser,
            "os": ev.os_name,
            "device_type": ev.device_type,
            "action": "success" if ev.login_successful else "failure",
            "app": "rba_lstm",
            "stream_source": ev.source,
            "attack_scenario": ev.attack_scenario,
            "rba_tier": self.tier,
            "ml_tier": self.ml_tier,
            "rule_escalated": self.escalated,
            "scoring_mode": self.scoring_mode,
            "anomaly_score": round(float(self.score), 6),
            "threshold": round(float(self.threshold), 6),
            "percentile_pct": round(float(self.percentile) * 100.0, 2),
            "triggered_rules": list(self.triggered_rules),
            "top_reasons": list(self.top_reasons),
            "inference_ms": round(float(self.inference_ms), 3),
            "phase": self.phase,
            "model_updated": self.model_updated,
            "analyst_tag": self.analyst_tag,
        }
        if self.train_loss is not None:
            event_body["train_loss"] = round(float(self.train_loss), 6)
        if ev.ground_truth_ato is not None:
            event_body["ground_truth_ato"] = ev.ground_truth_ato
        if ev.is_attack_ip is not None:
            event_body["is_attack_ip"] = ev.is_attack_ip

        return {
            "time": round(epoch, 3),
            "host": host,
            "source": "rba_lstm",
            "sourcetype": sourcetype,
            "index": index,
            "event": event_body,
        }


def alerts_to_jsonl(
    alerts: Sequence[SIEMAlert],
    siem_format: str = "ecs",
    *,
    splunk_index: str = "rba_alerts",
    splunk_sourcetype: str = "rba_lstm:alert",
) -> str:
    """Serialize SIEMAlerts into newline-delimited JSON in ECS or Splunk HEC format."""
    fmt = siem_format.lower()
    if fmt not in ("ecs", "splunk", "splunk_hec"):
        raise ValueError(f"Unsupported SIEM format: {siem_format!r}. Use 'ecs' or 'splunk'.")
    lines = [
        json.dumps(
            a.to_ecs_dict()
            if fmt == "ecs"
            else a.to_splunk_hec_dict(index=splunk_index, sourcetype=splunk_sourcetype),
            ensure_ascii=False,
        )
        for a in alerts
    ]
    return "\n".join(lines) + ("\n" if lines else "")
