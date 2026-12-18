"""Canonical profile-driven EventRecord and SIEMAlert schemas with ECS & Splunk HEC mappers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.features.parsing import normalize_binary_value, parse_timestamp_value
from core.schema import DatasetProfile

_TIER_TO_ECS_SEVERITY: dict[str, int] = {
    "ALLOW": 1,
    "MFA": 40,
    "ALERT": 70,
    "BLOCK": 95,
}

ANALYST_TAGS: tuple[str, ...] = ("default", "false_positive", "false_negative")


def parse_timestamp(value: Any, fmt: str | None = None) -> datetime:
    """Parse ISO-8601, custom strptime string, epoch seconds, or datetime into naive UTC datetime."""
    return parse_timestamp_value(value, fmt=fmt)


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass(frozen=True)
class EventRecord:
    """Schema-agnostic single sequential event decoupled from raw Parquet/CSV/JSONL or SIEM wire formats.

    ML integrity invariant:
    ``ground_truth_anomaly`` and ``metadata`` are strictly post-hoc evaluation/audit fields
    and are NEVER passed into feature extraction or model inference.
    """

    timestamp: datetime
    entity_id: str
    fields: dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source: str = "replay"  # "replay" | "injected" | "custom" | "elasticsearch" | "splunk"
    anomaly_scenario: str | None = None
    ground_truth_anomaly: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def role_value(self, profile: DatasetProfile | None, role: str, default: Any = None) -> Any:
        if profile is None:
            return default
        spec = profile.column_by_role(role)
        if spec is None:
            return default
        return self.fields.get(spec.name, default)

    @classmethod
    def from_row(
        cls,
        row: dict[str, Any],
        profile: DatasetProfile,
        *,
        entity_id: str | None = None,
        source: str = "replay",
        anomaly_scenario: str | None = None,
    ) -> "EventRecord":
        """Build an EventRecord from any tabular row dict using DatasetProfile."""
        ts = parse_timestamp_value(row[profile.timestamp_col], profile.timestamp_format)
        if entity_id is not None:
            eid = str(entity_id)
        elif profile.entity_col and row.get(profile.entity_col) is not None:
            eid = str(row[profile.entity_col])
        else:
            eid = "default"

        gt_anom: bool | None = None
        if profile.label_col and profile.label_col in row and row[profile.label_col] is not None:
            gt_anom = bool(normalize_binary_value(row[profile.label_col]))

        meta: dict[str, Any] = {}
        attack_ip_spec = profile.column_by_role("attack_ip")
        if attack_ip_spec is not None and row.get(attack_ip_spec.name) is not None:
            meta["is_attack_ip"] = bool(normalize_binary_value(row[attack_ip_spec.name]))

        # Store only feature + timestamp/entity fields in `fields` (exclude label & attack_ip)
        excluded = {profile.label_col} if profile.label_col else set()
        if attack_ip_spec is not None:
            excluded.add(attack_ip_spec.name)
        clean_fields = {k: v for k, v in row.items() if k not in excluded}
        clean_fields[profile.timestamp_col] = ts
        if profile.entity_col:
            clean_fields[profile.entity_col] = eid

        return cls(
            timestamp=ts,
            entity_id=eid,
            fields=clean_fields,
            source=source,
            anomaly_scenario=anomaly_scenario,
            ground_truth_anomaly=gt_anom,
            metadata=meta,
        )

    @classmethod
    def from_ecs_dict(cls, doc: dict[str, Any], *, entity_id: str | None = None) -> "EventRecord":
        """Map an Elasticsearch Common Schema (ECS) document into an EventRecord."""
        src = doc.get("source", {}) or {}
        geo = src.get("geo", {}) or {}
        as_info = src.get("as", {}) or {}
        user = doc.get("user", {}) or {}
        ua = doc.get("user_agent", {}) or {}
        event_meta = doc.get("event", {}) or {}
        host = doc.get("host", {}) or {}

        ts = parse_timestamp_value(doc.get("@timestamp") or datetime.now(timezone.utc))
        eid = str(entity_id or user.get("name") or user.get("id") or "unknown")
        ua_os = ua.get("os", {}) or {}
        os_name = ua_os.get("full") or ua_os.get("name") or (host.get("os", {}) or {}).get("full") or "Unknown"
        ua_name = ua.get("name") or "Unknown"
        ua_ver = ua.get("version") or ""
        browser = f"{ua_name} {ua_ver}".strip() if ua_ver else str(ua_name)

        fields: dict[str, Any] = {
            "@timestamp": ts,
            "user.name": eid,
            "source.ip": str(src.get("ip", "0.0.0.0")),
            "source.geo.country_iso_code": str(geo.get("country_iso_code") or geo.get("country_name") or "Unknown"),
            "source.geo.region_name": str(geo.get("region_name") or "Unknown"),
            "source.geo.city_name": str(geo.get("city_name") or "Unknown"),
            "source.as.number": str(as_info.get("number", "0")),
            "user_agent.original": str(ua.get("original", "")),
            "user_agent.name": browser,
            "user_agent.os.full": str(os_name),
            "user_agent.device.name": str((ua.get("device", {}) or {}).get("name") or "desktop").lower(),
            "event.outcome": str(event_meta.get("outcome", "success")).lower(),
        }
        return cls(
            event_id=str(event_meta.get("id") or uuid.uuid4()),
            timestamp=ts,
            entity_id=eid,
            fields=fields,
            source="elasticsearch",
        )

    @classmethod
    def from_splunk_dict(cls, doc: dict[str, Any], *, entity_id: str | None = None) -> "EventRecord":
        """Map a Splunk CIM/HEC event dict into an EventRecord."""
        payload = doc.get("event", doc) if isinstance(doc.get("event"), dict) else doc
        ts = parse_timestamp_value(
            doc.get("time") or payload.get("_time") or payload.get("timestamp") or datetime.now(timezone.utc)
        )
        eid = str(entity_id or payload.get("user") or payload.get("user_id") or payload.get("entity_id") or "unknown")
        fields = dict(payload)
        fields["_time"] = ts
        fields.setdefault("user", eid)
        return cls(
            event_id=str(payload.get("event_id") or uuid.uuid4()),
            timestamp=ts,
            entity_id=eid,
            fields=fields,
            source="splunk",
        )


@dataclass(frozen=True)
class SIEMAlert:
    """Canonical scored output emitted by StreamingDetector and consumed by AlertSinks."""

    event: EventRecord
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
    dataset_id: str = "default"
    is_warmup_padded: bool = False
    phase: str = "MONITORING"
    model_updated: bool = False
    train_loss: float | None = None
    analyst_tag: str = "default"
    is_duplicate: bool = False
    is_out_of_order: bool = False

    def to_ecs_dict(self, *, profile: DatasetProfile | None = None) -> dict[str, Any]:
        """Format this alert as an Elastic Common Schema (ECS 8.11) JSON document."""
        ev = self.event
        ts_iso = ev.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        severity = _TIER_TO_ECS_SEVERITY.get(self.tier, 1)
        risk_score = round(min(100.0, max(0.0, self.percentile * 100.0)), 2)

        outcome_raw = ev.role_value(profile, "outcome")
        outcome_str = (
            ("success" if normalize_binary_value(outcome_raw) == 1 else "failure")
            if outcome_raw is not None
            else "unknown"
        )

        doc: dict[str, Any] = {
            "@timestamp": ts_iso,
            "ecs": {"version": "8.11.0"},
            "event": {
                "id": ev.event_id,
                "kind": "alert" if self.tier_level >= 2 else "event",
                "outcome": outcome_str,
                "severity": severity,
                "risk_score": risk_score,
                "module": "adaptive_lstm",
                "dataset": f"adaptive_lstm.{self.dataset_id}",
            },
            "entity": {"id": ev.entity_id},
            "user": {"name": ev.entity_id},
            "anomaly_engine": {
                "dataset_id": self.dataset_id,
                "event_index": self.event_index,
                "source": ev.source,
                "anomaly_scenario": ev.anomaly_scenario,
                "scoring_mode": self.scoring_mode,
                "anomaly_score": round(float(self.score), 6),
                "threshold": round(float(self.threshold), 6),
                "percentile": round(float(self.percentile), 4),
                "tier": self.tier,
                "ml_tier": self.ml_tier,
                "rule_escalated": self.escalated,
                "triggered_rules": list(self.triggered_rules),
                "top_reasons": list(self.top_reasons),
                "inference_ms": round(float(self.inference_ms), 3),
                "is_warmup_padded": self.is_warmup_padded,
                "phase": self.phase,
                "model_updated": self.model_updated,
                "analyst_tag": self.analyst_tag,
                "is_duplicate": self.is_duplicate,
                "is_out_of_order": self.is_out_of_order,
                "fields": {k: _json_safe(v) for k, v in ev.fields.items()},
            },
        }

        # Populate standard ECS source / user_agent sub-objects when those roles are present
        ip_val = ev.role_value(profile, "ip")
        country_val = ev.role_value(profile, "country")
        region_val = ev.role_value(profile, "region")
        city_val = ev.role_value(profile, "city")
        asn_val = ev.role_value(profile, "asn")
        if any(v is not None for v in (ip_val, country_val, region_val, city_val, asn_val)):
            source_obj: dict[str, Any] = {}
            if ip_val is not None:
                source_obj["ip"] = str(ip_val)
            if asn_val is not None:
                asn_str = str(asn_val)
                source_obj["as"] = {"number": int(asn_str) if asn_str.isdigit() else asn_str}
            geo_obj: dict[str, Any] = {}
            if country_val is not None:
                geo_obj["country_iso_code"] = str(country_val)
            if region_val is not None:
                geo_obj["region_name"] = str(region_val)
            if city_val is not None:
                geo_obj["city_name"] = str(city_val)
            if geo_obj:
                source_obj["geo"] = geo_obj
            doc["source"] = source_obj

        ua_val = ev.role_value(profile, "user_agent")
        br_val = ev.role_value(profile, "browser")
        os_val = ev.role_value(profile, "os")
        dev_val = ev.role_value(profile, "device")
        if any(v is not None for v in (ua_val, br_val, os_val, dev_val)):
            ua_obj: dict[str, Any] = {}
            if ua_val is not None:
                ua_obj["original"] = str(ua_val)
            if br_val is not None:
                ua_obj["name"] = str(br_val)
            if os_val is not None:
                ua_obj["os"] = {"full": str(os_val)}
            if dev_val is not None:
                ua_obj["device"] = {"name": str(dev_val)}
            doc["user_agent"] = ua_obj

        if self.train_loss is not None:
            doc["anomaly_engine"]["train_loss"] = round(float(self.train_loss), 6)
        if ev.ground_truth_anomaly is not None:
            doc["anomaly_engine"]["ground_truth_anomaly"] = ev.ground_truth_anomaly
        if ev.metadata:
            doc["anomaly_engine"]["metadata"] = {k: _json_safe(v) for k, v in ev.metadata.items()}
        return doc

    def to_splunk_hec_dict(
        self,
        *,
        profile: DatasetProfile | None = None,
        index: str = "anomaly_alerts",
        sourcetype: str = "adaptive_lstm:alert",
        host: str = "adaptive-lstm-engine",
    ) -> dict[str, Any]:
        """Format this alert as a Splunk HTTP Event Collector (HEC) JSON envelope."""
        ev = self.event
        epoch = ev.timestamp.replace(tzinfo=timezone.utc).timestamp()

        event_body: dict[str, Any] = {
            "event_id": ev.event_id,
            "dataset_id": self.dataset_id,
            "event_index": self.event_index,
            "entity_id": ev.entity_id,
            "stream_source": ev.source,
            "anomaly_scenario": ev.anomaly_scenario,
            "tier": self.tier,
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
            "fields": {k: _json_safe(v) for k, v in ev.fields.items()},
        }
        if self.train_loss is not None:
            event_body["train_loss"] = round(float(self.train_loss), 6)
        if ev.ground_truth_anomaly is not None:
            event_body["ground_truth_anomaly"] = ev.ground_truth_anomaly
        if ev.metadata:
            event_body["metadata"] = {k: _json_safe(v) for k, v in ev.metadata.items()}

        return {
            "time": round(epoch, 3),
            "host": host,
            "source": "adaptive_lstm",
            "sourcetype": sourcetype,
            "index": index,
            "event": event_body,
        }


def alerts_to_jsonl(
    alerts: Sequence[SIEMAlert],
    siem_format: str = "ecs",
    *,
    profile: DatasetProfile | None = None,
    splunk_index: str = "anomaly_alerts",
    splunk_sourcetype: str = "adaptive_lstm:alert",
) -> str:
    """Serialize SIEMAlerts into newline-delimited JSON in ECS or Splunk HEC format."""
    fmt = siem_format.lower()
    if fmt not in ("ecs", "splunk", "splunk_hec"):
        raise ValueError(f"Unsupported SIEM format: {siem_format!r}. Use 'ecs' or 'splunk'.")
    lines = [
        json.dumps(
            a.to_ecs_dict(profile=profile)
            if fmt == "ecs"
            else a.to_splunk_hec_dict(
                profile=profile,
                index=splunk_index,
                sourcetype=splunk_sourcetype,
            ),
            ensure_ascii=False,
        )
        for a in alerts
    ]
    return "\n".join(lines) + ("\n" if lines else "")
