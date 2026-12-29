"""Canonical profile-driven EventRecord and SIEMAlert schemas with ECS-first & Splunk HEC mappers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from core.ecs import (
    ECSAS,
    ECS_VERSION,
    ECSDocument,
    ECSEndpoint,
    ECSEvent,
    ECSGeo,
    ECSMeta,
    ECSRelated,
    ECSRule,
    ECSUser,
    ECSUserAgent,
    ECSUserAgentDevice,
    ECSUserAgentOS,
    ROLE_TO_ECS_FIELD,
    _as_int,
    _json_safe,
    format_ecs_timestamp,
)
from core.features.parsing import normalize_binary_value, parse_timestamp_value
from core.schema import DatasetProfile

_TIER_TO_ECS_SEVERITY: dict[str, int] = {
    "ALLOW": 1,
    "MFA": 40,
    "ALERT": 70,
    "BLOCK": 95,
}

_TIER_MIN_RISK_SCORE: dict[str, float] = {
    "ALLOW": 0.0,
    "MFA": 40.0,
    "ALERT": 70.0,
    "BLOCK": 90.0,
}

ANALYST_TAGS: tuple[str, ...] = ("default", "false_positive", "false_negative")

# ECS flat keys handled directly inside standard ECS top-level objects (not copied into `labels`).
_ECS_STANDARD_FLAT_KEYS: frozenset[str] = frozenset(
    {
        "@timestamp",
        "user.id",
        "user.name",
        "user.domain",
        "event.id",
        "event.kind",
        "event.category",
        "event.type",
        "event.action",
        "event.outcome",
        "source.ip",
        "source.port",
        "source.bytes",
        "source.domain",
        "source.geo.country_iso_code",
        "source.geo.region_name",
        "source.geo.city_name",
        "source.as.number",
        "destination.ip",
        "destination.port",
        "destination.bytes",
        "destination.domain",
        "user_agent.original",
        "user_agent.name",
        "user_agent.os.full",
        "user_agent.device.name",
        "host.id",
        "host.name",
        "http.request.method",
        "http.response.status_code",
        "url.domain",
        "url.path",
        "process.name",
    }
)


def parse_timestamp(value: Any, fmt: str | None = None) -> datetime:
    """Parse ISO-8601, custom strptime string, epoch seconds, or datetime into naive UTC datetime."""
    return parse_timestamp_value(value, fmt=fmt)


def _domain_event_taxonomy(
    profile: DatasetProfile | None,
    *,
    is_alert: bool,
    existing_event: ECSEvent | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive ECS event.category and event.type from DatasetProfile domain or existing ECSEvent."""
    if existing_event is not None and existing_event.category:
        categories = existing_event.category
        base_types = existing_event.type or (("start",) if "authentication" in categories else ("info",))
    else:
        domain = str((profile.metadata.get("domain") if profile else "") or "").lower()
        if profile is None or domain == "authentication" or profile.column_by_role("outcome") is not None:
            categories = ("authentication",)
            base_types = ("start",)
        elif domain == "transactions":
            categories = ("database",)
            base_types = ("info",)
        else:
            categories = ("process",)
            base_types = ("info",)

    if is_alert:
        if "indicator" not in base_types:
            types = (*base_types, "indicator")
        else:
            types = base_types
    else:
        types = base_types
    return categories, types


def _normalize_outcome(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("success", "failure", "unknown"):
            return low
    try:
        return "success" if normalize_binary_value(value) == 1 else "failure"
    except Exception:
        return "unknown"


def _build_source_from_fields(
    ev: EventRecord,
    profile: DatasetProfile | None,
    existing: ECSEndpoint | None,
) -> ECSEndpoint | None:
    ip_val = ev.role_value(profile, "ip")
    country_val = ev.role_value(profile, "country")
    region_val = ev.role_value(profile, "region")
    city_val = ev.role_value(profile, "city")
    asn_val = ev.role_value(profile, "asn")

    has_role_data = any(v is not None for v in (ip_val, country_val, region_val, city_val, asn_val))
    if not has_role_data:
        return existing

    geo = existing.geo if existing is not None else None
    if any(v is not None for v in (country_val, region_val, city_val)):
        geo = ECSGeo(
            location=geo.location if geo else None,
            country_iso_code=str(country_val) if country_val is not None else (geo.country_iso_code if geo else None),
            country_name=geo.country_name if geo else None,
            region_iso_code=geo.region_iso_code if geo else None,
            region_name=str(region_val) if region_val is not None else (geo.region_name if geo else None),
            city_name=str(city_val) if city_val is not None else (geo.city_name if geo else None),
            continent_name=geo.continent_name if geo else None,
        )

    as_obj = existing.as_ if existing is not None else None
    if asn_val is not None:
        parsed_asn = _as_int(asn_val)
        as_obj = ECSAS(
            number=parsed_asn if parsed_asn is not None else (as_obj.number if as_obj else None),
            organization=as_obj.organization if as_obj else None,
        )

    return ECSEndpoint(
        ip=str(ip_val) if ip_val is not None else (existing.ip if existing else None),
        port=existing.port if existing else None,
        bytes=existing.bytes if existing else None,
        packets=existing.packets if existing else None,
        domain=existing.domain if existing else None,
        geo=geo,
        as_=as_obj,
    )


def _build_user_agent_from_fields(
    ev: EventRecord,
    profile: DatasetProfile | None,
    existing: ECSUserAgent | None,
) -> ECSUserAgent | None:
    ua_val = ev.role_value(profile, "user_agent")
    br_val = ev.role_value(profile, "browser")
    os_val = ev.role_value(profile, "os")
    dev_val = ev.role_value(profile, "device")

    has_role_data = any(v is not None for v in (ua_val, br_val, os_val, dev_val))
    if not has_role_data:
        return existing

    os_obj = existing.os if existing is not None else None
    if os_val is not None:
        os_obj = ECSUserAgentOS(
            full=str(os_val),
            name=os_obj.name if os_obj else None,
            version=os_obj.version if os_obj else None,
        )

    dev_obj = existing.device if existing is not None else None
    if dev_val is not None:
        dev_obj = ECSUserAgentDevice(name=str(dev_val))

    return ECSUserAgent(
        original=str(ua_val) if ua_val is not None else (existing.original if existing else None),
        name=str(br_val) if br_val is not None else (existing.name if existing else None),
        version=existing.version if existing else None,
        os=os_obj,
        device=dev_obj,
    )


def _collect_labels(
    ev: EventRecord,
    profile: DatasetProfile | None,
    existing_labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect non-ECS raw event fields and metadata into standard ECS `labels`."""
    labels: dict[str, Any] = dict(existing_labels) if existing_labels else {}

    ecs_mapped_names: set[str] = set(_ECS_STANDARD_FLAT_KEYS)
    if profile is not None:
        ecs_mapped_names.add(profile.timestamp_col)
        if profile.entity_col:
            ecs_mapped_names.add(profile.entity_col)
        for col in profile.columns:
            if col.role in ROLE_TO_ECS_FIELD:
                ecs_mapped_names.add(col.name)

    for k, v in ev.fields.items():
        if k not in ecs_mapped_names and k not in labels:
            labels[k] = _json_safe(v)

    for k, v in ev.metadata.items():
        if k not in labels:
            labels[k] = _json_safe(v)

    return labels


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
    ecs: ECSDocument | None = None

    def role_value(self, profile: DatasetProfile | None, role: str, default: Any = None) -> Any:
        if profile is None:
            return default
        spec = profile.column_by_role(role)
        if spec is None:
            return default
        return self.fields.get(spec.name, default)

    def to_ecs_document(self, *, profile: DatasetProfile | None = None) -> ECSDocument:
        """Build or return an ECS 8.11 document representing this EventRecord."""
        base = self.ecs
        categories, types = _domain_event_taxonomy(
            profile,
            is_alert=False,
            existing_event=base.event if base is not None else None,
        )
        if base is not None and self.source == "elasticsearch":
            outcome = base.event.outcome or "unknown"
            source_obj = base.source
            ua_obj = base.user_agent
        else:
            outcome_raw = self.role_value(profile, "outcome")
            outcome = (
                _normalize_outcome(outcome_raw)
                if outcome_raw is not None
                else (base.event.outcome if base is not None else "unknown")
            )
            source_obj = _build_source_from_fields(self, profile, base.source if base is not None else None)
            ua_obj = _build_user_agent_from_fields(self, profile, base.user_agent if base is not None else None)
        event_obj = ECSEvent(
            kind=(base.event.kind if base is not None else "event"),
            category=categories,
            type=types,
            id=self.event_id,
            action=base.event.action if base is not None else ("user_login" if "authentication" in categories else None),
            code=base.event.code if base is not None else None,
            created=base.event.created if base is not None else format_ecs_timestamp(self.timestamp),
            dataset=base.event.dataset if base is not None else (f"adaptive_lstm.{profile.profile_id}" if profile else None),
            duration=base.event.duration if base is not None else None,
            end=base.event.end if base is not None else None,
            hash=base.event.hash if base is not None else None,
            module=base.event.module if base is not None else "adaptive_lstm",
            original=base.event.original if base is not None else None,
            outcome=outcome,
            provider=base.event.provider if base is not None else "rba_lstm",
            risk_score=base.event.risk_score if base is not None else None,
            risk_score_norm=base.event.risk_score_norm if base is not None else None,
            severity=base.event.severity if base is not None else None,
            start=base.event.start if base is not None else None,
            timezone=base.event.timezone if base is not None else None,
        )
        user_obj = ECSUser(
            id=(base.user.id if base and base.user and base.user.id else self.entity_id),
            name=(base.user.name if base and base.user and base.user.name else self.entity_id),
            domain=(base.user.domain if base and base.user else None),
        )

        rel_users = tuple(dict.fromkeys([*(base.related.user if base and base.related else ()), self.entity_id]))
        rel_ips_list = list(base.related.ip if base and base.related else ())
        if source_obj is not None and source_obj.ip and source_obj.ip not in rel_ips_list:
            rel_ips_list.append(source_obj.ip)
        related_obj = ECSRelated(ip=tuple(rel_ips_list), user=rel_users)

        labels = _collect_labels(self, profile, base.labels if base is not None else None)

        return ECSDocument(
            timestamp=self.timestamp,
            ecs=base.ecs if base is not None else ECSMeta(version=ECS_VERSION),
            event=event_obj,
            message=base.message if base is not None else None,
            user=user_obj,
            source=source_obj,
            destination=base.destination if base is not None else None,
            host=base.host if base is not None else None,
            cloud=base.cloud if base is not None else None,
            user_agent=ua_obj,
            network=base.network if base is not None else None,
            dns=base.dns if base is not None else None,
            http=base.http if base is not None else None,
            url=base.url if base is not None else None,
            tls=base.tls if base is not None else None,
            process=base.process if base is not None else None,
            file=base.file if base is not None else None,
            rule=base.rule if base is not None else None,
            agent=base.agent if base is not None else None,
            related=related_obj,
            tags=base.tags if base is not None else (),
            labels=labels,
        )

    def to_ecs_dict(self, *, profile: DatasetProfile | None = None) -> dict[str, Any]:
        """Serialize this EventRecord as a strict ECS 8.11 JSON dict."""
        return self.to_ecs_document(profile=profile).to_dict()

    @classmethod
    def from_row(
        cls,
        row: dict[str, Any],
        profile: DatasetProfile,
        *,
        entity_id: str | None = None,
        source: str = "replay",
        anomaly_scenario: str | None = None,
    ) -> EventRecord:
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

        rec = cls(
            timestamp=ts,
            entity_id=eid,
            fields=clean_fields,
            source=source,
            anomaly_scenario=anomaly_scenario,
            ground_truth_anomaly=gt_anom,
            metadata=meta,
        )
        return replace(rec, ecs=rec.to_ecs_document(profile=profile))

    @classmethod
    def from_ecs_dict(cls, doc: dict[str, Any], *, entity_id: str | None = None) -> EventRecord:
        """Map an Elasticsearch Common Schema (ECS) document into an EventRecord."""
        ecs_doc = ECSDocument.from_dict(doc)
        eid = str(
            entity_id
            or (ecs_doc.user.name if ecs_doc.user else None)
            or (ecs_doc.user.id if ecs_doc.user else None)
            or "unknown"
        )
        flat = ecs_doc.to_flat_fields()

        # Guarantee safe defaults for standard ecs_auth_profile feature keys
        fields: dict[str, Any] = dict(flat)
        fields["@timestamp"] = ecs_doc.timestamp
        fields["user.name"] = eid
        fields.setdefault("source.ip", "0.0.0.0")
        fields.setdefault("source.geo.country_iso_code", "Unknown")
        fields.setdefault("source.geo.region_name", "Unknown")
        fields.setdefault("source.geo.city_name", "Unknown")
        fields.setdefault("source.as.number", "0")
        fields.setdefault("user_agent.original", "")
        fields.setdefault("user_agent.name", "Unknown")
        fields.setdefault("user_agent.os.full", "Unknown")
        fields.setdefault("user_agent.device.name", "desktop")
        fields.setdefault("event.outcome", "success")

        return cls(
            event_id=str(ecs_doc.event.id or uuid.uuid4()),
            timestamp=ecs_doc.timestamp,
            entity_id=eid,
            fields=fields,
            source="elasticsearch",
            ecs=ecs_doc,
        )

    @classmethod
    def from_splunk_dict(cls, doc: dict[str, Any], *, entity_id: str | None = None) -> EventRecord:
        """Map a Splunk CIM/HEC event dict into an EventRecord with best-effort ECS mapping."""
        payload = doc.get("event", doc) if isinstance(doc.get("event"), dict) else doc
        ts = parse_timestamp_value(
            doc.get("time") or payload.get("_time") or payload.get("timestamp") or datetime.now(UTC)
        )
        eid = str(entity_id or payload.get("user") or payload.get("user_id") or payload.get("entity_id") or "unknown")
        fields = dict(payload)
        fields["_time"] = ts
        fields.setdefault("user", eid)

        ip_val = payload.get("src_ip") or payload.get("src")
        country_val = payload.get("src_country")
        region_val = payload.get("src_region")
        city_val = payload.get("src_city")
        asn_val = _as_int(payload.get("src_asn"))
        ua_val = payload.get("http_user_agent")
        br_val = payload.get("browser")
        os_val = payload.get("os")
        dev_val = payload.get("device_type")
        outcome_val = _normalize_outcome(payload.get("action")) or "unknown"

        geo = (
            ECSGeo(
                country_iso_code=str(country_val) if country_val is not None else None,
                region_name=str(region_val) if region_val is not None else None,
                city_name=str(city_val) if city_val is not None else None,
            )
            if any(v is not None for v in (country_val, region_val, city_val))
            else None
        )
        as_obj = ECSAS(number=asn_val) if asn_val is not None else None
        source_obj = (
            ECSEndpoint(ip=str(ip_val) if ip_val is not None else None, geo=geo, as_=as_obj)
            if any(v is not None for v in (ip_val, geo, as_obj))
            else None
        )
        ua_obj = (
            ECSUserAgent(
                original=str(ua_val) if ua_val is not None else None,
                name=str(br_val) if br_val is not None else None,
                os=ECSUserAgentOS(full=str(os_val)) if os_val is not None else None,
                device=ECSUserAgentDevice(name=str(dev_val)) if dev_val is not None else None,
            )
            if any(v is not None for v in (ua_val, br_val, os_val, dev_val))
            else None
        )

        ev_id = str(payload.get("event_id") or uuid.uuid4())
        ecs_doc = ECSDocument(
            timestamp=ts,
            ecs=ECSMeta(version=ECS_VERSION),
            event=ECSEvent(
                kind="event",
                category=("authentication",),
                type=("start",),
                id=ev_id,
                action="user_login",
                outcome=outcome_val,
                module="adaptive_lstm",
                provider="splunk_hec",
            ),
            user=ECSUser(id=eid, name=eid),
            source=source_obj,
            user_agent=ua_obj,
            related=ECSRelated(
                ip=(str(ip_val),) if ip_val is not None else (),
                user=(eid,),
            ),
            labels={k: _json_safe(v) for k, v in fields.items() if k not in ("_time", "user")},
        )
        return cls(
            event_id=ev_id,
            timestamp=ts,
            entity_id=eid,
            fields=fields,
            source="splunk",
            ecs=ecs_doc,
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
    normalized_score: float | None = None
    result_type: str = "record"
    influencers: list[dict[str, Any]] = field(default_factory=list)
    suppressed: bool = False
    suppressed_by: list[str] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)

    def to_ecs_document(self, *, profile: DatasetProfile | None = None) -> ECSDocument:
        """Format this alert as a typed Elastic Common Schema (ECS 8.11) document."""
        ev = self.event
        base = ev.ecs
        is_alert = self.tier_level >= 2

        severity = _TIER_TO_ECS_SEVERITY.get(self.tier, 1)
        raw_risk = self.normalized_score if self.normalized_score is not None else self.percentile * 100.0
        raw_risk = max(float(raw_risk), _TIER_MIN_RISK_SCORE.get(self.tier, 0.0))
        raw_risk_score = round(min(100.0, max(0.0, raw_risk)), 2)
        risk_score = 0.0 if self.suppressed else raw_risk_score
        risk_score_norm = risk_score

        categories, types = _domain_event_taxonomy(
            profile,
            is_alert=is_alert,
            existing_event=base.event if base is not None else None,
        )

        if base is not None and ev.source == "elasticsearch":
            outcome_str = base.event.outcome or "unknown"
            source_obj = base.source
            ua_obj = base.user_agent
        else:
            outcome_raw = ev.role_value(profile, "outcome")
            outcome_str = (
                _normalize_outcome(outcome_raw)
                if outcome_raw is not None
                else ((base.event.outcome if base is not None else None) or "unknown")
            )
            source_obj = _build_source_from_fields(ev, profile, base.source if base is not None else None)
            ua_obj = _build_user_agent_from_fields(ev, profile, base.user_agent if base is not None else None)

        user_obj = ECSUser(
            id=(base.user.id if base and base.user and base.user.id else ev.entity_id),
            name=(base.user.name if base and base.user and base.user.name else ev.entity_id),
            domain=(base.user.domain if base and base.user else None),
        )

        rel_users = tuple(dict.fromkeys([*(base.related.user if base and base.related else ()), ev.entity_id]))
        rel_ips_list = list(base.related.ip if base and base.related else ())
        if source_obj is not None and source_obj.ip and source_obj.ip not in rel_ips_list:
            rel_ips_list.append(source_obj.ip)
        related_obj = ECSRelated(ip=tuple(rel_ips_list), user=rel_users)

        rule_obj = (
            ECSRule(
                id=self.triggered_rules[0],
                name=", ".join(self.triggered_rules),
                category="Account Takeover",
                ruleset="rba_lstm",
            )
            if self.triggered_rules
            else (base.rule if base is not None else None)
        )

        top_reason_str = ""
        if self.top_reasons:
            first = self.top_reasons[0]
            top_reason_str = str(first.get("reason") or first.get("description") or first.get("feature") or "")
        msg = f"[{self.tier}] Anomaly score={self.score:.4f} (risk={risk_score:.1f}) for user={ev.entity_id}"
        if top_reason_str:
            msg = f"{msg} — {top_reason_str}"

        tags_list: list[str] = list(base.tags if base is not None else ())
        for t in ("rba_lstm", f"tier:{self.tier.lower()}"):
            if t not in tags_list:
                tags_list.append(t)
        if self.analyst_tag != "default" and self.analyst_tag not in tags_list:
            tags_list.append(self.analyst_tag)
        if ev.anomaly_scenario and ev.anomaly_scenario not in tags_list:
            tags_list.append(ev.anomaly_scenario)
        if self.suppressed and "suppressed" not in tags_list:
            tags_list.append("suppressed")

        labels = _collect_labels(ev, profile, base.labels if base is not None else None)

        ae: dict[str, Any] = {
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
            "result_type": self.result_type,
            "raw_risk_score": raw_risk_score,
            "suppressed": self.suppressed,
            "is_warmup_padded": self.is_warmup_padded,
            "phase": self.phase,
            "model_updated": self.model_updated,
            "analyst_tag": self.analyst_tag,
            "is_duplicate": self.is_duplicate,
            "is_out_of_order": self.is_out_of_order,
        }
        if self.train_loss is not None:
            ae["train_loss"] = round(float(self.train_loss), 6)
        if self.suppressed_by:
            ae["suppressed_by"] = list(self.suppressed_by)
        if self.annotations:
            ae["annotations"] = [dict(a) for a in self.annotations]
        if self.influencers:
            ae["influencers"] = [dict(inf) for inf in self.influencers]
        if ev.ground_truth_anomaly is not None:
            ae["ground_truth_anomaly"] = ev.ground_truth_anomaly

        event_obj = ECSEvent(
            kind="alert" if is_alert else "event",
            category=categories,
            type=types,
            id=ev.event_id,
            action=(base.event.action if base and base.event.action else ("user_login" if "authentication" in categories else "anomaly_detection")),
            code=self.tier,
            created=format_ecs_timestamp(datetime.now(UTC)),
            dataset=f"adaptive_lstm.{self.dataset_id}",
            duration=int(round(float(self.inference_ms) * 1_000_000)),
            end=base.event.end if base is not None else None,
            hash=base.event.hash if base is not None else None,
            module="adaptive_lstm",
            original=base.event.original if base is not None else None,
            outcome=outcome_str,
            provider="rba_lstm",
            risk_score=risk_score,
            risk_score_norm=risk_score_norm,
            severity=severity,
            start=base.event.start if base is not None else None,
            timezone=base.event.timezone if base is not None else None,
        )

        return ECSDocument(
            timestamp=ev.timestamp,
            ecs=base.ecs if base is not None else ECSMeta(version=ECS_VERSION),
            event=event_obj,
            message=msg,
            user=user_obj,
            source=source_obj,
            destination=base.destination if base is not None else None,
            host=base.host if base is not None else None,
            cloud=base.cloud if base is not None else None,
            user_agent=ua_obj,
            network=base.network if base is not None else None,
            dns=base.dns if base is not None else None,
            http=base.http if base is not None else None,
            url=base.url if base is not None else None,
            tls=base.tls if base is not None else None,
            process=base.process if base is not None else None,
            file=base.file if base is not None else None,
            rule=rule_obj,
            agent=base.agent if base is not None else None,
            related=related_obj,
            tags=tuple(tags_list),
            labels=labels,
            anomaly_engine=ae,
        )

    def to_ecs_dict(self, *, profile: DatasetProfile | None = None) -> dict[str, Any]:
        """Format this alert as an Elastic Common Schema (ECS 8.11) JSON document."""
        return self.to_ecs_document(profile=profile).to_dict()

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
        epoch = ev.timestamp.replace(tzinfo=UTC).timestamp()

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


class BucketRollupAggregator:
    """Aggregates record-level SIEMAlerts into fixed-width time-bucket ECS summary documents."""

    def __init__(self, bucket_seconds: int = 300) -> None:
        self.bucket_seconds = max(1, int(bucket_seconds))
        self._buckets: dict[tuple[str, str, int], list[SIEMAlert]] = {}

    def _bucket_index(self, ts: datetime) -> int:
        epoch = ts.replace(tzinfo=UTC).timestamp() if ts.tzinfo is None else ts.astimezone(UTC).timestamp()
        return int(epoch // self.bucket_seconds)

    def _build_bucket_doc(self, key: tuple[str, str, int], alerts: list[SIEMAlert]) -> dict[str, Any]:
        dataset_id, entity_id, b_idx = key
        start_epoch = b_idx * self.bucket_seconds
        end_epoch = (b_idx + 1) * self.bucket_seconds
        start_dt = datetime.fromtimestamp(start_epoch, tz=UTC)
        end_dt = datetime.fromtimestamp(end_epoch, tz=UTC)

        max_alert = max(alerts, key=lambda a: (a.tier_level, a.score))
        unsuppressed = [a for a in alerts if not a.suppressed]
        if unsuppressed:
            max_norm = max(
                (a.normalized_score if a.normalized_score is not None else a.percentile * 100.0)
                for a in unsuppressed
            )
            risk_score = round(min(100.0, max(0.0, float(max_norm))), 2)
        else:
            risk_score = 0.0

        inf_scores: dict[tuple[str, str], float] = {}
        for a in alerts:
            for inf in a.influencers:
                f_name = str(inf.get("field", ""))
                f_val = str(inf.get("value", ""))
                sc = float(inf.get("influencer_score", 0.0))
                if (f_name, f_val) not in inf_scores or sc > inf_scores[(f_name, f_val)]:
                    inf_scores[(f_name, f_val)] = sc
        top_influencers = [
            {"field": f, "value": v, "influencer_score": round(s, 4)}
            for (f, v), s in sorted(inf_scores.items(), key=lambda item: item[1], reverse=True)[:5]
        ]

        bucket_category = (
            max_alert.event.ecs.event.category
            if (max_alert.event.ecs is not None and max_alert.event.ecs.event.category)
            else ("authentication",)
        )
        ecs_doc = ECSDocument(
            timestamp=start_dt.replace(tzinfo=None),
            ecs=ECSMeta(version=ECS_VERSION),
            event=ECSEvent(
                id=f"bucket:{dataset_id}:{entity_id}:{b_idx}",
                kind="alert" if max_alert.tier_level >= 2 else "event",
                category=bucket_category,
                type=("info",),
                code=max_alert.tier,
                created=format_ecs_timestamp(datetime.now(UTC)),
                start=format_ecs_timestamp(start_dt),
                end=format_ecs_timestamp(end_dt),
                duration=self.bucket_seconds * 1_000_000_000,
                outcome="unknown",
                severity=_TIER_TO_ECS_SEVERITY.get(max_alert.tier, 1),
                risk_score=risk_score,
                risk_score_norm=risk_score,
                module="adaptive_lstm",
                dataset=f"adaptive_lstm.{dataset_id}",
                provider="rba_lstm",
            ),
            message=(
                f"[{max_alert.tier}] Bucket rollup ({len(alerts)} events, "
                f"max_risk={risk_score:.1f}) for user={entity_id}"
            ),
            user=ECSUser(id=entity_id, name=entity_id),
            related=ECSRelated(user=(entity_id,)),
            tags=("rba_lstm", "bucket_rollup", f"tier:{max_alert.tier.lower()}"),
            anomaly_engine={
                "dataset_id": dataset_id,
                "result_type": "bucket",
                "record_count": len(alerts),
                "anomaly_score": round(float(max_alert.score), 6),
                "tier": max_alert.tier,
                "ml_tier": max_alert.ml_tier,
                "suppressed": all(a.suppressed for a in alerts),
                "influencers": top_influencers,
            },
        )
        return ecs_doc.to_dict()

    def add(self, alert: SIEMAlert) -> dict[str, Any] | None:
        """Add an alert; returns a completed bucket ECS doc if an older bucket for this entity closed."""
        b_idx = self._bucket_index(alert.event.timestamp)
        key = (alert.dataset_id, alert.event.entity_id, b_idx)
        older_keys = sorted(
            k for k in self._buckets if k[0] == key[0] and k[1] == key[1] and k[2] < b_idx
        )
        flushed: dict[str, Any] | None = None
        if older_keys:
            closed_key = older_keys[0]
            flushed = self._build_bucket_doc(closed_key, self._buckets.pop(closed_key))
        self._buckets.setdefault(key, []).append(alert)
        return flushed

    def flush_closed(self, watermark_ts: datetime) -> list[dict[str, Any]]:
        """Flush all open buckets strictly older than watermark_ts's bucket."""
        watermark_idx = self._bucket_index(watermark_ts)
        closed_keys = sorted((k for k in self._buckets if k[2] < watermark_idx), key=lambda k: (k[2], k[0], k[1]))
        return [self._build_bucket_doc(k, self._buckets.pop(k)) for k in closed_keys]

    def flush(self) -> list[dict[str, Any]]:
        """Flush all remaining open buckets."""
        if not self._buckets:
            return []
        keys = sorted(self._buckets, key=lambda k: (k[2], k[0], k[1]))
        docs = [self._build_bucket_doc(k, self._buckets[k]) for k in keys]
        self._buckets.clear()
        return docs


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
