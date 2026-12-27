"""Canonical Elastic Common Schema (ECS 8.11) typed data model (stdlib-only).

Aligned with the Elastic Security ECS SIEM field reference:
https://www.elastic.co/docs/reference/security/fields-and-object-schemas/siem-field-reference.md
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from core.features.parsing import parse_timestamp_value

ECS_VERSION = "8.11.0"

ROLE_TO_ECS_FIELD: dict[str, str] = {
    "ip": "source.ip",
    "country": "source.geo.country_iso_code",
    "region": "source.geo.region_name",
    "city": "source.geo.city_name",
    "asn": "source.as.number",
    "outcome": "event.outcome",
    "user_agent": "user_agent.original",
    "browser": "user_agent.name",
    "os": "user_agent.os.full",
    "device": "user_agent.device.name",
}


def format_ecs_timestamp(dt: datetime) -> str:
    """Format a datetime as UTC ISO-8601 with millisecond precision (YYYY-MM-DDTHH:MM:SS.mmmZ)."""
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            v = float(s)
            return int(v) if math.isfinite(v) else None
        except ValueError:
            return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    s = str(value).strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, tuple, set)):
        return tuple(str(v) for v in value if v is not None and str(v) != "")
    return (str(value),)


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return format_ecs_timestamp(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _compact(d: dict[str, Any]) -> dict[str, Any]:
    """Drop keys whose value is None, empty dict, empty list, or empty tuple."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, (dict, list, tuple)) and len(v) == 0:
            continue
        out[k] = v
    return out


def _unflatten_dotted(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert any top-level dotted keys (e.g. 'source.ip') into nested dicts without losing nested objects."""
    result: dict[str, Any] = {}
    for key, val in doc.items():
        if "." in key:
            parts = key.split(".")
            cur = result
            for part in parts[:-1]:
                existing = cur.get(part)
                if not isinstance(existing, dict):
                    existing = {}
                    cur[part] = existing
                cur = existing
            if parts[-1] not in cur:
                cur[parts[-1]] = val
            elif isinstance(cur[parts[-1]], dict) and isinstance(val, dict):
                cur[parts[-1]] = {**cur[parts[-1]], **val}
        else:
            if key in result and isinstance(result[key], dict) and isinstance(val, dict):
                result[key] = {**result[key], **val}
            else:
                result[key] = val
    return result


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _format_optional_ts(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return format_ecs_timestamp(value)
    s = str(value).strip()
    return s or None


# Declarative field whitelist for pass-through ECS SIEM groups matching deploy/elasticsearch/index-template.json.
_PASSTHROUGH_SCHEMAS: dict[str, dict[str, Any]] = {
    "host": {
        "id": "str",
        "name": "str",
        "architecture": "str",
        "ip": "str_list",
        "mac": "str_list",
        "os": {
            "family": "str",
            "name": "str",
            "platform": "str",
            "version": "str",
            "full": "str",
        },
    },
    "cloud": {
        "instance": {"id": "str"},
        "machine": {"type": "str"},
        "provider": "str",
        "region": "str",
    },
    "network": {
        "bytes": "int",
        "community_id": "str",
        "direction": "str",
        "packets": "int",
        "protocol": "str",
        "transport": "str",
    },
    "dns": {
        "question": {
            "name": "str",
            "registered_domain": "str",
            "type": "str",
        },
        "resolved_ip": "str_list",
        "response_code": "str",
    },
    "http": {
        "version": "str",
        "request": {
            "method": "str",
            "referrer": "str",
            "body": {"bytes": "int", "content": "str"},
        },
        "response": {
            "status_code": "int",
            "body": {"bytes": "int", "content": "str"},
        },
    },
    "url": {
        "domain": "str",
        "path": "str",
        "original": "str",
    },
    "tls": {
        "server": {
            "hash": {"sha1": "str"},
            "issuer": "str",
            "ja3s": "str",
            "not_after": "ts",
            "subject": "str",
        },
    },
    "process": {
        "name": "str",
        "pid": "int",
        "ppid": "int",
        "executable": "str",
        "args": "str_list",
        "title": "str",
        "working_directory": "str",
        "hash": {"md5": "str", "sha1": "str", "sha256": "str"},
        "parent": {"executable": "str", "name": "str", "pid": "int"},
    },
    "file": {
        "name": "str",
        "path": "str",
        "target_path": "str",
        "extension": "str",
        "type": "str",
        "size": "int",
        "device": "str",
        "inode": "str",
        "mode": "str",
        "uid": "str",
        "gid": "str",
        "owner": "str",
        "group": "str",
        "ctime": "ts",
        "mtime": "ts",
    },
    "agent": {
        "type": "str",
        "name": "str",
        "version": "str",
    },
}

_COERCERS = {
    "str": _as_str,
    "int": _as_int,
    "ts": _format_optional_ts,
    "str_list": lambda v: list(_as_str_tuple(v)) or None,
}


def _filter_schema(data: Any, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Keep only whitelisted keys from data, coercing values per schema and dropping empty sub-objects."""
    d = _as_dict(data)
    if not d:
        return None
    out: dict[str, Any] = {}
    for key, spec in schema.items():
        if key not in d:
            continue
        raw = d[key]
        val = _filter_schema(raw, spec) if isinstance(spec, dict) else _COERCERS[spec](raw)
        if val is not None:
            out[key] = val
    return out or None


@dataclass(frozen=True)
class ECSMeta:
    version: str = ECS_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSMeta:
        d = _as_dict(data)
        return cls(version=str(d.get("version") or ECS_VERSION))


@dataclass(frozen=True)
class ECSEvent:
    kind: str = "event"
    category: tuple[str, ...] = ("authentication",)
    type: tuple[str, ...] = ("start",)
    id: str | None = None
    action: str | None = None
    code: str | None = None
    created: str | None = None
    dataset: str | None = None
    duration: int | None = None
    end: str | None = None
    hash: str | None = None
    module: str | None = None
    original: str | None = None
    outcome: str | None = None
    provider: str | None = None
    risk_score: float | None = None
    risk_score_norm: float | None = None
    severity: int | None = None
    start: str | None = None
    timezone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "kind": self.kind,
                "category": list(self.category),
                "type": list(self.type),
                "id": self.id,
                "action": self.action,
                "code": self.code,
                "created": self.created,
                "dataset": self.dataset,
                "duration": self.duration,
                "end": self.end,
                "hash": self.hash,
                "module": self.module,
                "original": self.original,
                "outcome": self.outcome,
                "provider": self.provider,
                "risk_score": self.risk_score,
                "risk_score_norm": self.risk_score_norm,
                "severity": self.severity,
                "start": self.start,
                "timezone": self.timezone,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSEvent:
        d = _as_dict(data)
        kind = str(d.get("kind") or "event")
        cats = _as_str_tuple(d.get("category")) or ("authentication",)
        types = _as_str_tuple(d.get("type")) or ("start",)
        outcome_raw = d.get("outcome")
        outcome = str(outcome_raw).lower() if outcome_raw is not None else None
        return cls(
            kind=kind,
            category=cats,
            type=types,
            id=_as_str(d.get("id")),
            action=_as_str(d.get("action")),
            code=_as_str(d.get("code")),
            created=_format_optional_ts(d.get("created")),
            dataset=_as_str(d.get("dataset")),
            duration=_as_int(d.get("duration")),
            end=_format_optional_ts(d.get("end")),
            hash=_as_str(d.get("hash")),
            module=_as_str(d.get("module")),
            original=_as_str(d.get("original")),
            outcome=outcome,
            provider=_as_str(d.get("provider")),
            risk_score=_as_float(d.get("risk_score")),
            risk_score_norm=_as_float(d.get("risk_score_norm")),
            severity=_as_int(d.get("severity")),
            start=_format_optional_ts(d.get("start")),
            timezone=_as_str(d.get("timezone")),
        )


@dataclass(frozen=True)
class ECSUser:
    id: str | None = None
    name: str | None = None
    domain: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact({"id": self.id, "name": self.name, "domain": self.domain})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSUser | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(id=_as_str(d.get("id")), name=_as_str(d.get("name")), domain=_as_str(d.get("domain")))
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSGeoLocation:
    lat: float
    lon: float

    def to_dict(self) -> dict[str, Any]:
        return {"lat": self.lat, "lon": self.lon}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSGeoLocation | None:
        d = _as_dict(data)
        lat = _as_float(d.get("lat"))
        lon = _as_float(d.get("lon"))
        if lat is None or lon is None:
            return None
        return cls(lat=lat, lon=lon)


@dataclass(frozen=True)
class ECSGeo:
    location: ECSGeoLocation | None = None
    city_name: str | None = None
    continent_name: str | None = None
    country_iso_code: str | None = None
    country_name: str | None = None
    region_iso_code: str | None = None
    region_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "location": self.location.to_dict() if self.location is not None else None,
                "city_name": self.city_name,
                "continent_name": self.continent_name,
                "country_iso_code": self.country_iso_code,
                "country_name": self.country_name,
                "region_iso_code": self.region_iso_code,
                "region_name": self.region_name,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSGeo | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            location=ECSGeoLocation.from_dict(d.get("location")),
            city_name=_as_str(d.get("city_name")),
            continent_name=_as_str(d.get("continent_name")),
            country_iso_code=_as_str(d.get("country_iso_code")),
            country_name=_as_str(d.get("country_name")),
            region_iso_code=_as_str(d.get("region_iso_code")),
            region_name=_as_str(d.get("region_name")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSASOrganization:
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact({"name": self.name})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSASOrganization | None:
        d = _as_dict(data)
        name = _as_str(d.get("name"))
        return cls(name=name) if name is not None else None


@dataclass(frozen=True)
class ECSAS:
    number: int | None = None
    organization: ECSASOrganization | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "number": self.number,
                "organization": self.organization.to_dict() if self.organization is not None else None,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSAS | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            number=_as_int(d.get("number")),
            organization=ECSASOrganization.from_dict(d.get("organization")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSEndpoint:
    ip: str | None = None
    port: int | None = None
    bytes: int | None = None
    packets: int | None = None
    domain: str | None = None
    geo: ECSGeo | None = None
    as_: ECSAS | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "ip": self.ip,
                "port": self.port,
                "bytes": self.bytes,
                "packets": self.packets,
                "domain": self.domain,
                "geo": self.geo.to_dict() if self.geo is not None else None,
                "as": self.as_.to_dict() if self.as_ is not None else None,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSEndpoint | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            ip=_as_str(d.get("ip")),
            port=_as_int(d.get("port")),
            bytes=_as_int(d.get("bytes")),
            packets=_as_int(d.get("packets")),
            domain=_as_str(d.get("domain")),
            geo=ECSGeo.from_dict(d.get("geo")),
            as_=ECSAS.from_dict(d.get("as")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSUserAgentOS:
    full: str | None = None
    name: str | None = None
    version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact({"full": self.full, "name": self.name, "version": self.version})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSUserAgentOS | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            full=_as_str(d.get("full")),
            name=_as_str(d.get("name")),
            version=_as_str(d.get("version")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSUserAgentDevice:
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact({"name": self.name})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSUserAgentDevice | None:
        d = _as_dict(data)
        name = _as_str(d.get("name"))
        return cls(name=name) if name is not None else None


@dataclass(frozen=True)
class ECSUserAgent:
    original: str | None = None
    name: str | None = None
    version: str | None = None
    os: ECSUserAgentOS | None = None
    device: ECSUserAgentDevice | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "original": self.original,
                "name": self.name,
                "version": self.version,
                "os": self.os.to_dict() if self.os is not None else None,
                "device": self.device.to_dict() if self.device is not None else None,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSUserAgent | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            original=_as_str(d.get("original")),
            name=_as_str(d.get("name")),
            version=_as_str(d.get("version")),
            os=ECSUserAgentOS.from_dict(d.get("os")),
            device=ECSUserAgentDevice.from_dict(d.get("device")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSRule:
    id: str | None = None
    name: str | None = None
    reference: str | None = None
    category: str | None = None
    ruleset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _compact(
            {
                "id": self.id,
                "name": self.name,
                "reference": self.reference,
                "category": self.category,
                "ruleset": self.ruleset,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSRule | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(
            id=_as_str(d.get("id")),
            name=_as_str(d.get("name")),
            reference=_as_str(d.get("reference")),
            category=_as_str(d.get("category")),
            ruleset=_as_str(d.get("ruleset")),
        )
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSRelated:
    ip: tuple[str, ...] = ()
    user: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _compact({"ip": list(self.ip), "user": list(self.user)})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ECSRelated | None:
        d = _as_dict(data)
        if not d:
            return None
        obj = cls(ip=_as_str_tuple(d.get("ip")), user=_as_str_tuple(d.get("user")))
        return obj if obj.to_dict() else None


@dataclass(frozen=True)
class ECSDocument:
    """Top-level Elastic Common Schema (ECS 8.11) document covering all SIEM field reference groups."""

    timestamp: datetime
    ecs: ECSMeta = field(default_factory=ECSMeta)
    event: ECSEvent = field(default_factory=ECSEvent)
    message: str | None = None
    user: ECSUser | None = None
    source: ECSEndpoint | None = None
    destination: ECSEndpoint | None = None
    host: dict[str, Any] | None = None
    cloud: dict[str, Any] | None = None
    user_agent: ECSUserAgent | None = None
    network: dict[str, Any] | None = None
    dns: dict[str, Any] | None = None
    http: dict[str, Any] | None = None
    url: dict[str, Any] | None = None
    tls: dict[str, Any] | None = None
    process: dict[str, Any] | None = None
    file: dict[str, Any] | None = None
    rule: ECSRule | None = None
    agent: dict[str, Any] | None = None
    related: ECSRelated | None = None
    tags: tuple[str, ...] = ()
    labels: dict[str, Any] = field(default_factory=dict)
    anomaly_engine: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "@timestamp": format_ecs_timestamp(self.timestamp),
            "ecs": self.ecs.to_dict(),
            "event": self.event.to_dict(),
        }
        if self.message is not None:
            doc["message"] = self.message
        for key, obj in (
            ("user", self.user),
            ("source", self.source),
            ("destination", self.destination),
            ("host", self.host),
            ("cloud", self.cloud),
            ("user_agent", self.user_agent),
            ("network", self.network),
            ("dns", self.dns),
            ("http", self.http),
            ("url", self.url),
            ("tls", self.tls),
            ("process", self.process),
            ("file", self.file),
            ("rule", self.rule),
            ("agent", self.agent),
            ("related", self.related),
        ):
            if obj is not None:
                serialized = obj if isinstance(obj, dict) else obj.to_dict()
                if serialized:
                    doc[key] = serialized
        if self.tags:
            doc["tags"] = list(self.tags)
        if self.labels:
            doc["labels"] = {str(k): _json_safe(v) for k, v in self.labels.items()}
        if self.anomaly_engine:
            doc["anomaly_engine"] = {str(k): _json_safe(v) for k, v in self.anomaly_engine.items()}
        return doc

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ECSDocument:
        doc = _unflatten_dotted(raw)
        ts = parse_timestamp_value(doc.get("@timestamp") or datetime.now(UTC))
        labels_raw = _as_dict(doc.get("labels"))
        ae_raw = doc.get("anomaly_engine")
        passthrough = {k: _filter_schema(doc.get(k), schema) for k, schema in _PASSTHROUGH_SCHEMAS.items()}
        return cls(
            timestamp=ts,
            ecs=ECSMeta.from_dict(doc.get("ecs")),
            event=ECSEvent.from_dict(doc.get("event")),
            message=_as_str(doc.get("message")),
            user=ECSUser.from_dict(doc.get("user")),
            source=ECSEndpoint.from_dict(doc.get("source")),
            destination=ECSEndpoint.from_dict(doc.get("destination")),
            user_agent=ECSUserAgent.from_dict(doc.get("user_agent")),
            rule=ECSRule.from_dict(doc.get("rule")),
            related=ECSRelated.from_dict(doc.get("related")),
            tags=_as_str_tuple(doc.get("tags")),
            labels=dict(labels_raw) if labels_raw else {},
            anomaly_engine=dict(ae_raw) if isinstance(ae_raw, dict) else None,
            **passthrough,
        )

    def to_flat_fields(self) -> dict[str, Any]:
        """Flatten key ECS fields into dotted notation suitable for FeatureEngine."""
        fields: dict[str, Any] = {
            "@timestamp": self.timestamp,
        }
        if self.user is not None:
            if self.user.name is not None:
                fields["user.name"] = self.user.name
            if self.user.id is not None:
                fields["user.id"] = self.user.id
            if self.user.domain is not None:
                fields["user.domain"] = self.user.domain
        if self.event.outcome is not None:
            fields["event.outcome"] = self.event.outcome
        if self.event.action is not None:
            fields["event.action"] = self.event.action
        if self.source is not None:
            if self.source.ip is not None:
                fields["source.ip"] = self.source.ip
            if self.source.port is not None:
                fields["source.port"] = self.source.port
            if self.source.bytes is not None:
                fields["source.bytes"] = self.source.bytes
            if self.source.domain is not None:
                fields["source.domain"] = self.source.domain
            if self.source.geo is not None:
                if self.source.geo.country_iso_code is not None:
                    fields["source.geo.country_iso_code"] = self.source.geo.country_iso_code
                elif self.source.geo.country_name is not None:
                    fields["source.geo.country_iso_code"] = self.source.geo.country_name
                if self.source.geo.region_name is not None:
                    fields["source.geo.region_name"] = self.source.geo.region_name
                if self.source.geo.city_name is not None:
                    fields["source.geo.city_name"] = self.source.geo.city_name
            if self.source.as_ is not None and self.source.as_.number is not None:
                fields["source.as.number"] = str(self.source.as_.number)
        if self.destination is not None:
            if self.destination.ip is not None:
                fields["destination.ip"] = self.destination.ip
            if self.destination.port is not None:
                fields["destination.port"] = self.destination.port
            if self.destination.bytes is not None:
                fields["destination.bytes"] = self.destination.bytes
            if self.destination.domain is not None:
                fields["destination.domain"] = self.destination.domain
        if self.user_agent is not None:
            if self.user_agent.original is not None:
                fields["user_agent.original"] = self.user_agent.original
            if self.user_agent.name is not None:
                browser = (
                    f"{self.user_agent.name} {self.user_agent.version}".strip()
                    if self.user_agent.version
                    else self.user_agent.name
                )
                fields["user_agent.name"] = browser
            if self.user_agent.os is not None:
                os_val = self.user_agent.os.full or self.user_agent.os.name
                if os_val is not None:
                    fields["user_agent.os.full"] = os_val
            if self.user_agent.device is not None and self.user_agent.device.name is not None:
                fields["user_agent.device.name"] = self.user_agent.device.name.lower()
        if self.host is not None:
            if "name" in self.host:
                fields["host.name"] = self.host["name"]
            if "id" in self.host:
                fields["host.id"] = self.host["id"]
            host_os = self.host.get("os")
            if "user_agent.os.full" not in fields and isinstance(host_os, dict):
                os_val = host_os.get("full") or host_os.get("name")
                if os_val is not None:
                    fields["user_agent.os.full"] = os_val
        if self.http is not None:
            req = self.http.get("request")
            if isinstance(req, dict) and "method" in req:
                fields["http.request.method"] = req["method"]
            resp = self.http.get("response")
            if isinstance(resp, dict) and "status_code" in resp:
                fields["http.response.status_code"] = resp["status_code"]
        if self.url is not None:
            if "domain" in self.url:
                fields["url.domain"] = self.url["domain"]
            if "path" in self.url:
                fields["url.path"] = self.url["path"]
        if self.process is not None and "name" in self.process:
            fields["process.name"] = self.process["name"]
        return fields


def validate_required_siem_fields(doc: dict[str, Any]) -> list[str]:
    """Return missing or invalid field names from the 5 Elastic Security always-required ECS fields."""
    missing: list[str] = []
    if not doc.get("@timestamp") or not isinstance(doc.get("@timestamp"), str):
        missing.append("@timestamp")
    ecs_obj = doc.get("ecs")
    if not isinstance(ecs_obj, dict) or not ecs_obj.get("version"):
        missing.append("ecs.version")
    event_obj = doc.get("event")
    if not isinstance(event_obj, dict):
        missing.extend(["event.kind", "event.category", "event.type"])
        return missing
    if not event_obj.get("kind") or not isinstance(event_obj.get("kind"), str):
        missing.append("event.kind")
    cat = event_obj.get("category")
    if not cat or (isinstance(cat, (list, tuple)) and len(cat) == 0):
        missing.append("event.category")
    ev_type = event_obj.get("type")
    if not ev_type or (isinstance(ev_type, (list, tuple)) and len(ev_type) == 0):
        missing.append("event.type")
    return missing
