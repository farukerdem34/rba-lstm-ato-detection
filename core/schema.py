"""Schema definitions, semantic roles, declarative rules, and DatasetProfile persistence."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

VALID_COLUMN_DTYPES: frozenset[str] = frozenset(
    {"timestamp", "entity", "label", "numeric", "categorical", "binary", "ignore"}
)
VALID_SEMANTIC_ROLES: frozenset[str] = frozenset(
    {
        "none",
        "ip",
        "country",
        "region",
        "city",
        "asn",
        "outcome",
        "user_agent",
        "browser",
        "os",
        "device",
        "amount",
        "attack_ip",
    }
)
VALID_FEATURE_PACKS: frozenset[str] = frozenset(
    {"temporal", "numeric", "categorical_novelty", "ip", "geo", "outcome", "user_agent"}
)
VALID_SPLIT_POLICIES: frozenset[str] = frozenset(
    {"auto", "pre_anomaly_anchor", "chronological_filter", "chronological_tail"}
)
VALID_RULE_OPS: frozenset[str] = frozenset(
    {">=", ">", "<=", "<", "==", "!=", "in", "not_in", "cidr_match"}
)
VALID_RULE_TIERS: frozenset[str] = frozenset({"MFA", "ALERT", "BLOCK"})
VALID_ALL_TIERS: frozenset[str] = frozenset({"ALLOW", "MFA", "ALERT", "BLOCK"})
VALID_RULE_ACTIONS: frozenset[str] = frozenset(
    {"escalate", "suppress", "cap_tier", "skip_model_update"}
)
VALID_ANNOTATION_ACTIONS: frozenset[str] = frozenset(
    {"annotate", "suppress", "skip_model_update"}
)
VALID_SOURCE_KINDS: frozenset[str] = frozenset({"local", "kagglehub"})
VALID_SOURCE_FORMATS: frozenset[str] = frozenset({"auto", "csv", "parquet", "jsonl"})

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify_name(name: str) -> str:
    """Convert any column name to a deterministic snake_case identifier."""
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    return slug or "col"


def atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


@dataclass(frozen=True)
class ColumnSpec:
    """Schema specification for a single raw dataset column."""

    name: str
    dtype: str
    role: str = "none"
    embed: bool = False
    track_novelty: bool = False
    track_change: bool = False
    distinct_24h: bool = False
    log_scale: bool = False
    null_sentinels: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ColumnSpec.name must be non-empty.")
        if self.dtype not in VALID_COLUMN_DTYPES:
            raise ValueError(
                f"Invalid ColumnSpec.dtype {self.dtype!r} for {self.name!r}. "
                f"Expected one of {sorted(VALID_COLUMN_DTYPES)}."
            )
        if self.role not in VALID_SEMANTIC_ROLES:
            raise ValueError(
                f"Invalid ColumnSpec.role {self.role!r} for {self.name!r}. "
                f"Expected one of {sorted(VALID_SEMANTIC_ROLES)}."
            )
        if self.role == "attack_ip" and self.dtype != "ignore":
            raise ValueError(
                f"Column {self.name!r} with role='attack_ip' must have dtype='ignore' to prevent leakage."
            )

    @property
    def slug(self) -> str:
        return slugify_name(self.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "role": self.role,
            "embed": self.embed,
            "track_novelty": self.track_novelty,
            "track_change": self.track_change,
            "distinct_24h": self.distinct_24h,
            "log_scale": self.log_scale,
            "null_sentinels": list(self.null_sentinels),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnSpec:
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            role=str(data.get("role", "none")),
            embed=bool(data.get("embed", False)),
            track_novelty=bool(data.get("track_novelty", False)),
            track_change=bool(data.get("track_change", False)),
            distinct_24h=bool(data.get("distinct_24h", False)),
            log_scale=bool(data.get("log_scale", False)),
            null_sentinels=tuple(str(x) for x in data.get("null_sentinels", ())),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class RuleCondition:
    """Single condition evaluated post-inference on an engineered feature or raw event field."""

    feature: str
    op: str
    value: Any

    def __post_init__(self) -> None:
        if not self.feature:
            raise ValueError("RuleCondition.feature must be non-empty.")
        if self.op not in VALID_RULE_OPS:
            raise ValueError(
                f"Invalid RuleCondition.op {self.op!r}. Expected one of {sorted(VALID_RULE_OPS)}."
            )

    def evaluate(self, feature_val: Any) -> bool:
        if self.op in ("in", "not_in"):
            candidates = (
                self.value
                if isinstance(self.value, (list, tuple, set, frozenset))
                else [self.value]
            )
            str_candidates = {str(c) for c in candidates}
            matched = feature_val in candidates or str(feature_val) in str_candidates
            return matched if self.op == "in" else not matched

        if self.op == "cidr_match":
            if feature_val is None:
                return False
            try:
                ip_obj = ipaddress.ip_address(str(feature_val).strip())
            except ValueError:
                return False
            cidrs = (
                self.value
                if isinstance(self.value, (list, tuple, set, frozenset))
                else [self.value]
            )
            for cidr in cidrs:
                try:
                    if ip_obj in ipaddress.ip_network(str(cidr).strip(), strict=False):
                        return True
                except ValueError:
                    continue
            return False

        try:
            lhs = float(feature_val if feature_val is not None else 0.0)
            rhs = float(self.value)
        except (TypeError, ValueError):
            if self.op == "==":
                return str(feature_val) == str(self.value)
            if self.op == "!=":
                return str(feature_val) != str(self.value)
            return False

        if self.op == ">=":
            return lhs >= rhs
        if self.op == ">":
            return lhs > rhs
        if self.op == "<=":
            return lhs <= rhs
        if self.op == "<":
            return lhs < rhs
        if self.op == "==":
            return lhs == rhs
        return lhs != rhs

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.value, (list, tuple, set, frozenset)):
            val: Any = list(self.value)
        elif self.value is None or isinstance(self.value, str):
            val = self.value
        else:
            try:
                val = float(self.value)
            except (TypeError, ValueError):
                val = self.value
        return {"feature": self.feature, "op": self.op, "value": val}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuleCondition:
        raw_val = data["value"]
        if isinstance(raw_val, (list, tuple)):
            val: Any = list(raw_val)
        elif raw_val is None or isinstance(raw_val, str):
            val = raw_val
        else:
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                val = raw_val
        return cls(
            feature=str(data["feature"]),
            op=str(data["op"]),
            value=val,
        )


@dataclass(frozen=True)
class CustomRuleSpec:
    """Declarative post-inference rule stored in DatasetProfile."""

    rule_id: str
    label: str
    tier: str
    conditions: tuple[RuleCondition, ...]
    combinator: str = "all"
    action: str = "escalate"
    max_tier: str | None = None

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("CustomRuleSpec.rule_id must be non-empty.")
        if self.tier not in VALID_RULE_TIERS:
            raise ValueError(
                f"Invalid CustomRuleSpec.tier {self.tier!r}. Expected one of {sorted(VALID_RULE_TIERS)}."
            )
        if not self.conditions:
            raise ValueError(f"CustomRuleSpec {self.rule_id!r} must define at least one condition.")
        if self.combinator not in ("all", "any"):
            raise ValueError(
                f"Invalid combinator {self.combinator!r} for rule {self.rule_id!r}; expected 'all' or 'any'."
            )
        if self.action not in VALID_RULE_ACTIONS:
            raise ValueError(
                f"Invalid action {self.action!r} for rule {self.rule_id!r}; "
                f"expected one of {sorted(VALID_RULE_ACTIONS)}."
            )
        if self.max_tier is not None and self.max_tier not in VALID_ALL_TIERS:
            raise ValueError(
                f"Invalid max_tier {self.max_tier!r} for rule {self.rule_id!r}; "
                f"expected one of {sorted(VALID_ALL_TIERS)}."
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule_id": self.rule_id,
            "label": self.label,
            "tier": self.tier,
            "conditions": [c.to_dict() for c in self.conditions],
            "combinator": self.combinator,
            "action": self.action,
        }
        if self.max_tier is not None:
            out["max_tier"] = self.max_tier
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomRuleSpec:
        raw_max = data.get("max_tier")
        return cls(
            rule_id=str(data["rule_id"]),
            label=str(data.get("label", data["rule_id"])),
            tier=str(data["tier"]).upper(),
            conditions=tuple(RuleCondition.from_dict(c) for c in data.get("conditions", ())),
            combinator=str(data.get("combinator", "all")).lower(),
            action=str(data.get("action", "escalate")).lower(),
            max_tier=str(raw_max).upper() if raw_max is not None else None,
        )


def _parse_iso_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


@dataclass(frozen=True)
class AnnotationSpec:
    """Time-bounded scheduled annotation (travel, maintenance, pentest window)."""

    name: str
    start: str
    end: str
    reason: str = ""
    action: str = "annotate"
    entity_id: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AnnotationSpec.name must be non-empty.")
        if self.action not in VALID_ANNOTATION_ACTIONS:
            raise ValueError(
                f"Invalid AnnotationSpec.action {self.action!r}; "
                f"expected one of {sorted(VALID_ANNOTATION_ACTIONS)}."
            )

    def matches(self, timestamp: Any, entity_id: str | None = None) -> bool:
        if self.entity_id is not None and entity_id is not None and self.entity_id != entity_id:
            return False
        ts = _parse_iso_dt(timestamp)
        start_dt = _parse_iso_dt(self.start)
        end_dt = _parse_iso_dt(self.end)
        if ts is None or start_dt is None or end_dt is None:
            return False
        return start_dt <= ts <= end_dt

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "reason": self.reason,
            "action": self.action,
        }
        if self.entity_id is not None:
            out["entity_id"] = self.entity_id
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnnotationSpec:
        return cls(
            name=str(data["name"]),
            start=str(data["start"]),
            end=str(data["end"]),
            reason=str(data.get("reason", "")),
            action=str(data.get("action", "annotate")).lower(),
            entity_id=str(data["entity_id"]) if data.get("entity_id") is not None else None,
        )


@dataclass(frozen=True)
class SourceSpec:
    """Serializable description of a raw dataset source."""

    kind: str = "local"
    path: str | None = None
    format: str = "auto"
    dataset: str | None = None
    filename: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid SourceSpec.kind {self.kind!r}. Expected one of {sorted(VALID_SOURCE_KINDS)}."
            )
        if self.format not in VALID_SOURCE_FORMATS:
            raise ValueError(
                f"Invalid SourceSpec.format {self.format!r}. Expected one of {sorted(VALID_SOURCE_FORMATS)}."
            )
        if self.kind == "local" and not self.path:
            raise ValueError("SourceSpec(kind='local') requires 'path'.")
        if self.kind == "kagglehub" and not self.dataset:
            raise ValueError("SourceSpec(kind='kagglehub') requires 'dataset'.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": self.path,
            "format": self.format,
            "dataset": self.dataset,
            "filename": self.filename,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceSpec:
        return cls(
            kind=str(data.get("kind", "local")),
            path=data.get("path"),
            format=str(data.get("format", "auto")),
            dataset=data.get("dataset"),
            filename=data.get("filename"),
        )


@dataclass(frozen=True)
class DatasetProfile:
    """Complete, schema-first contract driving ingestion, features, training, evaluation, and SIEM."""

    profile_id: str
    name: str
    timestamp_col: str
    columns: tuple[ColumnSpec, ...]
    entity_col: str | None = None
    label_col: str | None = None
    timestamp_format: str | None = None
    feature_packs: tuple[str, ...] = ("temporal", "numeric", "categorical_novelty")
    rules: tuple[CustomRuleSpec, ...] = ()
    context_cols: tuple[str, ...] = ()
    split_policy: str = "auto"
    source: SourceSpec | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.profile_id or not self.profile_id.strip():
            raise ValueError("DatasetProfile.profile_id must be non-empty.")
        if not self.timestamp_col:
            raise ValueError("DatasetProfile.timestamp_col must be non-empty.")
        if self.split_policy not in VALID_SPLIT_POLICIES:
            raise ValueError(
                f"Invalid split_policy {self.split_policy!r}. Expected one of {sorted(VALID_SPLIT_POLICIES)}."
            )
        seen: set[str] = set()
        for col in self.columns:
            if col.name in seen:
                raise ValueError(f"Duplicate ColumnSpec name in DatasetProfile: {col.name!r}")
            seen.add(col.name)
        if self.timestamp_col not in seen:
            raise ValueError(f"timestamp_col {self.timestamp_col!r} not found in columns.")
        if self.entity_col is not None and self.entity_col not in seen:
            raise ValueError(f"entity_col {self.entity_col!r} not found in columns.")
        if self.label_col is not None:
            if self.label_col not in seen:
                raise ValueError(f"label_col {self.label_col!r} not found in columns.")
            label_spec = self.column_by_name(self.label_col)
            if label_spec is not None and label_spec.dtype not in ("label", "ignore"):
                raise ValueError(
                    f"label_col {self.label_col!r} must have dtype='label' (got {label_spec.dtype!r}) "
                    "to guarantee zero data leakage."
                )
        for pack in self.feature_packs:
            if pack not in VALID_FEATURE_PACKS:
                raise ValueError(
                    f"Invalid feature pack {pack!r}. Expected one of {sorted(VALID_FEATURE_PACKS)}."
                )

    def column_by_name(self, name: str) -> ColumnSpec | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def column_by_role(self, role: str) -> ColumnSpec | None:
        for col in self.columns:
            if col.role == role:
                return col
        return None

    def feature_columns(self) -> list[ColumnSpec]:
        """Return model-eligible raw columns (strictly excluding label, entity, timestamp, ignore, attack_ip)."""
        excluded_names = {self.timestamp_col}
        if self.entity_col:
            excluded_names.add(self.entity_col)
        if self.label_col:
            excluded_names.add(self.label_col)
        return [
            col
            for col in self.columns
            if col.name not in excluded_names
            and col.dtype in ("numeric", "categorical", "binary")
            and col.role != "attack_ip"
        ]

    def numeric_feature_columns(self) -> list[ColumnSpec]:
        return [c for c in self.feature_columns() if c.dtype in ("numeric", "binary")]

    def categorical_feature_columns(self) -> list[ColumnSpec]:
        return [c for c in self.feature_columns() if c.dtype == "categorical"]

    def embedded_columns(self) -> list[ColumnSpec]:
        return [c for c in self.categorical_feature_columns() if c.embed]

    def novelty_columns(self) -> list[ColumnSpec]:
        return [c for c in self.categorical_feature_columns() if c.track_novelty]

    def change_columns(self) -> list[ColumnSpec]:
        return [c for c in self.categorical_feature_columns() if c.track_change]

    def distinct_24h_columns(self) -> list[ColumnSpec]:
        return [c for c in self.categorical_feature_columns() if c.distinct_24h]

    def active_semantic_packs(self) -> list[str]:
        """Return semantic feature packs that are both enabled and backed by required column roles."""
        packs: list[str] = []
        if "ip" in self.feature_packs and self.column_by_role("ip") is not None:
            packs.append("ip")
        if "geo" in self.feature_packs and self.column_by_role("country") is not None:
            packs.append("geo")
        if "outcome" in self.feature_packs and self.column_by_role("outcome") is not None:
            packs.append("outcome")
        if "user_agent" in self.feature_packs and any(
            self.column_by_role(r) is not None for r in ("user_agent", "browser", "os")
        ):
            packs.append("user_agent")
        return packs

    def effective_context_cols(self) -> list[str]:
        """Return display/audit columns present in the profile schema."""
        if self.context_cols:
            col_names = {c.name for c in self.columns}
            return [c for c in self.context_cols if c in col_names]
        picked = [self.timestamp_col]
        for col in self.feature_columns()[:6]:
            if col.name not in picked:
                picked.append(col.name)
        return picked

    def schema_hash(self) -> str:
        """Stable 12-char SHA-256 fingerprint of schema-defining properties for staleness detection."""
        payload = {
            "timestamp_col": self.timestamp_col,
            "timestamp_format": self.timestamp_format,
            "entity_col": self.entity_col,
            "label_col": self.label_col,
            "feature_packs": list(self.feature_packs),
            "split_policy": self.split_policy,
            "columns": [c.to_dict() for c in self.columns],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "profile_id": self.profile_id,
            "name": self.name,
            "timestamp_col": self.timestamp_col,
            "timestamp_format": self.timestamp_format,
            "entity_col": self.entity_col,
            "label_col": self.label_col,
            "feature_packs": list(self.feature_packs),
            "split_policy": self.split_policy,
            "context_cols": list(self.context_cols),
            "columns": [c.to_dict() for c in self.columns],
            "rules": [r.to_dict() for r in self.rules],
            "source": self.source.to_dict() if self.source is not None else None,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetProfile:
        source_raw = data.get("source")
        return cls(
            profile_id=str(data["profile_id"]),
            name=str(data.get("name", data["profile_id"])),
            timestamp_col=str(data["timestamp_col"]),
            timestamp_format=data.get("timestamp_format"),
            entity_col=data.get("entity_col"),
            label_col=data.get("label_col"),
            feature_packs=tuple(
                str(p) for p in data.get("feature_packs", ("temporal", "numeric", "categorical_novelty"))
            ),
            split_policy=str(data.get("split_policy", "auto")),
            context_cols=tuple(str(c) for c in data.get("context_cols", ())),
            columns=tuple(ColumnSpec.from_dict(c) for c in data.get("columns", ())),
            rules=tuple(CustomRuleSpec.from_dict(r) for r in data.get("rules", ())),
            source=SourceSpec.from_dict(source_raw) if isinstance(source_raw, dict) else None,
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str) -> str:
        atomic_write_json(path, self.to_dict())
        return path

    @classmethod
    def load(cls, path: str) -> DatasetProfile:
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
