"""YAML/JSON/ENV configuration dataclasses for the rba_lstm SIEM sidecar worker (P1.3)."""

from __future__ import annotations

import json
import logging
import os
import ssl
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

_T = TypeVar("_T")

_VALID_ALERT_TIERS = ("ALLOW", "MFA", "ALERT", "BLOCK")
_VALID_RNN_TYPES = ("lstm", "gru")
_VALID_SCORING_MODES = ("mse", "mahalanobis")
_VALID_OUT_OF_ORDER_POLICIES = ("score_only", "drop", "allow")
_VALID_LOG_FORMATS = ("text", "json")
_VALID_DLQ_BACKENDS = ("jsonl", "elasticsearch")


def _validate_file_exists(label: str, path: str | None) -> None:
    if path and not Path(path).is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")


def _parse_bool(key: str, value: str) -> bool:
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {key}: {value!r} (expected true/false, 1/0, yes/no, on/off).")


def _parse_int(key: str, value: str) -> int:
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {key}: {value!r}.") from exc


def _parse_float(key: str, value: str) -> float:
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {key}: {value!r}.") from exc


def _build_section(cls: type[_T], section_name: str, raw_section: Any) -> _T:
    if raw_section is None:
        return cls()
    if not isinstance(raw_section, dict):
        raise ValueError(f"Config section {section_name!r} must be a mapping, got {type(raw_section).__name__}.")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw_section) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in config section {section_name!r}: {', '.join(unknown)}.")
    return cls(**raw_section)


@dataclass
class ElasticConfig:
    url: str = "http://localhost:9200"
    api_key: str | None = None
    username: str | None = None
    password: str | None = None
    verify_certs: bool = True
    ca_certs: str | None = None
    client_cert: str | None = None
    client_key: str | None = None
    ssl_assert_fingerprint: str | None = None
    source_index: str = "logs-auth-*"
    alert_index: str = "rba-lstm-alerts"
    batch_size: int = 200
    poll_interval_sec: float = 2.0
    pit_keep_alive: str = "5m"
    min_alert_tier: str = "ALLOW"

    def validate_tls(self) -> None:
        if bool(self.client_cert) != bool(self.client_key):
            raise ValueError(
                "Both client_cert and client_key must be set together for Elasticsearch mTLS."
            )
        _validate_file_exists("Elasticsearch TLS ca_certs", self.ca_certs)
        _validate_file_exists("Elasticsearch TLS client_cert", self.client_cert)
        _validate_file_exists("Elasticsearch TLS client_key", self.client_key)


@dataclass
class StateConfig:
    db_path: str = "artifacts/rba_lstm_state.db"
    max_active_users: int = 10_000
    idle_ttl_sec: float | None = 86_400.0
    flush_interval_sec: float = 30.0


@dataclass
class DetectorConfig:
    seq_len: int = 10
    warmup_events: int = 30
    hidden_dim: int = 32
    num_layers: int = 2
    rnn_type: str = "lstm"
    sigma: float = 3.0
    scoring_mode: str = "mse"
    enable_rule_escalation: bool = True
    adaptive_threshold: bool = True
    dedup_cache_size: int = 10_000
    out_of_order_policy: str = "score_only"
    decay_half_life_sec: float = 14.0 * 86_400.0
    enable_change_point: bool = True
    enable_persistence_tracker: bool = True
    enable_outlier_derating: bool = True
    enable_progressive_cold_start: bool = True
    enable_population_sketch: bool = True
    population_spray_threshold: int = 5


@dataclass
class ApiConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8080
    token: str | None = None
    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None
    ssl_ca_certs: str | None = None
    require_client_cert: bool = False

    def validate_tls(self) -> None:
        if bool(self.ssl_certfile) != bool(self.ssl_keyfile):
            raise ValueError("Both ssl_certfile and ssl_keyfile must be set together for API TLS.")
        if self.require_client_cert:
            if not (self.ssl_certfile and self.ssl_keyfile):
                raise ValueError("require_client_cert requires ssl_certfile and ssl_keyfile.")
            if not self.ssl_ca_certs:
                raise ValueError("require_client_cert requires ssl_ca_certs.")
        _validate_file_exists("API TLS ssl_certfile", self.ssl_certfile)
        _validate_file_exists("API TLS ssl_keyfile", self.ssl_keyfile)
        _validate_file_exists("API TLS ssl_ca_certs", self.ssl_ca_certs)

    def uvicorn_ssl_kwargs(self) -> dict[str, Any]:
        self.validate_tls()
        kwargs: dict[str, Any] = {}
        if self.ssl_certfile:
            kwargs["ssl_certfile"] = self.ssl_certfile
        if self.ssl_keyfile:
            kwargs["ssl_keyfile"] = self.ssl_keyfile
        if self.ssl_ca_certs:
            kwargs["ssl_ca_certs"] = self.ssl_ca_certs
        if self.require_client_cert:
            kwargs["ssl_cert_reqs"] = ssl.CERT_REQUIRED
        return kwargs


@dataclass
class LoggingConfig:
    format: str = "text"
    level: str = "INFO"


@dataclass
class DlqConfig:
    enabled: bool = False
    backend: str = "jsonl"
    path: str = "artifacts/rba_lstm_dlq.jsonl"
    index: str = "rba-lstm-dlq"
    max_bytes: int = 10_485_760
    backup_count: int = 5


@dataclass
class WorkerConfig:
    elastic: ElasticConfig = field(default_factory=ElasticConfig)
    state: StateConfig = field(default_factory=StateConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    dlq: DlqConfig = field(default_factory=DlqConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WorkerConfig:
        if not isinstance(raw, dict):
            raise ValueError(f"Worker config root must be a mapping, got {type(raw).__name__}.")
        allowed_sections = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - allowed_sections)
        if unknown:
            raise ValueError(f"Unknown top-level config key(s): {', '.join(unknown)}.")
        return cls(
            elastic=_build_section(ElasticConfig, "elastic", raw.get("elastic")),
            state=_build_section(StateConfig, "state", raw.get("state")),
            detector=_build_section(DetectorConfig, "detector", raw.get("detector")),
            api=_build_section(ApiConfig, "api", raw.get("api")),
            logging=_build_section(LoggingConfig, "logging", raw.get("logging")),
            dlq=_build_section(DlqConfig, "dlq", raw.get("dlq")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> WorkerConfig:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml  # lazy: optional extra

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data).apply_env()

    @classmethod
    def from_env(cls) -> WorkerConfig:
        return cls().apply_env()

    def apply_env(self) -> WorkerConfig:
        env = os.environ
        if v := env.get("RBA_LSTM_ES_URL"):
            self.elastic.url = v
        if v := env.get("RBA_LSTM_ES_API_KEY"):
            self.elastic.api_key = v
        if v := env.get("RBA_LSTM_ES_USERNAME"):
            self.elastic.username = v
        if v := env.get("RBA_LSTM_ES_PASSWORD"):
            self.elastic.password = v
        if v := env.get("RBA_LSTM_ES_VERIFY_CERTS"):
            self.elastic.verify_certs = _parse_bool("RBA_LSTM_ES_VERIFY_CERTS", v)
        if v := env.get("RBA_LSTM_ES_CA_CERTS"):
            self.elastic.ca_certs = v
        if v := env.get("RBA_LSTM_ES_CLIENT_CERT"):
            self.elastic.client_cert = v
        if v := env.get("RBA_LSTM_ES_CLIENT_KEY"):
            self.elastic.client_key = v
        if v := env.get("RBA_LSTM_ES_SSL_FINGERPRINT"):
            self.elastic.ssl_assert_fingerprint = v
        if v := env.get("RBA_LSTM_SOURCE_INDEX"):
            self.elastic.source_index = v
        if v := env.get("RBA_LSTM_ALERT_INDEX"):
            self.elastic.alert_index = v
        if v := env.get("RBA_LSTM_POLL_INTERVAL_SEC"):
            self.elastic.poll_interval_sec = _parse_float("RBA_LSTM_POLL_INTERVAL_SEC", v)
        if v := env.get("RBA_LSTM_MIN_ALERT_TIER"):
            self.elastic.min_alert_tier = v
        if v := env.get("RBA_LSTM_STATE_DB"):
            self.state.db_path = v
        if v := env.get("RBA_LSTM_MAX_ACTIVE_USERS"):
            self.state.max_active_users = _parse_int("RBA_LSTM_MAX_ACTIVE_USERS", v)
        if v := env.get("RBA_LSTM_API_HOST"):
            self.api.host = v
        if v := env.get("RBA_LSTM_API_PORT"):
            self.api.port = _parse_int("RBA_LSTM_API_PORT", v)
        if v := env.get("RBA_LSTM_API_TOKEN"):
            self.api.token = v
        if v := env.get("RBA_LSTM_API_SSL_CERTFILE"):
            self.api.ssl_certfile = v
        if v := env.get("RBA_LSTM_API_SSL_KEYFILE"):
            self.api.ssl_keyfile = v
        if v := env.get("RBA_LSTM_API_SSL_CA_CERTS"):
            self.api.ssl_ca_certs = v
        if v := env.get("RBA_LSTM_API_REQUIRE_CLIENT_CERT"):
            self.api.require_client_cert = _parse_bool("RBA_LSTM_API_REQUIRE_CLIENT_CERT", v)
        if v := env.get("RBA_LSTM_LOG_FORMAT"):
            self.logging.format = v
        if v := env.get("RBA_LSTM_LOG_LEVEL"):
            self.logging.level = v
        if v := env.get("RBA_LSTM_DLQ_ENABLED"):
            self.dlq.enabled = _parse_bool("RBA_LSTM_DLQ_ENABLED", v)
        if v := env.get("RBA_LSTM_DLQ_BACKEND"):
            self.dlq.backend = v
        if v := env.get("RBA_LSTM_DLQ_PATH"):
            self.dlq.path = v
        if v := env.get("RBA_LSTM_DLQ_INDEX"):
            self.dlq.index = v
        return self

    def validate(self) -> WorkerConfig:
        """Fail-fast validation for TLS paths, ports, numeric ranges, and enums."""
        self.elastic.validate_tls()
        self.api.validate_tls()

        if not (1 <= self.api.port <= 65535):
            raise ValueError(f"api.port must be between 1 and 65535, got {self.api.port!r}.")
        if self.elastic.batch_size < 1:
            raise ValueError(f"elastic.batch_size must be >= 1, got {self.elastic.batch_size!r}.")
        if self.elastic.poll_interval_sec <= 0:
            raise ValueError(
                f"elastic.poll_interval_sec must be > 0, got {self.elastic.poll_interval_sec!r}."
            )
        if self.elastic.min_alert_tier not in _VALID_ALERT_TIERS:
            raise ValueError(
                f"elastic.min_alert_tier must be one of {_VALID_ALERT_TIERS}, got {self.elastic.min_alert_tier!r}."
            )

        if self.state.max_active_users < 1:
            raise ValueError(f"state.max_active_users must be >= 1, got {self.state.max_active_users!r}.")
        if self.state.flush_interval_sec <= 0:
            raise ValueError(
                f"state.flush_interval_sec must be > 0, got {self.state.flush_interval_sec!r}."
            )
        if self.state.idle_ttl_sec is not None and self.state.idle_ttl_sec <= 0:
            raise ValueError(f"state.idle_ttl_sec must be > 0 or None, got {self.state.idle_ttl_sec!r}.")

        if self.detector.seq_len < 1:
            raise ValueError(f"detector.seq_len must be >= 1, got {self.detector.seq_len!r}.")
        if self.detector.warmup_events < 1:
            raise ValueError(f"detector.warmup_events must be >= 1, got {self.detector.warmup_events!r}.")
        if self.detector.hidden_dim < 1:
            raise ValueError(f"detector.hidden_dim must be >= 1, got {self.detector.hidden_dim!r}.")
        if self.detector.num_layers < 1:
            raise ValueError(f"detector.num_layers must be >= 1, got {self.detector.num_layers!r}.")
        if self.detector.rnn_type not in _VALID_RNN_TYPES:
            raise ValueError(
                f"detector.rnn_type must be one of {_VALID_RNN_TYPES}, got {self.detector.rnn_type!r}."
            )
        if self.detector.sigma <= 0:
            raise ValueError(f"detector.sigma must be > 0, got {self.detector.sigma!r}.")
        if self.detector.scoring_mode not in _VALID_SCORING_MODES:
            raise ValueError(
                f"detector.scoring_mode must be one of {_VALID_SCORING_MODES}, got {self.detector.scoring_mode!r}."
            )
        if self.detector.out_of_order_policy not in _VALID_OUT_OF_ORDER_POLICIES:
            raise ValueError(
                f"detector.out_of_order_policy must be one of {_VALID_OUT_OF_ORDER_POLICIES}, "
                f"got {self.detector.out_of_order_policy!r}."
            )

        log_fmt = self.logging.format.strip().lower()
        if log_fmt not in _VALID_LOG_FORMATS:
            raise ValueError(
                f"logging.format must be one of {_VALID_LOG_FORMATS}, got {self.logging.format!r}."
            )
        log_level = logging.getLevelName(self.logging.level.strip().upper())
        if not isinstance(log_level, int):
            raise ValueError(f"Unsupported logging.level {self.logging.level!r}.")

        if self.dlq.backend not in _VALID_DLQ_BACKENDS:
            raise ValueError(
                f"dlq.backend must be one of {_VALID_DLQ_BACKENDS}, got {self.dlq.backend!r}."
            )
        if self.dlq.max_bytes < 1:
            raise ValueError(f"dlq.max_bytes must be >= 1, got {self.dlq.max_bytes!r}.")
        if self.dlq.backup_count < 0:
            raise ValueError(f"dlq.backup_count must be >= 0, got {self.dlq.backup_count!r}.")
        return self
