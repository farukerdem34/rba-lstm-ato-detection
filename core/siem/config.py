"""YAML/JSON/ENV configuration dataclasses for the rba_lstm SIEM sidecar worker (P1.3)."""

from __future__ import annotations

import json
import os
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _validate_file_exists(label: str, path: str | None) -> None:
    if path and not Path(path).is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")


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
        return cls(
            elastic=ElasticConfig(**(raw.get("elastic") or {})),
            state=StateConfig(**(raw.get("state") or {})),
            detector=DetectorConfig(**(raw.get("detector") or {})),
            api=ApiConfig(**(raw.get("api") or {})),
            logging=LoggingConfig(**(raw.get("logging") or {})),
            dlq=DlqConfig(**(raw.get("dlq") or {})),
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
            self.elastic.verify_certs = v.lower() in ("1", "true", "yes")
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
            self.elastic.poll_interval_sec = float(v)
        if v := env.get("RBA_LSTM_MIN_ALERT_TIER"):
            self.elastic.min_alert_tier = v
        if v := env.get("RBA_LSTM_STATE_DB"):
            self.state.db_path = v
        if v := env.get("RBA_LSTM_MAX_ACTIVE_USERS"):
            self.state.max_active_users = int(v)
        if v := env.get("RBA_LSTM_API_HOST"):
            self.api.host = v
        if v := env.get("RBA_LSTM_API_PORT"):
            self.api.port = int(v)
        if v := env.get("RBA_LSTM_API_TOKEN"):
            self.api.token = v
        if v := env.get("RBA_LSTM_API_SSL_CERTFILE"):
            self.api.ssl_certfile = v
        if v := env.get("RBA_LSTM_API_SSL_KEYFILE"):
            self.api.ssl_keyfile = v
        if v := env.get("RBA_LSTM_API_SSL_CA_CERTS"):
            self.api.ssl_ca_certs = v
        if v := env.get("RBA_LSTM_API_REQUIRE_CLIENT_CERT"):
            self.api.require_client_cert = v.lower() in ("1", "true", "yes")
        if v := env.get("RBA_LSTM_LOG_FORMAT"):
            self.logging.format = v
        if v := env.get("RBA_LSTM_LOG_LEVEL"):
            self.logging.level = v
        if v := env.get("RBA_LSTM_DLQ_ENABLED"):
            self.dlq.enabled = v.lower() in ("1", "true", "yes")
        if v := env.get("RBA_LSTM_DLQ_BACKEND"):
            self.dlq.backend = v
        if v := env.get("RBA_LSTM_DLQ_PATH"):
            self.dlq.path = v
        if v := env.get("RBA_LSTM_DLQ_INDEX"):
            self.dlq.index = v
        return self
