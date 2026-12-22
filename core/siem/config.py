"""YAML/JSON/ENV configuration dataclasses for the rba_lstm SIEM sidecar worker (P1.3)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ElasticConfig:
    url: str = "http://localhost:9200"
    api_key: str | None = None
    username: str | None = None
    password: str | None = None
    verify_certs: bool = True
    source_index: str = "logs-auth-*"
    alert_index: str = "rba-lstm-alerts"
    batch_size: int = 200
    poll_interval_sec: float = 2.0
    pit_keep_alive: str = "5m"
    min_alert_tier: str = "ALLOW"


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


@dataclass
class WorkerConfig:
    elastic: ElasticConfig = field(default_factory=ElasticConfig)
    state: StateConfig = field(default_factory=StateConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    api: ApiConfig = field(default_factory=ApiConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WorkerConfig:
        return cls(
            elastic=ElasticConfig(**(raw.get("elastic") or {})),
            state=StateConfig(**(raw.get("state") or {})),
            detector=DetectorConfig(**(raw.get("detector") or {})),
            api=ApiConfig(**(raw.get("api") or {})),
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
        return self
