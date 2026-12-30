"""Pure-Python live Elasticsearch SIEM session helpers (zero UI/CLI dependencies)."""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

from core.features.parsing import parse_timestamp_value
from core.presets import ecs_auth_profile
from core.schema import DatasetProfile
from core.siem.adapters import AlertSink, AnomalyInjectorFactory, InMemorySink
from core.siem.config import ElasticConfig, WorkerConfig
from core.siem.elastic_sink import ElasticsearchAlertSink
from core.siem.elastic_source import ElasticsearchEventSource, SQLiteCursorStore
from core.siem.schema import EventRecord, SIEMAlert
from core.siem.state_store import SQLiteStateStore
from core.siem.worker import SIEMWorker

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _remove_sqlite_files(db_path: str | Path) -> None:
    base = Path(db_path)
    for suffix in ("", "-shm", "-wal"):
        candidate = Path(f"{base}{suffix}")
        if candidate.exists():
            candidate.unlink()


def parse_env_file(path: str | Path) -> dict[str, str]:
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(f"Env file not found: {env_path}")

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            return values.get(var_name) or os.environ.get(var_name, "")

        values[key] = _VAR_RE.sub(_replace, val)
    return values


_parse_env_file = parse_env_file


def _lookup_env(env_map: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        val = env_map.get(key)
        if val:
            return val
    for key in keys:
        val = os.environ.get(key)
        if val:
            return val
    return None


def load_elastic_env_file(path: str | Path) -> dict[str, Any]:
    """Load Elasticsearch & Kibana connection settings from a ``.env`` file.

    Supports both ``RBA_LSTM_ES_*`` and ``ES_LOCAL_*`` naming conventions as well
    as simple ``${VAR}`` interpolation.
    """
    env_map = _parse_env_file(path)

    es_url = _lookup_env(env_map, "RBA_LSTM_ES_URL", "ES_LOCAL_URL")
    if not es_url:
        es_port = _lookup_env(env_map, "ES_LOCAL_PORT")
        es_url = f"http://localhost:{es_port}" if es_port else "http://localhost:9200"

    kibana_url = _lookup_env(env_map, "RBA_LSTM_KIBANA_URL")
    if not kibana_url:
        kibana_port = _lookup_env(env_map, "KIBANA_LOCAL_PORT")
        kibana_url = f"http://localhost:{kibana_port}" if kibana_port else "http://localhost:5601"

    api_key = _lookup_env(env_map, "RBA_LSTM_ES_API_KEY", "ES_LOCAL_API_KEY")
    password = _lookup_env(env_map, "RBA_LSTM_ES_PASSWORD", "ES_LOCAL_PASSWORD")
    username = _lookup_env(env_map, "RBA_LSTM_ES_USERNAME")
    if password and not username:
        username = "elastic"

    verify_raw = _lookup_env(env_map, "RBA_LSTM_ES_VERIFY_CERTS")
    verify_certs = verify_raw.lower() not in ("0", "false", "no") if verify_raw is not None else True

    return {
        "url": es_url.rstrip("/"),
        "kibana_url": kibana_url.rstrip("/"),
        "api_key": api_key,
        "username": username,
        "password": password,
        "verify_certs": verify_certs,
        "source_index": _lookup_env(env_map, "RBA_LSTM_SOURCE_INDEX") or "rba-lstm-demo-auth",
        "alert_index": _lookup_env(env_map, "RBA_LSTM_ALERT_INDEX") or "rba-lstm-alerts",
    }


def normalize_api_key(raw: str | None) -> str | tuple[str, str] | None:
    """Normalize an Elasticsearch API key for ``elasticsearch-py``.

    Accepts base64 encoded keys (with or without a leading ``"ApiKey "`` prefix)
    as well as raw ``"id:api_key"`` pairs (returned as a 2-tuple).
    """
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.lower().startswith("apikey "):
        cleaned = cleaned[7:].strip()
    if not cleaned:
        return None
    if ":" in cleaned:
        key_id, secret = cleaned.split(":", 1)
        if key_id.strip() and secret.strip():
            return (key_id.strip(), secret.strip())
    return cleaned


def format_elasticsearch_error(exc: Exception) -> str:
    """Format an Elasticsearch client error with ``additional_unsuccessful_credentials`` if present."""
    base = str(exc)
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return base
    err = body.get("error")
    if not isinstance(err, dict):
        return base
    detail = err.get("additional_unsuccessful_credentials")
    if not detail:
        causes = err.get("root_cause")
        if isinstance(causes, list) and causes and isinstance(causes[0], dict):
            detail = causes[0].get("additional_unsuccessful_credentials")
    if detail and str(detail) not in base:
        return f"{base} — {detail}"
    return base


def build_elasticsearch_client(cfg: ElasticConfig) -> Any:
    """Create a lazy-imported Elasticsearch client from an ``ElasticConfig``."""
    cfg.validate_tls()
    try:
        from elasticsearch import Elasticsearch
    except ImportError as exc:
        raise RuntimeError(
            "The 'elasticsearch' package is required for live Elasticsearch mode. "
            "Install it with: uv sync --extra elastic"
        ) from exc

    kwargs: dict[str, Any] = {"verify_certs": bool(cfg.verify_certs)}
    if cfg.ca_certs:
        kwargs["ca_certs"] = cfg.ca_certs
    if cfg.client_cert:
        kwargs["client_cert"] = cfg.client_cert
    if cfg.client_key:
        kwargs["client_key"] = cfg.client_key
    if cfg.ssl_assert_fingerprint:
        kwargs["ssl_assert_fingerprint"] = cfg.ssl_assert_fingerprint
    norm_key = normalize_api_key(cfg.api_key)
    if norm_key:
        kwargs["api_key"] = norm_key
    elif cfg.password:
        kwargs["basic_auth"] = (cfg.username or "elastic", cfg.password)
    return Elasticsearch(cfg.url, **kwargs)


def _is_not_found_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return "index_not_found_exception" in msg or "no such index" in msg


def _safe_index_count(client: Any, index: str) -> tuple[bool, int]:
    try:
        resp = client.count(index=index)
        return True, int(resp.get("count", 0))
    except Exception as exc:
        if _is_not_found_error(exc):
            return False, 0
        raise


def test_elasticsearch_connection(
    cfg: ElasticConfig,
    *,
    client: Any | None = None,
) -> dict[str, Any]:
    """Verify cluster connectivity and report version, health, and index doc counts."""
    owns_client = client is None
    es = client if client is not None else build_elasticsearch_client(cfg)
    try:
        info = es.info()
        health = es.cluster.health()
        src_exists, src_count = _safe_index_count(es, cfg.source_index)
        alert_exists, alert_count = _safe_index_count(es, cfg.alert_index)
        version_obj = info.get("version") or {}
        version = version_obj.get("number", "unknown") if isinstance(version_obj, dict) else str(version_obj)
        return {
            "ok": True,
            "cluster_name": str(info.get("cluster_name", "")),
            "version": str(version),
            "status": str(health.get("status", "unknown")),
            "number_of_nodes": int(health.get("number_of_nodes", 0)),
            "source_index_exists": src_exists,
            "source_doc_count": src_count,
            "alert_index_exists": alert_exists,
            "alert_doc_count": alert_count,
        }
    finally:
        if owns_client and hasattr(es, "close"):
            with contextlib.suppress(Exception):
                es.close()


def provision_elasticsearch_assets(
    cfg: ElasticConfig,
    *,
    client: Any | None = None,
) -> dict[str, Any]:
    """Idempotently provision ILM policy and strict ECS index template."""
    owns_client = client is None
    es = client if client is not None else build_elasticsearch_client(cfg)
    try:
        sink = ElasticsearchAlertSink(
            index=cfg.alert_index,
            client=es,
            profile=ecs_auth_profile(),
            min_tier=cfg.min_alert_tier,
            batch_size=cfg.batch_size,
        )
        sink.ensure_ilm_policy()
        sink.ensure_index_template()
        return {
            "ok": True,
            "ilm_policy": "rba-lstm-alerts-policy",
            "index_template": "rba-lstm-alerts-template",
            "alert_index": cfg.alert_index,
        }
    finally:
        if owns_client and hasattr(es, "close"):
            with contextlib.suppress(Exception):
                es.close()


class CompositeAlertSink:
    """AlertSink fan-out forwarding emitted alerts to multiple sinks."""

    def __init__(self, sinks: Sequence[AlertSink]) -> None:
        self.sinks: list[AlertSink] = list(sinks)

    def emit(self, alert: SIEMAlert) -> None:
        for sink in self.sinks:
            sink.emit(alert)

    def flush(self) -> None:
        for sink in self.sinks:
            sink.flush()

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()


def derive_write_index(index_pattern: str) -> str:
    """Convert an index pattern (e.g. ``logs-auth-*``) to a concrete writable index name."""
    cleaned = index_pattern.strip()
    if "*" not in cleaned and "?" not in cleaned:
        return cleaned
    concrete = re.sub(r"\*+", "default", cleaned).replace("?", "x")
    return concrete.strip("-") or "rba-lstm-demo-auth"


def dataframe_to_event_records(
    df: pl.DataFrame,
    profile: DatasetProfile,
    *,
    entity_id: str | None = None,
    source: str = "synthetic",
    align_to_now: bool = True,
) -> list[EventRecord]:
    """Convert a Polars DataFrame into ECS-ready ``EventRecord`` objects ordered by timestamp."""
    if df.is_empty():
        return []
    sorted_df = df.sort(profile.timestamp_col) if profile.timestamp_col in df.columns else df
    rows = sorted_df.to_dicts()
    if align_to_now and profile.timestamp_col in sorted_df.columns:
        parsed_ts = [
            parse_timestamp_value(row[profile.timestamp_col], profile.timestamp_format)
            for row in rows
        ]
        shift = datetime.now(UTC).replace(tzinfo=None) - parsed_ts[-1]
        for row, ts in zip(rows, parsed_ts, strict=True):
            row[profile.timestamp_col] = ts + shift
    return [
        EventRecord.from_row(row, profile, entity_id=entity_id, source=source)
        for row in rows
    ]


def bulk_index_event_records(
    client: Any,
    events: Sequence[EventRecord],
    *,
    profile: DatasetProfile,
    index: str,
    batch_size: int = 500,
) -> int:
    """Bulk-index ``EventRecord`` objects into Elasticsearch in chunks as strict ECS JSON."""
    if not events:
        return 0
    target_index = index.strip()
    op_name = "create" if target_index.startswith("logs-") else "index"
    chunk_size = max(1, int(batch_size))
    total = len(events)

    for start in range(0, total, chunk_size):
        chunk = events[start : start + chunk_size]
        ops: list[dict[str, Any]] = []
        for ev in chunk:
            doc = ev.to_ecs_dict(profile=profile)
            ops.append({op_name: {"_index": target_index, "_id": str(ev.event_id)}})
            ops.append(doc)
        is_last = start + chunk_size >= total
        resp = client.bulk(operations=ops, refresh="wait_for" if is_last else None)
        if resp.get("errors"):
            items = resp.get("items", [])
            failed = sum(
                1
                for item in items
                if int(next(iter(item.values())).get("status", 200)) >= 300
            )
            if failed:
                first_err = next(
                    (
                        next(iter(item.values())).get("error")
                        for item in items
                        if int(next(iter(item.values())).get("status", 200)) >= 300
                    ),
                    "unknown bulk error",
                )
                raise RuntimeError(f"Bulk inject failed for {failed}/{len(chunk)} event(s): {first_err}")
    return total


def index_dataframe_to_elasticsearch(
    df: pl.DataFrame,
    profile: DatasetProfile,
    cfg: ElasticConfig,
    *,
    target_index: str | None = None,
    entity_id: str | None = None,
    align_to_now: bool = True,
    batch_size: int = 500,
    client: Any | None = None,
) -> dict[str, Any]:
    """Serialize a Polars DataFrame to ECS documents and bulk-index them into Elasticsearch."""
    index = (target_index or derive_write_index(cfg.source_index)).strip()
    records = dataframe_to_event_records(
        df,
        profile,
        entity_id=entity_id,
        source="synthetic",
        align_to_now=align_to_now,
    )
    resolved_entity_id = entity_id or (records[0].entity_id if records else "")
    if not records:
        return {"indexed": 0, "index": index, "entity_id": resolved_entity_id}

    owns_client = client is None
    es = client if client is not None else build_elasticsearch_client(cfg)
    try:
        count = bulk_index_event_records(
            es,
            records,
            profile=profile,
            index=index,
            batch_size=batch_size,
        )
        return {"indexed": count, "index": index, "entity_id": resolved_entity_id}
    finally:
        if owns_client and hasattr(es, "close"):
            with contextlib.suppress(Exception):
                es.close()


class LiveElasticSession:
    """Interactive live Elasticsearch SIEM session wrapping ``SIEMWorker`` and UI state."""

    def __init__(
        self,
        config: WorkerConfig,
        *,
        max_memory_events: int = 5000,
        reset_state: bool = False,
        ensure_template: bool = True,
        filter_auth_category: bool = True,
        enable_bucket_rollup: bool = False,
        client: Any | None = None,
        profile: DatasetProfile | None = None,
    ) -> None:
        self.config = config
        self.profile = profile or ecs_auth_profile()
        self.filter_auth_category = bool(filter_auth_category)
        self.enable_bucket_rollup = bool(enable_bucket_rollup)
        self.last_error: str | None = None
        self._closed = False

        if reset_state and config.state.db_path != ":memory:":
            _remove_sqlite_files(config.state.db_path)

        self.cursor_store: SQLiteCursorStore | None = None
        self.state_store: SQLiteStateStore | None = None
        self.source: ElasticsearchEventSource | None = None
        self.es_sink: ElasticsearchAlertSink | None = None
        self._client: Any | None = None
        self._owns_client = False

        try:
            if client is not None:
                self._client = client
                self._owns_client = False
            else:
                self._client = build_elasticsearch_client(config.elastic)
                self._owns_client = True

            self.cursor_store = SQLiteCursorStore(config.state.db_path)
            self.state_store = SQLiteStateStore(config.state.db_path)

            query_filter = (
                [{"term": {"event.category": "authentication"}}]
                if self.filter_auth_category
                else []
            )
            self.source = ElasticsearchEventSource(
                index=config.elastic.source_index,
                client=self._client,
                batch_size=config.elastic.batch_size,
                pit_keep_alive=config.elastic.pit_keep_alive,
                query_filter=query_filter,
                cursor_store=self.cursor_store,
                auto_commit=False,
            )
            self.es_sink = ElasticsearchAlertSink(
                index=config.elastic.alert_index,
                client=self._client,
                profile=self.profile,
                min_tier=config.elastic.min_alert_tier,
                batch_size=config.elastic.batch_size,
                enable_bucket_rollup=self.enable_bucket_rollup,
            )
            self.mem_sink = InMemorySink(max_events=max_memory_events)
            self.composite_sink = CompositeAlertSink([self.es_sink, self.mem_sink])

            if ensure_template:
                self.es_sink.ensure_ilm_policy()
                self.es_sink.ensure_index_template()

            self.worker = SIEMWorker(
                config,
                source=self.source,
                sink=self.composite_sink,
                state_store=self.state_store,
                profile=self.profile,
            )
        except Exception:
            for obj in (self.es_sink, self.source, self.cursor_store, self.state_store):
                if obj is not None and hasattr(obj, "close"):
                    with contextlib.suppress(Exception):
                        obj.close()
            if self._owns_client and self._client is not None and hasattr(self._client, "close"):
                with contextlib.suppress(Exception):
                    self._client.close()
            raise

    def poll_once(self) -> dict[str, Any]:
        """Run one poll-score-index cycle, capturing ES errors instead of crashing the UI."""
        try:
            res = self.worker.run_once()
            self.last_error = None
            return res
        except Exception as exc:
            self.last_error = str(exc)
            return {
                "processed": 0,
                "duplicates_skipped": 0,
                "emitted": 0,
                "error": str(exc),
            }

    def update_detector_config(
        self,
        *,
        sigma: float,
        scoring_mode: str,
        enable_rule_escalation: bool,
        adaptive_threshold: bool,
    ) -> None:
        """Update detector kwargs for new users and live-configure all active user detectors."""
        self.worker.manager.configure_all(
            sigma=float(sigma),
            scoring_mode=str(scoring_mode),
            enable_rule_escalation=bool(enable_rule_escalation),
            adaptive_threshold=bool(adaptive_threshold),
        )

    def inject_events_to_source(
        self,
        events: Sequence[EventRecord],
        *,
        target_index: str | None = None,
    ) -> int:
        """Serialize ECS events and bulk-index them directly into the Elasticsearch source index."""
        if not events:
            return 0
        index = (target_index or derive_write_index(self.config.elastic.source_index)).strip()
        return bulk_index_event_records(
            self._client,
            events,
            profile=self.profile,
            index=index,
            batch_size=max(200, int(self.config.elastic.batch_size)),
        )

    def seed_synthetic_entity_to_source(
        self,
        user_id: str = "demo_user_00",
        num_events: int = 60,
        scenario: str | None = None,
        synthesizer: str = "heuristic",
        seed: int = 42,
        sdv_epochs: int = 30,
        evaluate_sdv: bool = True,
        align_to_now: bool = True,
        target_index: str | None = None,
    ) -> dict[str, Any]:
        """Generate a synthetic entity via ``core.synthetic`` and bulk-index it into Elasticsearch."""
        from core.synthetic import available_synthetic_scenarios, generate_synthetic_entity

        avail = available_synthetic_scenarios(self.profile)
        chosen_scenario = scenario or avail[0]
        uid = (user_id or "demo_user_00").strip()
        index = (target_index or derive_write_index(self.config.elastic.source_index)).strip()

        df, _, sdv_report = generate_synthetic_entity(
            self.profile,
            num_events=int(num_events),
            scenario=chosen_scenario,
            entity_id=uid,
            seed=int(seed),
            synthesizer=synthesizer,
            sdv_epochs=int(sdv_epochs),
            evaluate_sdv=evaluate_sdv,
            save_parquet=False,
        )
        records = dataframe_to_event_records(
            df,
            self.profile,
            entity_id=uid,
            source="synthetic",
            align_to_now=align_to_now,
        )
        indexed = self.inject_events_to_source(records, target_index=index)
        return {
            "indexed": indexed,
            "index": index,
            "user_id": uid,
            "scenario": chosen_scenario,
            "synthesizer": synthesizer,
            "sdv_report": sdv_report,
        }

    def submit_feedback(self, user_id: str, event_index: int, tag: str) -> dict[str, Any]:
        """Apply closed-loop SOC feedback to a user's detector and update the matching in-memory alert."""
        uid = str(user_id)
        idx = int(event_index)
        result = self.worker.submit_feedback(uid, idx, str(tag))
        applied_tag = result["tag"]
        for i in range(len(self.mem_sink.alerts) - 1, -1, -1):
            alert = self.mem_sink.alerts[i]
            if str(alert.event.entity_id) == uid and alert.event_index == idx:
                self.mem_sink.alerts[i] = replace(alert, analyst_tag=applied_tag)
                break
        return result

    def active_users(self) -> list[str]:
        """Return currently active user IDs in sorted order."""
        mgr = self.worker.manager
        with mgr._registry_lock:  # noqa: SLF001
            return sorted(str(uid) for uid in mgr._entries)  # noqa: SLF001

    def status_snapshot(self) -> dict[str, Any]:
        """Return combined worker, sink, and source status metrics."""
        snap = self.worker.health_snapshot()
        snap["indexed_docs"] = int(self.es_sink.indexed_docs)
        snap["failed_docs"] = int(self.es_sink.failed_docs)
        snap["malformed_hits"] = int(self.source.malformed_hits)
        snap["last_error"] = self.last_error
        return snap

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self.worker.shutdown()
        with contextlib.suppress(Exception):
            self.es_sink.close()
        with contextlib.suppress(Exception):
            self.source.close()
        with contextlib.suppress(Exception):
            self.cursor_store.close()
        with contextlib.suppress(Exception):
            self.state_store.close()
        if self._owns_client and hasattr(self._client, "close"):
            with contextlib.suppress(Exception):
                self._client.close()
