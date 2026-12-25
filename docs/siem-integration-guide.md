# SIEM Integration Guide

This guide explains how to connect `rba_lstm` to a SIEM (starting with **Elasticsearch + Kibana**, and extensible to **Splunk** or custom pipelines) as an on-prem, self-hosted **Python Sidecar Worker**.

## 1. Architecture Overview

`rba_lstm` runs alongside your SIEM rather than inside it (no JVM plugin):

1. **`EventSource`** (`core/siem/elastic_source.py`): Polls authentication events chronologically using Point-in-Time (`PIT`) + `search_after` (`@timestamp`, `_shard_doc`) with `bool.filter` (`track_total_hits=false`) and persists its cursor in `SQLiteCursorStore`.
2. **`DetectorManager` + `SQLiteStateStore`** (`core/siem/manager.py`, `core/siem/state_store.py`): Routes each event by `user_id` to an isolated `StreamingDetector` with LRU + idle-TTL eviction and `weights_only=True` SQLite checkpoints.
3. **`AlertSink`** (`core/siem/elastic_sink.py`): Bulk-indexes `SIEMAlert.to_ecs_dict()` into `rba-lstm-alerts` using deterministic `_id = event.event_id` and per-item retry on `429`/5xx.
4. **FastAPI Service** (`core/siem/api.py`): Exposes `/health`, `/metrics` (Prometheus), and `/feedback` for closed-loop SOC analyst verdicts.

## 2. Index & Schema Contract

- **Source Logs (Read):** `EventRecord.from_ecs_dict()` expects standard **ECS 8.11** authentication fields (`@timestamp`, `user.name` or `user.id`, `source.ip`, `source.geo.*`, `source.as.number`, `user_agent.*`, `event.outcome`). Missing optional fields fall back to safe defaults. For non-ECS indices, normalize fields via an Elasticsearch Ingest Pipeline or Field Aliases.
- **Alert Output (Write):** `rba_lstm` never mutates your raw log indices. It writes scored alerts to `rba-lstm-alerts` using an explicit mapping ([`deploy/elasticsearch/index-template.json`](../deploy/elasticsearch/index-template.json)) where `labels` uses `flattened` to prevent mapping explosion, paired with [`deploy/elasticsearch/ilm-policy.json`](../deploy/elasticsearch/ilm-policy.json).

## 3. Per-User Isolation & Feature Selection

- **Entity Isolation:** `DetectorManager` maintains one independent `StreamingDetector` per `user_id` (`user.name` / `user.id`), so one user's behavior never pollutes another's baseline.
- **Capability-Gated Features:** `CausalStreamState` (`core/features/engine.py`) activates causal feature packs (`t' < t`, zero label leakage) based on available columns:
  - `temporal`: circular hour/weekday sin-cos, `causal_hour_zscore`, `log_time_delta`, `event_count_1h/24h`
  - `ip`: `is_private_ip` (RFC1918/CGNAT/IPv6), `is_new_ip_subnet_16`, `hist_freq_ip_subnet_16`
  - `geo`: `fast_country_switch`, `country_changed`, `is_new_country`, `distinct_country_24h`
  - `outcome`: `prev_failed`, `recent_fail_rate`, `log_failed_count_1h/24h`
  - `user_agent`: `is_legacy_or_auto_ua`, `is_new_browser_family`, `is_new_os_family` + categorical embeddings.

## 4. How Anomalies Are Detected

1. **Cold-Start Warmup:** The first `warmup_events` (default `30`) clean events fit the user's `StandardScaler`, categorical vocabulary, and PyTorch LSTM/GRU Autoencoder.
2. **Prequential Test-Then-Train:** Each incoming event is scored **before** any weight update (`MSE` or `Mahalanobis` reconstruction error).
3. **4-Tier RBA Decision (`ALLOW` / `MFA` / `ALERT` / `BLOCK`):** Combines ML sigma/percentile thresholds with post-inference semantic rules (`final_tier = max(ml_tier, rule_tier)`), emitting top-3 contributing features (`top_reasons`).
4. **Poison-Resistant Continual Learning:** Only `ALLOW` events enter the replay buffer; EWMA drift detection + anchor windows + slow-weight L2 regularization adapt to benign drift without forgetting.

## 5. Connecting to Elasticsearch

For a guided, script-automated 4-step walkthrough against any existing ELK stack, see [**ELK Quickstart**](elk-quickstart.md).

### Option A — Automated 4-Step Demo (Existing ES + Kibana)

```bash
uv run python deploy/scripts/run_elk_demo.py --env-file elastic/elastic-start-local/.env
```

Or run each step individually:

```bash
uv run python deploy/scripts/setup_elasticsearch.py --env-file elastic/elastic-start-local/.env
uv run python deploy/scripts/setup_kibana.py --env-file elastic/elastic-start-local/.env
uv run python deploy/scripts/seed_sample_events.py --env-file elastic/elastic-start-local/.env
uv run python deploy/scripts/run_demo_detection.py --env-file elastic/elastic-start-local/.env --reset-state
uv run python deploy/scripts/analyze_results.py --env-file elastic/elastic-start-local/.env
```

### Option B — Local Docker Compose Stack

```bash
docker compose up --build -d
uv run python deploy/scripts/seed_sample_events.py --es-url http://localhost:9200 --index logs-auth-default
curl http://localhost:8080/health
```

### Option C — Existing Self-Managed / On-Prem Production Worker

Configure [`deploy/worker.yaml`](../deploy/worker.yaml) or override via `RBA_LSTM_*` environment variables (`.env.example`):

```bash
export RBA_LSTM_ES_URL="https://es.corp.local:9200"
export RBA_LSTM_ES_API_KEY="<your-api-key>"   # or RBA_LSTM_ES_USERNAME + RBA_LSTM_ES_PASSWORD
export RBA_LSTM_SOURCE_INDEX="logs-auth-*"
export RBA_LSTM_ALERT_INDEX="rba-lstm-alerts"

uv run rba-lstm worker --config deploy/worker.yaml --ensure-template
```

> **Version note:** Align the `elasticsearch` Python client major version with your cluster (ES 8.x → `elasticsearch>=8.15,<9`; ES 9.x → `elasticsearch>=9`).

## 6. Kibana Setup & Operations API

- **Kibana (automated):** Run `uv run python deploy/scripts/setup_kibana.py --env-file <path>` to idempotently import [`deploy/kibana/dashboard.ndjson`](../deploy/kibana/dashboard.ndjson) (Data View `rba-lstm-alerts-dataview`, Discover search `rba-lstm-alerts-search`, Dashboard `rba-lstm-soc-overview`) and upsert [`deploy/kibana/detection-rule.json`](../deploy/kibana/detection-rule.json) (Security Detection Rule for `ALERT`/`BLOCK`).
- **Health & Metrics:** `GET /health` and `GET /metrics` (Prometheus text format).
- **SOC Analyst Feedback:** `rba-lstm worker` binds to `127.0.0.1` by default and refuses non-loopback binds without `RBA_LSTM_API_TOKEN` / `api.token`:
  ```bash
  curl -X POST http://127.0.0.1:8080/feedback \
    -H "Authorization: Bearer $RBA_LSTM_API_TOKEN" \
    -H "Content-Type: application/json" \
    -d '{"user_id": "alice", "event_index": 42, "tag": "false_positive"}'
  ```
  Valid tags: `false_positive`, `false_negative`, `default`. Evicted users are automatically reloaded from `SQLiteStateStore` and persisted after update.

## 7. Extending to Splunk or Custom SIEMs

Implement the `EventSource` and `AlertSink` protocols (`core/siem/adapters.py`) using `EventRecord.from_splunk_dict()` and `SIEMAlert.to_splunk_hec_dict()` (`core/siem/schema.py`). `DetectorManager` and `StreamingDetector` remain unchanged.


## Bidirectional Post-Inference Rules & Scheduled Annotations
- `CustomRuleSpec` (`core/schema.py`, `core/decision.py`) supports `action` (`"escalate" | "suppress" | "cap_tier" | "skip_model_update"`), `max_tier`, and `RuleCondition` operators `in`, `not_in`, and `cidr_match` while preserving `ml_tier`, `suppressed`, and `suppressed_by` for auditability.
- `AnnotationSpec` supports time-bounded travel, maintenance, and pen-test windows attached to `SIEMAlert.annotations`.
