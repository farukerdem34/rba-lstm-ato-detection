# Elasticsearch Sidecar Worker (`rba-lstm worker`)

`rba_lstm` integrates with Elasticsearch 8.x/9.x as a stateless-API, SQLite-backed **Python Sidecar Worker** (`core/siem/worker.py`) rather than a JVM plugin.

## Architecture

1. **`ElasticsearchEventSource` (`core/siem/elastic_source.py`):** Polls authentication indices using `bool.filter` (`track_total_hits=False`), Point-in-Time (`PIT`), and `search_after` (`@timestamp` + `_shard_doc`), persisting the cursor in `SQLiteCursorStore`.
2. **`DetectorManager` + `SQLiteStateStore` (`core/siem/manager.py`, `core/siem/state_store.py`):** Routes events per `user_id` with LRU + idle-TTL eviction and `weights_only=True` checkpoints.
3. **`ElasticsearchAlertSink` (`core/siem/elastic_sink.py`):** Bulk-indexes `SIEMAlert.to_ecs_dict()` with deterministic `_id = event.event_id`, retrying only transient `429`/5xx items.
4. **FastAPI Service (`core/siem/api.py`):** Exposes `GET /health`, `GET /metrics` (Prometheus), and `POST /feedback` (`default`, `false_positive`, `false_negative`).

## Quickstart (Existing ELK Stack)

See [**ELK Quickstart (4-Step Automated Guide)**](elk-quickstart.md) for the full walkthrough, or run the one-shot orchestrator:

```bash
uv run python deploy/scripts/run_elk_demo.py --env-file elastic/elastic-start-local/.env
```

Or with Docker Compose:

```bash
docker compose up --build -d
uv run python deploy/scripts/seed_sample_events.py --es-url http://localhost:9200 --index logs-auth-default
curl http://localhost:8080/health
```

## Live Elasticsearch & Kibana 9.6.0 Verification

Verified against Elasticsearch `9.6.0` + Kibana `9.6.0` (`elastic-start-local`):
- [x] Basic auth and API key authentication against `/_cluster/health`.
- [x] `setup_elasticsearch.py` provisions `rba-lstm-alerts-policy` and strict `rba-lstm-alerts-template`.
- [x] `setup_kibana.py` idempotently imports `rba-lstm-alerts-dataview`, `rba-lstm-alerts-search`, `rba-lstm-soc-overview`, and upserts the Security detection rule.
- [x] `seed_sample_events.py` + `SIEMWorker` bulk-indexes ECS `record` and `bucket` rollup documents with zero strict-mapping rejections.
- [x] `/health`, `/feedback`, and `/metrics` (`rba_lstm_feedback_total`) verified via ASGI.


## Strict ECS Schema Alignment & Kibana Dynamic Mapping
- **ECS 8.11 Compatible-First Model (`core/ecs.py`)**: All `EventRecord`, `SIEMAlert`, and `BucketRollupAggregator` outputs are backed by typed `ECSDocument` dataclasses covering every section of the Elastic Security SIEM field reference (`@timestamp`, `ecs.version`, `event.kind`, `event.category`, `event.type`, `user`, `related`, `source`, `destination`, `host`, `cloud`, `user_agent`, `network`, `dns`, `http`, `url`, `tls`, `process`, `file`, `rule`, `agent`, `message`, `tags`, `labels`).
- **Strict Mapping Alignment (`deploy/elasticsearch/index-template.json`)**: Maps all standard ECS SIEM fields (including `source.as.number`/`destination.as.number` as `long`, `geo.location` as `geo_point`, `labels` as `flattened`) alongside slimmed ML-only `anomaly_engine.*` fields (`top_reasons`, `result_type`, `suppressed`, `suppressed_by`, `annotations`, `influencers`, `record_count`, etc.) under `"dynamic": "strict"`. Non-ECS top-level `entity` and duplicated `anomaly_engine.{fields,metadata,inference_ms,normalized_score,bucket_start,bucket_end}` have been removed.
- **Dynamic Kibana Severity (`deploy/kibana/detection-rule.json`)**: Queries standard ECS fields (`event.module`, `event.kind`, `event.code`) with `risk_score_mapping` (`event.risk_score`) and `severity_mapping` (`event.code`: `ALERT` -> `high`, `BLOCK` -> `critical`).
- **Bucket Rollup (`BucketRollupAggregator`)**: Optional `enable_bucket_rollup` in `ElasticsearchAlertSink` rolls up `record` alerts into ECS `bucket` summary documents using `event.start`/`event.end`/`event.duration`/`event.risk_score_norm`.

## Enterprise Security & Hygiene

### Mutual TLS (mTLS)
- **Elasticsearch Client (`elastic.*`):** Supports `ca_certs`, `client_cert`, `client_key`, and `ssl_assert_fingerprint` (env vars: `RBA_LSTM_ES_CA_CERTS`, `RBA_LSTM_ES_CLIENT_CERT`, `RBA_LSTM_ES_CLIENT_KEY`, `RBA_LSTM_ES_SSL_FINGERPRINT`). Validation fails fast if `client_cert`/`client_key` are mismatched or any file path is missing.
- **Worker FastAPI Server (`api.*`):** Binds to `127.0.0.1` by default and refuses non-loopback binds without `api.token` / `RBA_LSTM_API_TOKEN`. Supports `ssl_certfile`, `ssl_keyfile`, `ssl_ca_certs`, and `require_client_cert` (sets `ssl.CERT_REQUIRED` in `uvicorn.run`). Env vars: `RBA_LSTM_API_SSL_CERTFILE`, `RBA_LSTM_API_SSL_KEYFILE`, `RBA_LSTM_API_SSL_CA_CERTS`, `RBA_LSTM_API_REQUIRE_CLIENT_CERT`.

### Structured JSON Logging & Secret Redaction
- Set `logging.format: "json"` (`RBA_LSTM_LOG_FORMAT=json`) and `logging.level` (`RBA_LSTM_LOG_LEVEL`) to emit UTC ISO-8601 JSON log lines (`timestamp`, `level`, `logger`, `message`, optional `extra`/`exception`).
- Sensitive keys (`api_key`, `password`, `token`, `authorization`, `secret`) and inline auth headers (`Bearer ...`, `ApiKey ...`, `Basic ...`) are automatically redacted.

### Dead-Letter Queue (DLQ)
- Enable with `dlq.enabled: true` (`RBA_LSTM_DLQ_ENABLED=true`). Backends (`RBA_LSTM_DLQ_BACKEND`):
  - `jsonl` (default): Thread-safe rotating append-only file (`path`, `max_bytes`, `backup_count`, `RBA_LSTM_DLQ_PATH`).
  - `elasticsearch`: Indexes into a dedicated index (default `rba-lstm-dlq`, `RBA_LSTM_DLQ_INDEX`) with stringified `raw_payload` to prevent strict-mapping rejections.
- Captures malformed ECS documents (`stage="source_parse"`) and permanently rejected alert bulk writes (`stage="sink_bulk"`). Counted in `/health` (`dlq_written_total`) and `/metrics` (`rba_lstm_dlq_written_total`).

### SOC Source Drill-Down Labels
- `ElasticsearchEventSource.poll_batch()` preserves each hit's originating `_index` and `_id` under `labels.source_index` and `labels.source_doc_id` (without overwriting existing labels) so analysts can pivot from an alert straight back to the source document. `labels` is mapped as `flattened` in `deploy/elasticsearch/index-template.json`.
