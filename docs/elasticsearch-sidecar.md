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
