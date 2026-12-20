# Elasticsearch Sidecar Worker (`rba-lstm worker`)

`rba_lstm` integrates with Elasticsearch 8.x/9.x as a stateless-API, SQLite-backed **Python Sidecar Worker** (`core/siem/worker.py`) rather than a JVM plugin.

## Architecture

1. **`ElasticsearchEventSource` (`core/siem/elastic_source.py`):** Polls authentication indices using `bool.filter` (`track_total_hits=False`), Point-in-Time (`PIT`), and `search_after` (`@timestamp` + `_shard_doc`), persisting the cursor in `SQLiteCursorStore`.
2. **`DetectorManager` + `SQLiteStateStore` (`core/siem/manager.py`, `core/siem/state_store.py`):** Routes events per `user_id` with LRU + idle-TTL eviction and `weights_only=True` checkpoints.
3. **`ElasticsearchAlertSink` (`core/siem/elastic_sink.py`):** Bulk-indexes `SIEMAlert.to_ecs_dict()` with deterministic `_id = event.event_id`, retrying only transient `429`/5xx items.
4. **FastAPI Service (`core/siem/api.py`):** Exposes `GET /health`, `GET /metrics` (Prometheus), and `POST /feedback` (`default`, `false_positive`, `false_negative`).

## Quickstart (Docker Compose)

```bash
docker compose up --build -d
python deploy/scripts/seed_sample_events.py --es-url http://localhost:9200
curl http://localhost:8080/health
```

## Pending Live Elasticsearch Dynamic Verification

> **Note:** No live Elasticsearch cluster was running during Phase 1 implementation. All components are verified via unit, contract, and mock-ES integration tests. Run the following dynamic checks against a live cluster:
> - [ ] `docker compose up --build -d` and verify `GET /_cluster/health` + `GET http://localhost:8080/health`.
> - [ ] Verify `--ensure-template` creates `rba-lstm-alerts-policy` and `rba-lstm-alerts-template`.
> - [ ] Run `deploy/scripts/seed_sample_events.py` and confirm alerts appear in `rba-lstm-alerts` and Kibana (`deploy/kibana/dashboard.ndjson`, `deploy/kibana/detection-rule.json`).
> - [ ] Send `POST /feedback` for an alert and verify `rba_lstm_feedback_total` increments on `/metrics`.


## Strict ECS Schema Alignment & Kibana Dynamic Mapping
- **ECS 8.11 Compatible-First Model (`core/ecs.py`)**: All `EventRecord`, `SIEMAlert`, and `BucketRollupAggregator` outputs are backed by typed `ECSDocument` dataclasses covering every section of the Elastic Security SIEM field reference (`@timestamp`, `ecs.version`, `event.kind`, `event.category`, `event.type`, `user`, `related`, `source`, `destination`, `host`, `cloud`, `user_agent`, `network`, `dns`, `http`, `url`, `tls`, `process`, `file`, `rule`, `agent`, `message`, `tags`, `labels`).
- **Strict Mapping Alignment (`deploy/elasticsearch/index-template.json`)**: Maps all standard ECS SIEM fields (including `source.as.number`/`destination.as.number` as `long`, `geo.location` as `geo_point`, `labels` as `flattened`) alongside slimmed ML-only `anomaly_engine.*` fields (`top_reasons`, `result_type`, `suppressed`, `suppressed_by`, `annotations`, `influencers`, `record_count`, etc.) under `"dynamic": "strict"`. Non-ECS top-level `entity` and duplicated `anomaly_engine.{fields,metadata,inference_ms,normalized_score,bucket_start,bucket_end}` have been removed.
- **Dynamic Kibana Severity (`deploy/kibana/detection-rule.json`)**: Queries standard ECS fields (`event.module`, `event.kind`, `event.code`) with `risk_score_mapping` (`event.risk_score`) and `severity_mapping` (`event.code`: `ALERT` -> `high`, `BLOCK` -> `critical`).
- **Bucket Rollup (`BucketRollupAggregator`)**: Optional `enable_bucket_rollup` in `ElasticsearchAlertSink` rolls up `record` alerts into ECS `bucket` summary documents using `event.start`/`event.end`/`event.duration`/`event.risk_score_norm`.
