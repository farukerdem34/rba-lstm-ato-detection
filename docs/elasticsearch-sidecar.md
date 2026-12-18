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
- **Strict Mapping Alignment (`deploy/elasticsearch/index-template.json`)**: Explicitly maps `anomaly_engine.top_reasons` (`feature`, `sq_error`, `share_pct`, `raw_value`, `reason`, `equalized_z`, `feature_influence`), `result_type` (`record` | `bucket` | `influencer`), `normalized_score`, `suppressed`, `suppressed_by`, `annotations`, `influencers`, `bucket_start`, `bucket_end`, and `record_count` under `"dynamic": "strict"`.
- **Dynamic Kibana Severity (`deploy/kibana/detection-rule.json`)**: Uses `risk_score_mapping` (`event.risk_score`) and `severity_mapping` (`anomaly_engine.tier`: `ALERT` -> `high`, `BLOCK` -> `critical`).
- **Bucket Rollup (`BucketRollupAggregator`)**: Optional `enable_bucket_rollup` in `ElasticsearchAlertSink` rolls up `record` alerts into `bucket` and `influencer` ECS documents.
