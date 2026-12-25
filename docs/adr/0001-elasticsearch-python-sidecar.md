# ADR-0001: Elasticsearch Python Sidecar + ECS/Kibana Package

- **Status:** Accepted (2026-12-14, updated 2026-12-25)
- **License:** GNU GPLv3 (`LICENSE`)

## Context

`rba_lstm` is a PyTorch-based sequential Account Takeover (ATO) detector. Integrating directly inside Elasticsearch as a native JVM plugin would require maintaining a Java/JNI/ONNX bridge across ES minor releases and coupling model state to cluster nodes.

## Decision

1. Deploy as an independent **Python Sidecar Worker** (`rba-lstm worker`) communicating with Elasticsearch over REST (`PIT` + `search_after` for reads, idempotent `_bulk` for writes).
2. Keep `StateStore`, `EventSource`, and `AlertSink` as abstract protocols so v1.0 uses local WAL-mode SQLite (`1K–10K` active users, single-node `docker compose up`) while v1.1/v2.0 can add Redis/Kafka/Splunk adapters without changing `core/siem/`.
3. Ship Kibana Detection Rule and Saved Objects (`deploy/kibana/`) alongside an explicit ECS 8.11 index template (`"dynamic": "strict"` with `labels` mapped as `flattened`, standard ECS objects `user.*`/`related.*`/`event.*`/`tags`, and slimmed ML-only `anomaly_engine.*` fields to prevent mapping explosion).
