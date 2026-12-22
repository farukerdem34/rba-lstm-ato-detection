# Roadmap

Planned features, known limitations, and version targets for RBA-LSTM.

---

## Version History

### v1.0.0 (Current — Open-Core On-Prem SIEM MVP)

Self-hosted, single-node behavioral anomaly detection MVP targeting 1,000–10,000 active users with local disk/SQLite state and zero external broker requirements.

- **Core Hardening (Phase 0):**
  - Lightweight core packaging (`pyproject.toml` extras, PEP 562 lazy imports, zero heavy-module import leaks).
  - Parquet-free live cold-start (`StreamingDetector.from_cold_start()` with poisoning-guarded deferred warmup).
  - Multi-user `DetectorManager` with two-level locking, LRU cap, and event-clock idle-TTL eviction.
  - WAL-mode `SQLiteStateStore` with safe `weights_only=True` model checkpoints.
  - Production edge-case hardening: IPv4/IPv6/RFC1918/CGNAT handling, `event_id` deduplication, out-of-order timestamp policies, and feedback reload.
- **ML & Causal Engine:**
  - Composable causal feature packs (IPv6 `/32` subnetting, time-decayed Welford + CV floor, Dirichlet-Multinomial `cat_surprisal_*`, bimodal 2×24 Von Mises `causal_tod_surprisal`) with batch-stream numerical parity.
  - LSTM/GRU Autoencoder backbone with chronological splitting and zero data/label leakage.
  - Mahalanobis scoring, Bayesian `OneOfNScoreModel` (`p_values`), 4-ceiling `ScoreNormalizer` (0–100), `UndoableChangePointDetector`, `MultiEventPersistenceTracker`, and `PopulationSketchTracker`.
  - Bidirectional post-inference rule engine and equalized bilingual (EN/TR) per-feature explainability.
- **Elasticsearch 8.x/9.x Sidecar + ECS 8.11 + Kibana Package (Phase 1):**
  - `ElasticsearchEventSource` (`search_after` + PIT + `SQLiteCursorStore`).
  - `ElasticsearchAlertSink` emitting strict ECS 8.11 `record` and optional `BucketRollupAggregator` `bucket` documents.
  - Thin FastAPI service (`GET /health`, `GET /metrics`, `POST /feedback`) + `rba-lstm worker` CLI.
  - Docker Compose stack, strict index template / ILM policy, Kibana detection rule & dashboard, and 4-step Python ELK automation suite (`deploy/scripts/`).
  - Verified live against Elasticsearch `9.6.0` + Kibana `9.6.0` (`elastic-start-local`).
- **Interactive Workspace & Onboarding:**
  - Guided 4-step drag-and-drop Streamlit app (`Model & Analysis`, `Data Explorer` with direct Elasticsearch seeding, live Elasticsearch SIEM Simulation via `LiveElasticSession`).
  - Profile-driven SDV synthesis, CLI, Jupyter notebook tutorial, and newcomer onboarding guides.

---

## Planned Releases

### v1.1.0 — Operational Maturity & Pilot Readiness (Phase 2)

1. **10K-User Load & Memory Soak Test:**
   - Continuous stream benchmark across 10,000 active users measuring RAM ceiling, p99 inference latency, and checkpoint I/O overhead.
2. **Enterprise Security & Operational Hygiene:**
   - API key / mTLS authentication on FastAPI endpoints.
   - Structured JSON logging and dead-letter queue for malformed ECS documents.
3. **Optional Horizontal-Scaling Adapters:**
   - Redis `StateStore` and Kafka `EventSource` implementations preserving existing v1.0 protocols.

---

### v2.0.0 — Splunk Integration (Phase 3)

1. **`SplunkEventSource` & `SplunkHECSink`:**
   - Live REST Search / Modular Input source and HEC sink built over existing CIM/HEC mappers.
2. **Splunk Technology Add-on (TA) / App Packaging:**
   - CIM Authentication-compatible dashboards and alert actions.

---

## Known Limitations (v1.0.0 Scope)

### 1. Single-Node MVP Target

**Issue:** Designed for single-node deployment (1,000–10,000 active users) backed by local SQLite `StateStore`.

**Fix:** `v1.1.0` optional Redis `StateStore` and Kafka `EventSource` adapters.

---

### 2. No Live Splunk Sidecar Adapter Yet

**Issue:** Elasticsearch/ECS 8.11 is the primary live integration in `v1.0.0`. Splunk HEC output is currently available as a batch/stream serializer.

**Fix:** `v2.0.0` `SplunkEventSource` and `SplunkHECSink`.

---

### 3. No Multi-Class Attack Taxonomy

**Issue:** Flags behavioral anomalies with per-feature and rule explanations rather than classifying specific MITRE ATT&CK sub-techniques.

**Fix:** Future work (post-`v2.0.0`).

---

### 4. No Built-In API Auth / mTLS on `/feedback`

**Issue:** The FastAPI service does not yet enforce API key or mTLS authentication directly.

**Workaround:** Deploy behind an internal network or authenticated reverse proxy.

**Fix:** `v1.1.0` enterprise security & operational hygiene.

---

## Contributing to the Roadmap

Want to help with any of these features? See [CONTRIBUTION.md](../CONTRIBUTION.md) for guidelines.

**High-priority areas:**
- `v1.1.0` 10K-user soak test & benchmark harness
- `v1.1.0` FastAPI auth / mTLS and dead-letter queue
- `v2.0.0` Splunk live adapters

**Good first issues:**
- Documentation improvements
- Test coverage
- Benchmark scripts for different hardware

---

## Feature Requests

Have an idea not on this roadmap? [Open an issue](https://github.com/farukerdem34/rba-lstm-ato-detection/issues) with the `enhancement` label.
