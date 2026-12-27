# Roadmap

Productization roadmap for **RBA-LSTM**, aligned with the project's locked architecture and milestone gates.

- **Product Model:** Open-Core / Self-Hosted On-Prem SIEM plugin for SecOps & SIEM engineers (data stays on-prem).
- **License:** **GNU GPLv3** (`LICENSE`).
- **Active Backlog:** Tracked in [GitHub Issues & Milestones](https://github.com/farukerdem34/rba-lstm-ato-detection/issues). Current release status: Phase 1 (`v0.2`) **done**, Phase 2 (`v1.1`) **in progress**.
- **Release Cadence:** Milestone-based phases with measurable Definition of Done (DoD) gates (**70% productization / 30% R&D**).

---

## Locked Architectural Guardrails

1. **Elasticsearch Integration Model:** Independent **Python Sidecar/Worker + ready-to-use ECS 8.11 / Kibana package** — **no native JVM/Java Elasticsearch plugin**. The core engine remains SIEM-agnostic; Splunk adds `EventSource` / `AlertSink` adapters only.
2. **v1.0 MVP Scale & Persistence:** Single-node **1,000–10,000 active users**, **local disk / SQLite `StateStore`**, and a single `docker compose up`. No mandatory Redis/Kafka in v1.0; abstract `StateStore`, `EventSource`, and `AlertSink` protocols keep v1.1/v2.0 scaling clean.
3. **Streamlit UI Coexistence:** The Streamlit workspace lives alongside the Sidecar/Worker (not frozen) and stays covered by passing tests.
4. **ML Integrity:** Zero data/future leakage, chronological splitting only, normal-only training, never report `Accuracy` alone, and mandatory `torch.load(..., weights_only=True)` when loading checkpoints.

---

## Phase 0 — Core Hardening `[DONE]`

*Goal: Upgrade `core/siem` from single-user Parquet simulation to a multi-user, persistent, live-stream-ready core.*

- [x] **P0.1 · Packaging & Dependency Separation (`pyproject.toml`):** `hatchling` build system, `rba-lstm` CLI script, `core/constants.py`, PEP 562 lazy `core/__init__.py`, and optional extras (`research`, `app`, `plot`, `elastic`, `api`, `all`) with zero heavy-module import leaks.
- [x] **P0.2 · Parquet-Free Live Cold-Start (`core/siem/engine.py`):** `StreamingDetector.from_cold_start()` / `siem_meta=None`, poisoning-guarded deferred-fit warmup buffer, `is_initialized`, and `export_meta()`.
- [x] **P0.3 · Multi-User `DetectorManager` (`core/siem/manager.py`):** Two-level locking, deadlock-free LRU cap, event-clock idle-TTL eviction, and `detector_factory` / `on_evict` hooks.
- [x] **P0.4 · State Persistence (`StateStore` + Checkpoints):** Safe `weights_only=True` `save_state()` / `from_state()` checkpoints and WAL-mode `SQLiteStateStore`.
- [x] **P0.5 · Production Edge-Case Hardening:** `ipaddress`-based RFC1918/CGNAT/IPv6 handling, `event_id` deduplication, out-of-order timestamp policies, `DetectorManager.record_feedback()` store reload, and 1,000-user restart parity tests.

---

## Phase 1 — Elasticsearch v1.0 MVP `[DONE — v0.2]`

*Goal: First end-to-end release connecting to Elasticsearch 8.x/9.x and producing strict ECS 8.11 alerts in Kibana.*

- [x] **P1.1 · `ElasticsearchEventSource`:** `core/siem/elastic_source.py` + `SQLiteCursorStore` using `PIT`, `search_after`, `bool.filter`, and `track_total_hits: false`.
- [x] **P1.2 · `ElasticsearchAlertSink`:** `core/siem/elastic_sink.py` emitting strict ECS 8.11 `record` and optional `BucketRollupAggregator` `bucket` documents, with `deploy/elasticsearch/index-template.json` (`dynamic: strict`) and `ilm-policy.json`.
- [x] **P1.3 · Worker Runtime & Thin FastAPI Service:** `core/siem/config.py`, `core/siem/worker.py`, `core/siem/api.py` (`GET /health`, `GET /metrics`, `POST /feedback`), and `rba-lstm worker` CLI.
- [x] **P1.4 · Docker Compose, Kibana Package & Live Verification:** `Dockerfile`, `docker-compose.yml`, `deploy/worker.yaml`, Kibana detection rule & dashboard, 4-step Python ELK automation suite (`deploy/scripts/`), verified live against Elasticsearch `9.6.0` + Kibana `9.6.0` (`docs/elasticsearch-sidecar.md`). Also includes the 4-step drag-and-drop Streamlit app with live Elasticsearch mode (`LiveElasticSession`).

---

## Phase 2 — Operational Maturity & Pilot Readiness (`v1.1`) `[IN PROGRESS]`

- [x] **P2.1 · Load & Memory Soak Test:** 10K-user soak benchmark (`rba-lstm benchmark soak`), `SQLiteStateStore.save_many()`, chunked `DetectorManager.flush_all(batch_size=128)`, sizing guide, and P2.3 triggers documented in [`docs/benchmarks.md`](benchmarks.md) Section 4 (100% restart parity).
- [x] **P2.2 · Security & Enterprise Hygiene (`#5`):** mTLS/custom CA for ES client & FastAPI server, loopback-by-default + Bearer token `/feedback`, structured JSON logging with secret redaction, JSONL/ES Dead-Letter Queue (`rba_lstm_dlq_written_total`), and SOC source drill-down labels (`labels.source_index`, `labels.source_doc_id`).
- [ ] **P2.3 · Optional Horizontal Scaling Adapters (`#3`):** Redis `StateStore` and Kafka `EventSource` plugins built on top of the existing v1.0 protocols.
- [x] **Tech Debt · Hot-User `save_state()` Payload Optimization (`#1`):** Reduced Zipf hot-user serialized state skew (**44.9×** smaller max payload: `17.5 MiB` → `399.3 KiB`, `p50` `14.8 KiB` → `3.74 KiB`, SQLite disk **4.8×** smaller) in `core/siem/_state_codec.py` using unified window deduplication and `RBZ1` zlib framing (see [`docs/benchmarks.md`](benchmarks.md) Section 4.2).

---

## Phase 3 — Splunk Integration (`v2.0`) `[PLANNED]`

- [ ] **P3.1 · `SplunkEventSource` & `SplunkHECSink` (`#2`):** Live REST Search / Modular Input source and HEC sink over the existing CIM/HEC mappers.
- [ ] **P3.2 · Splunk Technology Add-on (TA) / App Packaging (`#4`):** CIM Authentication-compatible dashboards and alert actions.

---

## Explicitly Out of Scope for v1.0

- Native JVM/Java Elasticsearch plugins.
- Mandatory Redis/Kafka clusters for single-node deployments (1K–10K active users).
- Multi-class MITRE ATT&CK attack taxonomy classification.
