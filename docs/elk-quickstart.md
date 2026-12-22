# ELK Quickstart (4-Step Automated Guide)

This guide walks new users through connecting `rba_lstm` to an **existing Elasticsearch + Kibana stack** (8.x or 9.x), ingesting demo authentication logs, running anomaly detection, and analyzing the results.

Every step has a dedicated Python script under `deploy/scripts/`, plus a one-shot orchestrator (`run_elk_demo.py`).

## Prerequisites

1. **Running Elasticsearch + Kibana** (e.g., an existing on-prem cluster, Elastic Cloud, or a local stack such as `elastic/elastic-start-local`).
2. **Python environment with sidecar extras:**
   ```bash
   uv sync --extra elastic --extra api
   ```
   *(Align the `elasticsearch` client major version with your cluster: ES 8.x → `elasticsearch>=8.15,<9`; ES 9.x → `elasticsearch>=9`.)*
3. **Credentials:** All scripts share the same auth options and precedence (`CLI flag > environment variable > --env-file > defaults`):
   - `--env-file <path>` (supports both `RBA_LSTM_*` from [`.env.example`](../.env.example) and `ES_LOCAL_*` from `elastic-start-local/.env`, including `${VAR}` interpolation).
   - **API Key:** `--api-key <key>` (or `RBA_LSTM_ES_API_KEY` / `ES_LOCAL_API_KEY`).
   - **Basic Auth:** `--username elastic --password <pw>` (or `RBA_LSTM_ES_USERNAME` / `RBA_LSTM_ES_PASSWORD` / `ES_LOCAL_PASSWORD`).
   - **Self-signed TLS:** add `--insecure` (or `RBA_LSTM_ES_VERIFY_CERTS=false`).

---

## Step 0: Start a Local Elasticsearch + Kibana Stack (Optional)

If you do not already have an Elasticsearch + Kibana cluster running, you can spin one up locally using Docker and Elastic's `start-local` script.

> **Prerequisite:** Docker must be installed and running on your machine.

From the repository root:

```bash
mkdir -p elastic
cd elastic
curl -fsSL https://elastic.co/start-local | sh
```

This creates `elastic/elastic-start-local/` containing:
- `docker-compose.yml` for a local single-node **Elasticsearch** (`http://localhost:9200`) and **Kibana** (`http://localhost:5601`).
- `.env` with generated credentials (`ES_LOCAL_PASSWORD` and `ES_LOCAL_API_KEY`).

Return to the repository root when it finishes:

```bash
cd ..
```

### Lifecycle Commands

Run these from inside `elastic/elastic-start-local/`:

```bash
docker compose up -d       # Start the stack in the background
docker compose stop        # Stop containers without deleting data
docker compose down -v     # Stop and remove containers + data volumes
```

### Connect Your Local Stack to `rba_lstm`

- **One-shot CLI demo:**
  ```bash
  uv run python deploy/scripts/run_elk_demo.py --env-file elastic/elastic-start-local/.env
  ```
- **Streamlit UI:**
  ```bash
  uv run streamlit run app/main.py
  ```
  Open **SIEM Simulation** → select **Use existing Elasticsearch** → click **Load from `.env`** (`elastic/elastic-start-local/.env` is auto-detected) → **Test Connection** → **Connect & Start Live Polling**.

---

## Fast Path: One-Shot Demo

Run all 4 steps in a single command:

```bash
uv run python deploy/scripts/run_elk_demo.py --env-file elastic/elastic-start-local/.env
```

Or without an env file:

```bash
uv run python deploy/scripts/run_elk_demo.py \
  --es-url http://localhost:9200 \
  --kibana-url http://localhost:5601 \
  --username elastic --password <your-password>
```

Common flags: `--skip-kibana`, `--skip-seed`, `--keep-state`, `--users 3`, `--events-per-user 35`, `--source-index rba-lstm-demo-auth`, `--alert-index rba-lstm-alerts`, `--json`, `--dry-run`.

---

## Step 1: Prepare Your Existing ELK Stack

### 1a. Elasticsearch (health check, ILM policy, strict ECS template)

```bash
uv run python deploy/scripts/setup_elasticsearch.py --env-file elastic/elastic-start-local/.env
```

This script:
- Verifies cluster connectivity, version, status, and node count.
- Provisions the ILM policy **`rba-lstm-alerts-policy`** ([`deploy/elasticsearch/ilm-policy.json`](../deploy/elasticsearch/ilm-policy.json)).
- Provisions the strict ECS 8.11 index template **`rba-lstm-alerts-template`** ([`deploy/elasticsearch/index-template.json`](../deploy/elasticsearch/index-template.json)) matching `rba-lstm-alerts*` (`"dynamic": "strict"`).

### 1b. Kibana (data view, Discover search, dashboard, detection rule)

```bash
uv run python deploy/scripts/setup_kibana.py --env-file elastic/elastic-start-local/.env
```

This script is **idempotent** (safe to re-run):
- Imports [`deploy/kibana/dashboard.ndjson`](../deploy/kibana/dashboard.ndjson) with `overwrite=true`:
  - Data View: **`rba-lstm-alerts-dataview`** (`rba-lstm-alerts*`, time field `@timestamp`)
  - Saved Discover Search: **`rba-lstm-alerts-search`** (*"rba_lstm — Alerts Discover"*)
  - Dashboard: **`rba-lstm-soc-overview`** (*"rba_lstm — SOC RBA Overview"*)
- Upserts the Security Detection Rule **`rba_lstm Account Takeover (ALERT / BLOCK)`** from [`deploy/kibana/detection-rule.json`](../deploy/kibana/detection-rule.json) (creates via `POST`, or updates via `PUT` if it already exists).
- Prints direct URLs for the Dashboard, Discover, Data Views, and Detection Rules.

Add `--no-detection-rule` to skip the Security rule, or `--no-overwrite` to preserve existing objects.

---

## Step 2: Ingest Demo Events

```bash
uv run python deploy/scripts/seed_sample_events.py --env-file elastic/elastic-start-local/.env
```

- Generates `105` synthetic ECS 8.11 authentication events (`3` users × `35` logins) where the final login per user is an attack from `185.220.101.4` (`RU`, `python-requests/2.31`, `failure`).
- Defaults to index **`rba-lstm-demo-auth`** so it never collides with Elastic's built-in `logs-*` data stream template.
- **Recent timestamps by default:** events end at current UTC time (`now`), so Kibana Discover, Dashboards, and the `now-5m` Detection Rule show them immediately without adjusting the time picker.
- Pass `--start-time 2025-01-01T08:00:00Z` if you want deterministic historical timestamps.
- If targeting a `logs-*` data stream (e.g. `--index logs-auth-default`), `--op-type auto` automatically uses bulk `create` instead of `index`.

---

## Step 3: Run Anomaly Detection on Demo Events

```bash
uv run python deploy/scripts/run_demo_detection.py \
  --env-file elastic/elastic-start-local/.env \
  --reset-state
```

This script runs `SIEMWorker` once (`--once` behavior) from `rba-lstm-demo-auth` → `rba-lstm-alerts`:
- Uses an isolated demo SQLite state DB (`artifacts/rba_lstm_demo_state.db`).
- `--reset-state` clears the state DB and cursor before scoring so re-running the demo re-processes all events cleanly.
- Pass `--continuous` to keep polling indefinitely, or `--min-tier ALERT` to only index `ALERT`/`BLOCK` records.

For continuous production deployment with `/health`, `/metrics`, and `/feedback`, use the worker CLI:

```bash
uv run python -m cli worker --config deploy/worker.yaml --ensure-template
```

---

## Step 4: Analyze Final Results

### Terminal / JSON Summary

```bash
uv run python deploy/scripts/analyze_results.py --env-file elastic/elastic-start-local/.env
```

Displays:
- Total indexed records and `@timestamp` range.
- 4-tier distribution (`ALLOW`, `MFA`, `ALERT`, `BLOCK`) with percentages.
- Per-user breakdown (`events`, `ALERT/BLOCK` count, max `event.risk_score`).
- Top `ALERT`/`BLOCK` events with IP, country, triggered rules, and `anomaly_engine.top_reasons`.
- Direct Kibana links.

Use `--json` for machine-readable output or `--top 20` to inspect more high-risk events.

### Inspect in Kibana (`http://localhost:5601`)

- **Dashboard:** `Analytics → Dashboards → rba_lstm — SOC RBA Overview`
- **Discover:** `Analytics → Discover` → select data view **`rba-lstm-alerts*`**
  - High-risk only: `event.code: ("ALERT" or "BLOCK")`
  - Single user: `user.id: "demo_user_00"`
  - Bucket rollups: `anomaly_engine.result_type: "bucket"`
  - Rule escalations: `rule.name: *`
- **Detection Rule:** `Security → Rules → Detection rules (SIEM)` → `rba_lstm Account Takeover (ALERT / BLOCK)`
- **Closed-Loop Feedback (when running `cli worker`):**
  ```bash
  curl -X POST http://localhost:8080/feedback \
    -H "Content-Type: application/json" \
    -d '{"user_id": "demo_user_00", "event_index": 34, "tag": "false_positive"}'
  ```

---

## Dry-Run Validation (No Cluster Required)

Every script supports `--dry-run` to validate local JSON/NDJSON/config artifacts without connecting:

```bash
uv run python deploy/scripts/run_elk_demo.py --dry-run
```

---

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `401 Unauthorized` | Cluster has security enabled. Pass `--env-file`, `--api-key`, or `--username` + `--password`. |
| SSL certificate verify failed | Self-signed HTTPS cluster. Add `--insecure` (or set `RBA_LSTM_ES_VERIFY_CERTS=false`). |
| `only write ops with an op_type of create are allowed in data streams` | Target index matches `logs-*`. Use `--index rba-lstm-demo-auth` or `--op-type create` (automatic when `--op-type auto`). |
| `Processed=0` on re-run | `SQLiteCursorStore` already read those events. Re-run `run_demo_detection.py` with `--reset-state`. |
| 0 hits in Kibana Discover | If you passed `--start-time` in the past, expand the Kibana time picker to cover it. By default, `seed_sample_events.py` ends at UTC `now`. |
| `Could not locate that Discover session` | Re-run `setup_kibana.py` so the updated `dashboard.ndjson` links `dashboard → search → index-pattern`. |
