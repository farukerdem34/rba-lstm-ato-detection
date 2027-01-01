---
name: rba-lstm-hetzner-eval
description: >-
  End-to-end production evaluation of rba_lstm on Hetzner Cloud (hcloud):
  provisions 3 budget x86 servers (ELK + rba_lstm worker, victim sshd + FastAPI +
  Filebeat, attacker), generates strictly non-synthetic SSH/HTTP baseline and
  ATO traffic, reconciles logs/alerts with ground truth (ATO Rank, PR-AUC,
  ROC-AUC, FAR), performs code-level root-cause analysis, and tears down cloud
  resources.
---

# `rba_lstm` Hetzner Production Evaluation Runbook

Repeatable, zero-synthetic-log production evaluation workflow for `rba_lstm` on Hetzner Cloud (`hcloud`). Can be executed sequentially or parallelized via `/swarm` (`infra`, `victim-ops`, `traffic-sim`, `analyst`, `monitor`).

---

## Non-Negotiable Rules

1. **Strictly non-synthetic traffic**: Generate logs ONLY through genuine network connections (`ssh`/`paramiko` to `sshd` and real HTTP `POST /login` requests to the victim web service). Never write synthetic JSON documents directly into Elasticsearch or Filebeat inputs.
2. **Zero label leakage**: Keep the external ground-truth manifest (`ground_truth.jsonl`) strictly outside Elasticsearch, Filebeat, and `rba_lstm` config/inputs.
3. **Evaluation metrics**: Never report standalone `Accuracy`. Always compute **ATO Rank**, **PR-AUC**, **ROC-AUC**, and **FAR** (`Normal` + `benign_behavioral_drift`), plus pure-ML vs. rule/persistence/population-sketch attribution.
4. **Network safety**: Keep Elasticsearch (`9200`), Kibana (`5601`), and `rba_lstm` API (`8080`) closed to the public internet (private network `10.10.0.0/24` and loopback only). Allow external TCP `22`, `8000`, and ICMP on the Hetzner firewall.
5. **Teardown hygiene**: Either leave servers running only when explicitly requested (providing exact `hcloud` delete commands + hourly cost), or tear down all servers, firewall, and network at the end and verify empty lists.

---

## 1. Prerequisites & Budget Topology

Check local `hcloud` prerequisites before provisioning:

```bash
which hcloud && hcloud context active && hcloud ssh-key list && hcloud server list && hcloud location list
```

Create a private network, firewall, and 3 Ubuntu `24.04` x86 servers in `fsn1` (or fallback `nbg1` / `hel1` if capacity is unavailable):

| Server | Recommended Type | Fallback Type | Role |
| :--- | :--- | :--- | :--- |
| `rba-siem` | `cx33` (4 vCPU, 8 GB RAM) | `cpx32` | Docker ELK (`ES 8.x` + `Kibana 8.x`) + `rba_lstm` sidecar worker |
| `rba-victim` | `cx23` (2 vCPU, 4 GB RAM) | `cpx22` | Real `sshd` + FastAPI `/login` + Filebeat |
| `rba-attacker` | `cpx12` (1 vCPU, 2 GB RAM) | `cx23` | Genuine SSH/HTTP client for baseline & attack traffic |

```bash
hcloud network create --name rba-lab-net --ip-range 10.10.0.0/24
hcloud network add-subnet rba-lab-net --type cloud --network-zone eu-central --ip-range 10.10.0.0/24

hcloud firewall create --name rba-lab-fw
hcloud firewall add-rule rba-lab-fw --direction in --protocol tcp --port 22 --source-ips 0.0.0.0/0 --source-ips ::/0
hcloud firewall add-rule rba-lab-fw --direction in --protocol tcp --port 8000 --source-ips 0.0.0.0/0 --source-ips ::/0
hcloud firewall add-rule rba-lab-fw --direction in --protocol icmp --source-ips 0.0.0.0/0 --source-ips ::/0

for spec in "rba-siem:cpx32" "rba-victim:cx23" "rba-attacker:cpx12"; do
  name="${spec%%:*}"; stype="${spec##*:}"
  hcloud server create --name "$name" --type "$stype" --image ubuntu-24.04 \
    --location fsn1 --ssh-key "<ssh-key-id-or-name>" \
    --network rba-lab-net --firewall rba-lab-fw
done
```

---

## 2. Stage 1 — `rba-siem` (ELK + `rba_lstm` Worker)

1. **Docker + ELK (`8.15.x`)**:
   - Install Docker & Compose plugin on `rba-siem`.
   - Set `vm.max_map_count=262144` (`sysctl -w` + `/etc/sysctl.d/99-elk.conf`).
   - Run single-node Elasticsearch + Kibana bound to `127.0.0.1` and `rba-siem` private IP (`10.10.0.x`), with `ES_JAVA_OPTS="-Xms2g -Xmx2g"`, `discovery.type=single-node`, and `xpack.security.enabled=false` (safe because ports `9200`/`5601` are unreachable from the public internet).
2. **Override built-in `logs-*-*` data stream template**:
   - Elasticsearch 8 ships a built-in `logs` composable template (priority `100`) that forces `logs-*` indices into data streams (`op_type: create`).
   - Create an explicit index template `logs-auth-template` at **priority `250`** for `index_patterns: ["logs-auth-*"]` with `number_of_replicas: 0`, `index.default_pipeline: "logs-auth-ecs-pipeline"`, and ECS mappings (`@timestamp`, `user.name`, `source.ip` as `ip`, `event.outcome`, `event.action`, `event.category`, `user_agent.original`, `network.protocol`, `service.name`).
   - Create ingest pipeline `logs-auth-ecs-pipeline` to default `ecs.version`, `event.kind`, `event.category`, `event.type`, `event.action`, lowercase `event.outcome`, and drop empty `source.ip`.
3. **Deploy `rba_lstm`**:
   - Sync the repo (excluding `.git`, `.venv`, `artifacts`, `data`) to `/opt/rba_lstm`.
   - Install `uv` and run `uv sync`. Note: if the pinned `elasticsearch` Python client in `pyproject.toml` is newer than the ES server (e.g., ES `8.15.x`), ensure a compatible `elasticsearch==8.x` client inside `/opt/rba_lstm/.venv` and run with `--no-sync` in systemd.
   - Create `/opt/rba_lstm/worker.yaml`:
     - `elastic.url: "http://127.0.0.1:9200"`
     - `elastic.source_index: "logs-auth-*"`
     - `elastic.alert_index: "rba-lstm-alerts"`
     - `elastic.min_alert_tier: "ALLOW"` (so normal baseline events are scored and recorded for ROC/PR-AUC & FAR evaluation)
     - `elastic.poll_interval_sec: 2.0`, `elastic.batch_size: 200`
     - `dlq.enabled: true`, `dlq.backend: "jsonl"`, `dlq.path: "/opt/rba_lstm/artifacts/rba_lstm_dlq.jsonl"`
     - `api.enabled: true`, `api.host: "127.0.0.1"`, `api.port: 8080`
   - Bootstrap ILM/template once with `--ensure-template --once`, then start systemd service `rba-lstm-worker.service`.
   - Verify ES cluster health (`green`), Kibana readiness (`available`), and `curl -s http://127.0.0.1:8080/health`.

---

## 3. Stage 2 — `rba-victim` (`sshd` + FastAPI `/login` + Filebeat)

1. **Real Linux Users & `sshd`**:
   - Create 5 real users: `alice`, `bob`, `charlie`, `devops`, `newbie` with known passwords.
   - Set `PasswordAuthentication yes` in `/etc/ssh/sshd_config` (keep `PermitRootLogin prohibit-password`) and restart `ssh`.
2. **Real FastAPI HTTP Auth Service (`port 8000`)**:
   - Run `rba-webapp.service` (FastAPI + Uvicorn on `0.0.0.0:8000`) with `POST /login` verifying salted `scrypt` password hashes against the same 5 users (`200` on success, `401` on failure) and `GET /health`.
   - Append every attempt as ECS JSON to `/var/log/webapp-auth.log` with `@timestamp`, `user.name`, `source.ip` (`request.client.host`), `event.outcome` (`"success"` / `"failure"`), `event.action: "user_login"`, `event.category: ["authentication"]`, `user_agent.original`, `network.protocol: "http"`, `service.name: "rba-webapp"`.
3. **Filebeat (`8.15.x`)**:
   - Configure two `filestream` inputs:
     - `/var/log/auth.log`: parse `sshd` `Accepted` / `Failed` / `Invalid user` lines (including `(invalid user\s+)?(\S+)`) into ECS fields (`@timestamp`, `user.name`, `source.ip`, `event.outcome`, `network.protocol: "ssh"`, `service.name: "sshd"`), dropping sudo/cron/root-pubkey noise.
     - `/var/log/webapp-auth.log`: `ndjson` parser (`keys_under_root: true`, `overwrite_keys: true`).
   - Output to `http://<rba-siem-private-ip>:9200`, `index: "logs-auth-real-000001"` (disable ILM/setup templates so Filebeat does not overwrite `logs-auth-template`).
4. **End-to-End Smoke Test**:
   - Perform 1 real `ssh` login (`alice`) and 1 real `POST /login` (`bob`).
   - Confirm 2 docs appear in `logs-auth-*` and 2 docs appear in `rba-lstm-alerts` with `dlq_written_total == 0` and `poll_errors == 0`.

---

## 4. Stage 3 — `rba-attacker` (Non-Synthetic Baseline & Attack Traffic)

Execute all traffic against `rba-victim` using genuine `paramiko` SSH and `requests` HTTP calls, writing every event and scenario window to an external manifest (e.g. `<scratch>/ground_truth.jsonl`):

### Phase A — Normal Baseline / Warmup (`is_ato: false`)
- `alice`, `bob`, `charlie`, `devops`: **>= 40 real normal logins each** (exceeding `warmup_events=30`), using consistent per-user profiles (IP + User-Agent + realistic inter-arrival gaps). Tip: keep `rba-victim` private/baseline IP vs `rba-attacker` public IP cleanly separated or use distinct real client hosts so IP novelty is genuine. Note: avoid using `python-requests` as a baseline UA unless intentionally testing automated client rules (`AUTO_UA_RE`), or note that interaction as a test case.
- `newbie`: **5 real normal logins only** (keeps `newbie` in `WARMUP` for cold-start evaluation).

### Phase B — Real Attack & Drift Scenarios
Run in non-overlapping UTC windows (record `ts_start`, `ts_end`, `user_name`, `protocol`, `scenario`, `is_ato`, `expected_events`):

1. **`stealth_single_ato`** (`charlie`, `is_ato: true`): 1 single successful HTTP `POST /login` from `rba-attacker` public IP with spoofed baseline User-Agent and 0 prior failures.
2. **`benign_behavioral_drift`** (`devops`, `is_ato: false`): 10 legitimate successful HTTP logins from baseline IP using a new User-Agent (false-positive stress test).
3. **`cold_start_ato`** (`newbie`, `is_ato: true`): 2 failed + 1 successful real HTTP login while `newbie` is in `WARMUP` (`< 30` events).
4. **`http_cred_stuffing_ato`** (`bob`, `is_ato: true`): 3 failed + 1 successful HTTP `POST /login` from `rba-attacker` public IP with an anomalous User-Agent.
5. **`ssh_bruteforce_ato`** (`alice`, `is_ato: true`): 15+ failed real SSH logins from `rba-attacker` public IP followed by 1 successful SSH login.
6. **`password_spray`** (`alice, bob, charlie, devops, newbie, admin`, `is_ato: true`): 1 HTTP failure + 1 SSH failure per user from `rba-attacker` public IP across `>= 5` users in a short burst (tests `population_spray_threshold=5` and non-existent user handling).

Wait until Filebeat's scanner interval (`~10s`) and `rba-lstm-worker` poll counts stabilize on `rba-siem`.

---

## 5. Stage 4 — Evaluation & Code-Level Root-Cause Analysis

On `rba-siem`, extract (read-only):
- All documents from `logs-auth-*` and `rba-lstm-alerts`
- `http://127.0.0.1:8080/metrics`, `journalctl -u rba-lstm-worker`, DLQ file/index, and `artifacts/rba_lstm_state.db`

Join `logs-auth-*` + `rba-lstm-alerts` with `ground_truth.jsonl` and report:
1. **Reconciliation**: Generated vs. indexed (`logs-auth-*`) vs. scored (`rba-lstm-alerts`) vs. skipped/dropped vs. DLQ/out-of-order counts.
2. **Metrics** (never standalone `Accuracy`):
   - **PR-AUC** & **ROC-AUC** (all processed GT events, `MONITORING`-phase subset, and final takeover trigger events)
   - **ATO Rank** (per scenario & aggregate median/mean)
   - **FAR** (all `Normal + Drift`, `Phase A`, and `benign_behavioral_drift` separately; both final `ALERT+BLOCK` and pure ML `ml_tier >= ALERT`)
   - **Decision Tiers** (`ALLOW`, `MFA`, `ALERT`, `BLOCK`) & **Attribution** (pure LSTM vs. built-in rules vs. `MultiEventPersistenceTracker` vs. `PopulationSketchTracker`)
3. **Schema & Ingestion Fidelity**: Verify `@timestamp`, `user.name`, `source.ip`, `source.geo.*`, `source.as.number`, `user_agent.original`, `event.id`, `event.outcome`.
4. **Code-Level RCA**: Trace every success and failure directly to the exact `rba_lstm` implementation (`core/siem/elastic_source.py`, `core/siem/worker.py`, `core/siem/detector.py`, `core/siem/manager.py`, `core/siem/schema.py`, `core/features/engine.py`, `core/features/parsing.py`, `core/decision.py`, `core/siem/drift.py`).

---

## 6. Stage 5 — Teardown & Verification

Delete all provisioned Hetzner Cloud resources in dependency order and confirm none remain:

```bash
hcloud server delete <victim-id> <attacker-id> <siem-id> && \
hcloud firewall delete <fw-id> && \
hcloud network delete <net-id> && \
hcloud server list && hcloud firewall list && hcloud network list
```

---

## Optional `/swarm` Role Split

When running under `/swarm`, assign 4 workers + `monitor` (and `swarm_pane` `plan.json` without `narrator`):
- `infra`: Hetzner provisioning + `rba-siem` (ELK + `rba_lstm` worker)
- `victim-ops`: `rba-victim` (`sshd` + FastAPI + Filebeat + smoke test)
- `traffic-sim`: `rba-attacker` (Phase A + Phase B real traffic + external `ground_truth.jsonl`)
- `analyst`: Post-hoc ES/SQLite/metrics audit + code-level RCA + report
- `monitor`: `swarm_monitor` stall watcher
