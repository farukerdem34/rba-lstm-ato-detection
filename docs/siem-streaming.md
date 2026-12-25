# Real-Time Prequential SIEM Streaming (`core/siem/`)

In addition to batch training in Model Studio, `rba_lstm` includes a standalone **real-time prequential online-learning SIEM engine** that learns an entity's behavior from scratch as events arrive, scores every event blindly before training, supports live SOC analyst feedback, and emits SIEM-native JSONL alerts.

## Architecture Overview

```mermaid
flowchart LR
    SRC["EventSource\n(ParquetReplaySource / Injected / Custom JSON)"] --> FEAT["CausalStreamState\nO(1) Causal Features"]
    FEAT --> DET["StreamingDetector\nTest-then-Train LSTM/GRU"]
    DET --> DEC["4-Tier RBA Decision\n+ Post-Inference Rules"]
    DEC --> SINK["AlertSink\n(InMemorySink / ECS JSONL / Splunk HEC)"]
    SOC["SOC Analyst Verdict\n(FP / FN / Default)"] --> DET
```

| Module | Responsibility |
| :--- | :--- |
| `core/ecs.py` | Canonical stdlib-only Elastic Common Schema (ECS 8.11) typed dataclasses (`ECSDocument`, `ECSEvent`, `ECSUser`, `ECSEndpoint`, `ECSUserAgent`, `ECSRule`, `ECSRelated`) plus strict pass-through schemas for remaining ECS SIEM groups, `ROLE_TO_ECS_FIELD`, and `validate_required_siem_fields()`. |
| `core/siem/schema.py` | Canonical `EventRecord` & `SIEMAlert` dataclasses backed by `ECSDocument`, plus ECS-first (`to_ecs_dict()`) and Splunk HEC (`to_splunk_hec_dict()`) serializers and `BucketRollupAggregator`. |
| `core/features/engine.py` | Stateful O(1) incremental `CausalStreamState` guaranteeing **numerical parity** with batch `FeatureEngine`. |
| `core/siem/adapters.py` | Pluggable `EventSource` / `AlertSink` interfaces (`ParquetReplaySource`, `InMemorySink`, `JsonlFileSink`) and `AnomalyInjectorFactory`. |
| `core/siem/detector.py` | `StreamingDetector`, `load_siem_meta()`, and `preprocess_siem_stream()` with `event_id` deduplication, out-of-order policies, and `weights_only=True` checkpoints. |
| `core/siem/manager.py` | Multi-user `DetectorManager` with two-level locking, LRU + event-clock idle-TTL eviction, and store-backed feedback reload. |
| `core/siem/state_store.py` | `StateStore` protocol and WAL-mode `SQLiteStateStore` for zero-dependency local persistence. |
| `core/siem/engine.py` | `SIEMSimulationEngine`, `create_siem_session()`, and `run_siem_simulation()`. |

## Prequential (Test-Then-Train) Lifecycle

To guarantee **zero label leakage** in streaming mode:

1. **`WARMUP` Phase (first `warmup_events`, default `30`):**
   - Builds the initial sliding window buffer and performs initial gradient updates (`warmup_grad_steps`) so the autoencoder establishes a baseline error distribution.
2. **`MONITORING` Phase (every subsequent event):**
   - **Step 1 — Blind Scoring:** Extract causal features via `CausalStreamState`, scale with the warmup-fit `StandardScaler`, score with `MSE` or `Mahalanobis`, compute empirical percentile, and apply 4-tier RBA decision + post-inference rules.
   - **Step 2 — ALLOW-Only Online Update:** Only windows classified as `ALLOW` are admitted into the replay buffer for online gradient steps (`online_grad_steps`) and rolling adaptive threshold calibration (`adaptive_window`), preventing anomalies from poisoning the baseline.
   - **Step 3 — Emit `SIEMAlert`:** Push structured alert with score, threshold, tier, top-3 feature explanations, triggered rules, and inference latency to all attached sinks.

## Adaptive Threshold Guardrails

When `--adaptive-threshold` is enabled (default `True`), the rolling baseline threshold updates continuously from `ALLOW` windows while enforcing stability clamps:

- **`adaptive_window` (default `100`):** Rolling window of recent normal scores used to compute mean and standard deviation.
- **`threshold_clamp_min` / `threshold_clamp_max` (defaults `0.5` / `3.0`):** Bounds the adaptive threshold relative to the initial warmup baseline so variance collapse or drift cannot cause runaway false alarms or blind spots.
- **`fn_ttl` (default `20` steps):** Time-to-live decay for False Negative margin penalties submitted by analysts.
- **`feedback_lr_scale` (default `0.5`):** Scales the Adam learning rate during analyst feedback updates to avoid destabilizing learned weights.

## SOC Analyst Human-in-the-Loop Feedback

Both the Streamlit SIEM dashboard and `SIEMSimulationEngine.tag_event(event_index, tag)` support three analyst verdicts (`ANALYST_TAGS`):

- **`false_positive`:** Retrains the flagged window as normal (`feedback_grad_steps`) and recalibrates the adaptive threshold upward so similar benign behavior stops triggering false alerts.
- **`false_negative`:** Purges the missed anomaly window from the normal baseline buffer and applies a bounded margin penalty (`fn_margin_weight`, decaying over `fn_ttl` steps) so the detector sharpens sensitivity around the missed pattern.
- **`default`:** Confirms the detector's verdict without altering weights.

## Live Anomaly Injector (`AnomalyInjectorFactory`)

Available scenarios adapt automatically to the active `DatasetProfile`'s semantic packs and column types:

| Scenario | Required Capability | Injected Behavior |
| :--- | :--- | :--- |
| `impossible_travel` | `geo` pack | Rapid cross-country event from a new ASN/device within a short interval |
| `brute_force_burst` | `outcome` pack | Burst of failed authentication attempts elevating failure rate |
| `bot_legacy_ua` | `user_agent` pack | Legacy OS or headless/script User-Agent from an unseen network |
| `numeric_spike` | Any `numeric` column | Extreme out-of-distribution spike in numeric features |
| `unseen_category_burst` | Any `categorical` column | Burst of never-before-seen categorical values |
| `cadence_shift` | Always available | Abnormal inter-event timing gap / off-hours cadence shift |

Custom ad-hoc JSON payloads are also supported via `AnomalyInjectorFactory.from_custom_payload()` (omitted fields inherit the entity's latest baseline values).

## SIEM Output Schemas (ECS & Splunk HEC)

- **Elasticsearch Common Schema (`--format ecs`):** Emits ECS 8.11 NDJSON with all 5 always-required Elastic Security fields (`@timestamp`, `ecs.version`, `event.kind`, `event.category`, `event.type`), plus `event.code` (`ALLOW`/`MFA`/`ALERT`/`BLOCK`), `event.severity` (`1`/`40`/`70`/`95`), `event.risk_score`, `event.risk_score_norm`, `event.duration` (ns), `event.created`, `event.outcome`, `user.{id,name,domain}`, `related.{user,ip}`, `rule.{id,name,category,ruleset}`, `message`, `tags`, `labels` (non-ECS raw fields), and preserved ECS sub-objects (`source`, `destination`, `host`, `cloud`, `user_agent`, `network`, `dns`, `http`, `url`, `tls`, `process`, `file`, `agent`). ML-only diagnostics live under `anomaly_engine`.
- **Splunk HEC (`--format splunk`):** Emits NDJSON wrapped in Splunk HTTP Event Collector envelopes (`time`, `host`, `source`, `sourcetype`, `index`, `event`).

```bash
# Stream to stdout as Elasticsearch ECS JSONL
uv run python -m cli simulate \
  --parquet data/user_7470558100220665624.parquet \
  --profile rba_dataset \
  --format ecs \
  --output -

# Stream with mid-stream anomaly injection and write Splunk HEC JSONL to disk
uv run python -m cli simulate \
  --parquet data/synthetic_transactions_synth_01.parquet \
  --profile transactions \
  --inject numeric_spike \
  --format splunk \
  --output artifacts/alerts_splunk.jsonl
```


## Adaptive Drift, Persistence & Population Enhancements (`core/siem/drift.py`)
- **Undoable Change-Point Detection (`UndoableChangePointDetector`)**: Monitors non-`BLOCK`/non-rule-escalated `MONITORING` scores (solving Drift Catch-22) with 5% upper-tail trimming, probation snapshots, and automatic rollback if a hard rule or `false_negative` fires.
- **Multi-Event Persistence & 2D Streak Model (`MultiEventPersistenceTracker`)**: Geometrically weighted sliding score with lag-1 autocorrelation ($\hat{\rho}$) SE adjustment and a 2D `[duration, mean_excess_z]` Gaussian streak detector to catch slow-and-low attacks.
- **Continuous Outlier Weight Derating (`compute_outlier_derate_weight`)**: Smoothly down-weights borderline anomalies in online MSE updates and gates anchor promotion (`w_t >= 0.25`).
- **Time-Decayed Stats & Progressive Cold-Start**: $\Delta t$-based exponential decay (`TimeDecayedStats`) with CV floor and a 3-stage cold-start severity ceiling (`ALLOW` -> `MFA` -> `ALERT` -> `BLOCK`).
- **Population / Peer-Group Sketch (`PopulationSketchTracker` in `DetectorManager`)**: Fixed-memory Count-Min Sketch + bounded distinct-user tracker for causal password-spray escalation and org-wide ASN shift annotation.
