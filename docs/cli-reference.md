# CLI Reference

All pipeline stages are exposed through the `cli/` package. Run commands from the project root via the unified dispatcher:

```bash
uv run python -m cli <command> [options]
```

or directly as standalone modules:

```bash
uv run python cli/<command>.py [options]
```

> **Tip:** Every step in the Streamlit app (`Data Explorer`, `Model & Analysis`, `SIEM Simulation`) includes a compact **CLI** popover bubble showing the exact copy-pasteable terminal command reflecting your current parameters.

## Command Overview (11 Subcommands)

| Command | Purpose |
| :--- | :--- |
| `profile` | List built-in presets or auto-profile a local CSV/Parquet/JSONL/glob source into a `DatasetProfile`. |
| `pipeline` | Register datasets, list datasets/entities, inspect freshness status, and execute end-to-end pipelines. |
| `extract` | Discover candidate entities lazily and export a single entity's chronological events to Parquet. |
| `synthetic` | Generate a profile-driven synthetic entity Parquet dataset (Heuristic or SDV) with an anomaly scenario. |
| `preprocess` | Run leakage-free causal feature engineering, adaptive splitting, Train-only scaling, and 3D windowing. |
| `train` | Train the LSTM/GRU Autoencoder on normal windows and commit a versioned checkpoint. |
| `evaluate` | Score test windows (MSE or Mahalanobis), compute supervised/unsupervised metrics, and save plots. |
| `model` | List, roll back, or prune versioned model checkpoints in the local registry. |
| `benchmark` | Run latency/EPS, per-scenario detection, and behavioral drift benchmarks for any profile. |
| `simulate` | Replay an entity stream through the prequential online-learning SIEM engine and emit ECS / Splunk HEC JSONL. |
| `worker` | Run the Elasticsearch sidecar polling loop and optional FastAPI `/health`, `/metrics`, `/feedback` service. |

---

## `profile` — Presets & Auto-Profiling

### `profile presets`

Lists built-in presets (`rba_dataset`, `ecs_auth`, `splunk_cim`, `transactions`) or prints a preset's full JSON schema.

```bash
uv run python -m cli profile presets
uv run python -m cli profile presets --show transactions
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--show` | `str` | `None` | Print full `DatasetProfile` JSON for the named preset. |

### `profile inspect`

Samples a local CSV, Parquet, JSONL/NDJSON, or glob pattern to infer column dtypes, semantic roles, embedding eligibility, and `log1p` scaling.

```bash
uv run python -m cli profile inspect --source data/events.parquet --register
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `str` | *(required)* | Local file path or glob pattern. |
| `--dataset-id` | `str` | `None` | Override inferred `profile_id`. |
| `--name` | `str` | `None` | Human-readable dataset display name. |
| `--timestamp-col` | `str` | `None` | Explicit timestamp column override. |
| `--entity-col` | `str` | `None` | Explicit entity ID column override. |
| `--label-col` | `str` | `None` | Explicit binary anomaly label column override (evaluation only). |
| `--sample-rows` | `int` | `5000` | Number of rows sampled for schema inference. |
| `--save` | `str` | `None` | Optional file path to write `profile.json`. |
| `--register` | `flag` | `False` | Also register the inferred profile in `PipelineManager`. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

---

## `pipeline` — Adaptive Pipeline Manager

### `pipeline register`

Registers a local source, built-in preset, or existing `profile.json` under `artifacts/datasets/<dataset_id>/profile.json`.

```bash
uv run python -m cli pipeline register --preset rba_dataset
uv run python -m cli pipeline register --source data/events.csv --dataset-id my_dataset
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `str` | `None` | Local CSV, Parquet, JSONL, or glob path. |
| `--preset` | `str` | `None` | Built-in preset (`rba_dataset`, `ecs_auth`, `splunk_cim`, `transactions`). |
| `--profile-json` | `str` | `None` | Existing `profile.json` file to import. |
| `--dataset-id` | `str` | `None` | Dataset workspace slug ID. |
| `--name` | `str` | `None` | Human-readable dataset name. |
| `--timestamp-col` | `str` | `None` | Optional timestamp column override. |
| `--entity-col` | `str` | `None` | Optional entity ID column override. |
| `--label-col` | `str` | `None` | Optional binary label column override. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

### `pipeline datasets`

Lists all registered datasets in JSON format.

```bash
uv run python -m cli pipeline datasets
```

### `pipeline entities`

Lazily discovers candidate entities in a registered dataset source.

```bash
uv run python -m cli pipeline entities --dataset-id my_dataset --min-events 50 --top-k 20
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset-id` | `str` | *(required)* | Registered dataset ID. |
| `--min-events` | `int` | `20` | Minimum chronological events required per entity. |
| `--top-k` | `int` | `20` | Maximum number of candidate entities to list. |
| `--require-positive-label` | `flag` | `False` | Restrict results to entities containing at least one positive label (`1`). |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

### `pipeline status`

Inspects artifact readiness and schema-hash freshness across pipeline stages.

```bash
uv run python -m cli pipeline status --dataset-id my_dataset --entity-id acct_01
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset-id` | `str` | *(required)* | Registered dataset ID. |
| `--entity-id` | `str` | `None` | Optional extracted entity ID or slug. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

### `pipeline run`

Executes selected stages (`extract`, `preprocess`, `train`, `evaluate`) end-to-end with automatic freshness skipping unless `--force` is set.

```bash
uv run python -m cli pipeline run \
  --dataset-id my_dataset \
  --entity-id acct_01 \
  --autotune-preprocess \
  --epochs 30 \
  --rnn-type lstm \
  --sigma 3.0 \
  --save-plot
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset-id` | `str` | *(required)* | Registered dataset ID. |
| `--entity-id` | `str` | `None` | Target entity ID (auto-selects top candidate if omitted). |
| `--stages` | `list[str]` | `extract preprocess train evaluate` | Subset of stages to execute. |
| `--autotune-preprocess` | `flag` | `False` | Use `suggest_preprocess_params()` before preprocessing. |
| `--force` | `flag` | `False` | Force re-execution even when cached artifacts are fresh. |
| `--seq-len` | `int` | `10` | Sliding window length. |
| `--test-buffer` | `int` | `30` | Normal pre-anomaly test buffer size. |
| `--epochs` | `int` | `30` | Maximum training epochs. |
| `--hidden-dim` | `int` | `32` | RNN hidden dimension. |
| `--rnn-type` | `str` | `lstm` | Backbone architecture: `lstm` or `gru`. |
| `--sigma` | `float` | `3.0` | Anomaly threshold multiplier. |
| `--scoring-mode` | `str` | `mse` | Scoring mode: `mse` or `mahalanobis`. |
| `--save-plot` | `flag` | `False` | Save static evaluation plot into the entity's `eval/` directory. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

---

## `extract` — Extract Single-Entity Chronological Parquet

Lazily scans any CSV, Parquet, JSONL, glob, or Kaggle RBA source using a `DatasetProfile` and exports one entity's time-sorted events.

```bash
uv run python -m cli extract \
  --profile rba_dataset \
  --entity-id 7470558100220665624 \
  --output-dir data
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `str` | `None` | Local CSV/Parquet/JSONL path or glob (optional if defined on profile). |
| `--profile` | `str` | `None` | Path to `profile.json`, preset name, or registered dataset ID. |
| `--entity-id` | `str` | `None` | Target entity ID (defaults to top active candidate if omitted). |
| `--min-events` | `int` | `100` | Minimum events when listing candidates. |
| `--top-k` | `int` | `10` | Number of candidate entities to display. |
| `--require-positive-label` | `flag` | `False` | Filter candidates to entities with positive labels. |
| `--output-dir` | `str` | `data` | Directory where the extracted `.parquet` is written. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory for dataset ID lookups. |

---

## `synthetic` — Generate Profile-Driven Synthetic Entity Data

Synthesizes a realistic single-entity chronological Parquet dataset matching any preset or custom `DatasetProfile` (using fast rule-based generation or SDV 2.2 deep generative models).

```bash
uv run python -m cli synthetic \
  --profile transactions \
  --entity-id synth_01 \
  --num-events 300 \
  --scenario numeric_spike \
  --synthesizer heuristic \
  --seed 42 \
  --output-dir data
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--profile` | `str` | `rba_dataset` | `profile.json` path, preset name, or registered dataset ID. |
| `--entity-id` | `str` | `synth_entity_01` | Identifier assigned to the synthetic entity. |
| `--num-events` | `int` | `300` | Total chronological events to generate. |
| `--scenario` | `str` | `None` | Injected anomaly scenario: `impossible_travel`, `brute_force_burst`, `bot_legacy_ua`, `numeric_spike`, `unseen_category_burst`, `cadence_shift`. |
| `--synthesizer` | `str` | `heuristic` | Generator backend: `heuristic`, `gaussian_copula`, `ctgan`, `tvae`, `par`. |
| `--reference-parquet` | `str` | `None` | Optional real normal entity Parquet to train SDV against. |
| `--epochs` | `int` | `40` | Training epochs for neural SDV synthesizers (`ctgan`, `tvae`, `par`). |
| `--no-evaluate` | `flag` | `False` | Skip SDV quality & diagnostic report computation. |
| `--seed` | `int` | `42` | Random seed for reproducibility. |
| `--output-dir` | `str` | `data` | Output directory for the generated Parquet file. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory for dataset ID lookups. |

---

## `preprocess` — Causal Feature Engineering & 3D Windowing

Computes profile-driven strictly causal features, applies adaptive chronological splitting, fits `StandardScaler` and categorical vocabularies exclusively on Train, and saves 3D PyTorch tensors.

```bash
uv run python -m cli preprocess \
  --input-parquet data/user_7470558100220665624.parquet \
  --profile rba_dataset \
  --output-dir artifacts/processed \
  --seq-len 10 \
  --test-buffer 30
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input-parquet` | `str` | *(required)* | Input single-entity Parquet path. |
| `--profile` | `str` | `None` | `profile.json` path, preset name, or dataset ID (auto-profiled if omitted). |
| `--output-dir` | `str` | `artifacts/processed` | Directory for `train.pt`, `val.pt`, `test.pt`, `scaler.pkl`, `meta.json`. |
| `--seq-len` | `int` | `10` | Sliding window sequence length. |
| `--train-ratio` | `float` | `0.8` | Train fraction of the pre-buffer normal timeline. |
| `--test-buffer` | `int` | `30` | Normal events reserved before the anomaly in Test (`>= --seq-len`). |
| `--fail-window` | `int` | `5` | Rolling window size for causal failure rate (when `outcome` role exists). |
| `--fast-switch-sec` | `int` | `7200` | Threshold in seconds for `fast_country_switch` (when `geo` pack is active). |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

---

## `train` — Train the LSTM/GRU Autoencoder

Trains `LSTMAutoencoder` exclusively on normal Train windows with validation Early Stopping and commits a versioned checkpoint to the local model registry.

```bash
uv run python -m cli train \
  --data-dir artifacts/processed \
  --output-dir artifacts/model \
  --rnn-type lstm \
  --hidden-dim 32 \
  --num-layers 2 \
  --epochs 50 \
  --lr 0.001 \
  --patience 5
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data-dir` | `str` | `artifacts/processed` | Directory containing preprocessed tensors and `meta.json`. |
| `--output-dir` | `str` | `artifacts/model` | Output directory for active checkpoint, `val_errors.npy`, `val_error_stats.npz`, and `versions/`. |
| `--hidden-dim` | `int` | `32` | RNN hidden layer dimension. |
| `--num-layers` | `int` | `2` | Number of stacked RNN layers in encoder and decoder. |
| `--dropout` | `float` | `0.2` | Dropout probability (active when `--num-layers > 1`). |
| `--batch-size` | `int` | `32` | Training mini-batch size. |
| `--epochs` | `int` | `50` | Maximum training epochs. |
| `--lr` | `float` | `0.001` | Adam learning rate. |
| `--patience` | `int` | `5` | Early stopping patience on Validation MSE. |
| `--seed` | `int` | `42` | Random seed (`numpy` and `torch`). |
| `--device` | `str` | `auto` | Compute device: `auto`, `cpu`, `cuda`, or `mps`. |
| `--rnn-type` | `str` | `lstm` | RNN backbone: `lstm` or `gru`. |
| `--grad-clip` | `float` | `1.0` | Gradient norm clipping ceiling (`0` disables). |
| `--noise-std` | `float` | `0.0` | Gaussian denoising std added to Train numeric inputs only (`0` disables). |
| `--no-lr-scheduler` | `flag` | `False` | Disable `ReduceLROnPlateau` adaptive LR scheduler. |
| `--note` | `str` | `None` | Optional release note stored in `registry.json`. |

---

## `evaluate` — Evaluate & Plot Anomaly Scores

Computes per-window test scores (scalar MSE or Ledoit-Wolf Mahalanobis), applies 4-tier RBA decisions and optional post-inference rule escalation, prints supervised or unsupervised metrics + top-3 feature reasons, and saves a Matplotlib score chart.

```bash
uv run python -m cli evaluate \
  --data-dir artifacts/processed \
  --model-dir artifacts/model \
  --sigma 3.0 \
  --scoring-mode mse \
  --decision-mode sigma \
  --plot-path artifacts/anomaly_scores.png \
  --no-show
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data-dir` | `str` | `artifacts/processed` | Directory containing `test.pt` and `meta.json`. |
| `--model-dir` | `str` | `artifacts/model` | Directory containing `best_model.pt`, `val_errors.npy`, `model_config.json`. |
| `--batch-size` | `int` | `32` | Evaluation batch size. |
| `--sigma` | `float` | `3.0` | Standard deviation multiplier for the anomaly threshold. |
| `--scoring-mode` | `str` | `mse` | Scoring mode: `mse` or `mahalanobis`. |
| `--f-beta` | `float` | `2.0` | Beta value for F-beta summary. |
| `--decision-mode` | `str` | `sigma` | RBA tier thresholds: `sigma` or `percentile`. |
| `--no-rule-escalation` | `flag` | `False` | Disable post-inference deterministic rule escalation. |
| `--plot-path` | `str` | `artifacts/anomaly_scores.png` | Output path for the Matplotlib anomaly score plot. |
| `--no-show` | `flag` | `False` | Save plot without opening a GUI window. |

---

## `model` — Versioned Model Registry Management

Manage immutable model snapshots saved automatically during `train`.

```bash
uv run python -m cli model list --model-dir artifacts/model
uv run python -m cli model rollback --model-dir artifacts/model --version v001_20261215T200000Z --data-dir artifacts/processed
uv run python -m cli model prune --model-dir artifacts/model --keep-last 5
```

| Subcommand | Flags | Description |
| :--- | :--- | :--- |
| `model list` | `--model-dir`, `--json` | Lists all versions with active marker, val MSE, RNN type, hidden dim, schema hash, and timestamp. |
| `model rollback` | `--model-dir`, `--version`, `--data-dir`, `--force` | Restores a previous (or specified) version as active `best_model.pt` after verifying `data_meta_hash` compatibility. |
| `model prune` | `--model-dir`, `--keep-last` (default `5`) | Deletes older snapshots while always preserving the active version. |

---

## `benchmark` — Dataset-Agnostic Benchmarks

Runs latency/EPS throughput, per-scenario batch + SIEM detection, and behavioral drift studies for any `DatasetProfile`.

```bash
uv run python -m cli benchmark all --profile rba_dataset --markdown-out docs/benchmarks.md
uv run python -m cli benchmark latency --profile transactions --num-events 400 --rnn-type gru
```

| Subcommand | Key Flags | Description |
| :--- | :--- | :--- |
| `benchmark latency` | `--num-events`, `--warmup-events`, `--seq-len`, `--hidden-dim`, `--num-layers`, `--rnn-type`, `--parquet` | Measures `scoring_only`, `online_learning`, and `e2e_ecs_jsonl` mean/p50/p95/p99 latency & EPS. |
| `benchmark scenarios` | `--scenarios`, `--num-events`, `--seq-len`, `--epochs`, `--hidden-dim`, `--sigma` | Evaluates batch & SIEM detection across all profile-compatible anomaly scenarios. |
| `benchmark drift` | `--phase-a`, `--phase-b`, `--warmup-events`, `--seq-len` | Compares static vs. adaptive online learning across sudden and gradual behavioral drift. |
| `benchmark soak` | `--num-users`, `--events-per-user`, `--total-events`, `--max-active-users`, `--distribution`, `--zipf-alpha`, `--hidden-dim`, `--num-layers`, `--seq-len`, `--warmup-events`, `--rnn-type`, `--duplicate-rate`, `--out-of-order-rate`, `--feedback-interval`, `--checkpoint-interval`, `--parity-sample-size`, `--no-tracemalloc`, `--db-path` | Runs a self-contained multi-user ECS soak benchmark with LRU eviction, SQLite I/O timing, RSS/`tracemalloc` leak checks, and restart parity verification (default `--profile ecs_auth`). |
| `benchmark all` | `--num-events`, `--epochs`, `--sigma` | Executes latency, scenario, and drift benchmarks together. |

Common flags on all benchmark subcommands: `--profile` (default `rba_dataset`, or `ecs_auth` for `soak`), `--artifacts-root`, `--json-out`, `--markdown-out`, `--json`.

```bash
uv run rba-lstm benchmark soak \
  --num-users 10000 --total-events 30000 --max-active-users 1000 \
  --distribution zipf --checkpoint-interval 10000 \
  --json-out /tmp/soak.json --markdown-out /tmp/soak.md
```

---

## `simulate` — Real-Time Online-Learning SIEM Stream

Replays a single-entity Parquet through the prequential online-learning `StreamingDetector` from scratch and emits Elasticsearch ECS or Splunk HEC JSONL alerts.

```bash
uv run python -m cli simulate \
  --parquet data/user_7470558100220665624.parquet \
  --profile rba_dataset \
  --format ecs \
  --output -
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--parquet` | `str` | *(required)* | Chronological single-entity Parquet file to stream. |
| `--profile` | `str` | `None` | `profile.json` path, preset name, or dataset ID. |
| `--siem-dir` | `str` | `None` | Optional directory to persist `siem_meta.json`. |
| `--seq-len` | `int` | `10` | Sliding window sequence length. |
| `--warmup-events` | `int` | `30` | Initial warmup prefix used to initialize online weights & baseline stats. |
| `--hidden-dim` | `int` | `32` | Online RNN hidden dimension. |
| `--num-layers` | `int` | `2` | Online RNN layer count. |
| `--rnn-type` | `str` | `lstm` | Backbone: `lstm` or `gru`. |
| `--lr` | `float` | `0.005` | Online Adam learning rate. |
| `--seed` | `int` | `42` | Random seed. |
| `--format` | `str` | `ecs` | Output JSONL schema: `ecs` (Elasticsearch) or `splunk` (Splunk HEC). |
| `--output` | `str` | `-` | Output `.jsonl` path or `-` for stdout. |
| `--sigma` | `float` | `3.0` | Alert threshold multiplier. |
| `--scoring-mode` | `str` | `mse` | Scoring mode: `mse` or `mahalanobis`. |
| `--decision-mode` | `str` | `sigma` | Decision tier mode: `sigma` or `percentile`. |
| `--no-rule-escalation` | `flag` | `False` | Disable post-inference rule escalation. |
| `--adaptive-threshold` / `--no-adaptive-threshold` | `flag` | `True` | Enable or disable ALLOW-only rolling threshold adaptation. |
| `--adaptive-window` | `int` | `100` | Rolling baseline window length for adaptive thresholds. |
| `--threshold-clamp-min` / `--threshold-clamp-max` | `float` | `0.5` / `3.0` | Multiplier clamps preventing threshold collapse or runaway inflation. |
| `--fn-ttl` | `int` | `20` | Decay TTL (steps) for False Negative margin penalties. |
| `--feedback-lr-scale` | `float` | `0.5` | LR multiplier applied during SOC analyst feedback updates. |
| `--speed` | `float` | `0.0` | Optional simulated replay rate in events/sec (`0` = max speed). |
| `--inject` | `str` | `None` | Optional live anomaly scenario injected mid-stream. |
| `--max-events` | `int` | `None` | Optional cap on total streamed events. |
| `--splunk-index` | `str` | `anomaly_alerts` | Target Splunk HEC index name when `--format splunk`. |
| `--artifacts-root` | `str` | `artifacts` | Workspace root directory. |

## `worker`

Run the Elasticsearch sidecar polling loop and optional FastAPI `/health`, `/metrics`, `/feedback` service:

```bash
rba-lstm worker --config deploy/worker.yaml --ensure-template
```

Key environment variable overrides:
- **Elasticsearch TLS/mTLS:** `RBA_LSTM_ES_CA_CERTS`, `RBA_LSTM_ES_CLIENT_CERT`, `RBA_LSTM_ES_CLIENT_KEY`, `RBA_LSTM_ES_SSL_FINGERPRINT`
- **Worker API Auth & TLS/mTLS:** `RBA_LSTM_API_TOKEN`, `RBA_LSTM_API_SSL_CERTFILE`, `RBA_LSTM_API_SSL_KEYFILE`, `RBA_LSTM_API_SSL_CA_CERTS`, `RBA_LSTM_API_REQUIRE_CLIENT_CERT`
- **Logging:** `RBA_LSTM_LOG_FORMAT` (`text` | `json`), `RBA_LSTM_LOG_LEVEL` (default `INFO`)
- **Dead-Letter Queue:** `RBA_LSTM_DLQ_ENABLED` (`true`/`false`), `RBA_LSTM_DLQ_BACKEND` (`jsonl` | `elasticsearch`), `RBA_LSTM_DLQ_PATH`, `RBA_LSTM_DLQ_INDEX`
