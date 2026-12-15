# Dataset Profiles, Pipeline Manager & Model Registry

`rba_lstm` is schema-first and dataset-agnostic. Any entity-level chronological event dataset (CSV, Parquet, JSONL/NDJSON, or multi-file glob) is described by a serializable **`DatasetProfile`** (`core/schema.py`) that governs feature engineering, chronological splitting, post-inference rules, synthetic generation, and SIEM replay.

## Built-In Presets (`core/presets.py`)

Four domain presets ship out of the box and can be inspected via `uv run python -m cli profile presets`:

| Preset | Domain | Active Semantic Packs | Typical Use Case |
| :--- | :--- | :--- | :--- |
| `rba_dataset` | Kaggle RBA authentication logs | `ip`, `geo`, `outcome`, `user_agent` | Single-user Account Takeover (ATO) detection |
| `ecs_auth` | Elasticsearch Common Schema auth logs | `ip`, `geo`, `outcome`, `user_agent` | Enterprise SIEM authentication telemetry |
| `splunk_cim` | Splunk Common Information Model auth logs | `ip`, `geo`, `outcome`, `user_agent` | Splunk authentication alert pipelines |
| `transactions` | Payment / financial event streams | Generic (`temporal`, `numeric`, `categorical_novelty`) + `amount` role | Account-level payment & spend anomaly detection |

## Auto-Profiling Any Custom Dataset (`core/profiler.py`)

`AutoProfiler` samples up to `sample_rows` (default `5000`) lazily via Polars without loading large files into RAM and infers:

- **Timestamp column (`timestamp_col`)**: Detects datetime types, ISO-8601 strings, or epoch timestamps.
- **Entity column (`entity_col`)**: Identifies user/account/host/session owner columns.
- **Optional label column (`label_col`)**: Recognizes binary anomaly/fraud/ATO ground-truth columns (strictly isolated for evaluation).
- **Column dtypes (`VALID_COLUMN_DTYPES`)**: `timestamp`, `entity`, `label`, `numeric`, `categorical`, `binary`, or `ignore`.
- **Semantic roles (`VALID_SEMANTIC_ROLES`)**: `none`, `ip`, `country`, `region`, `city`, `asn`, `outcome`, `user_agent`, `browser`, `os`, `device`, `amount`, `attack_ip`.
- **Per-column feature flags (`ColumnSpec`)**:
  - `embed`: Cardinality-gated PyTorch Entity Embedding eligibility.
  - `track_novelty`: Enables causal `is_new_*` and `hist_freq_*`.
  - `track_change`: Enables binary `*_changed` transition signal.
  - `distinct_24h`: Enables causal 24-hour rolling distinct cardinality (`log_distinct_*_24h`).
  - `log_scale`: Applies `log1p` compression for skewed numeric distributions (e.g. transaction amounts).

```bash
# Auto-profile a local file or glob and register it in PipelineManager
uv run python -m cli profile inspect --source logs/*.jsonl --dataset-id api_access --register
```

## Declarative Post-Inference Rules (`CustomRuleSpec`)

Profiles can attach declarative rules that evaluate **engineered causal features** after model scoring:

```json
{
  "rule_id": "high_amount_zscore",
  "label": "causal_z_amount >= 4.0",
  "tier": "ALERT",
  "combinator": "AND",
  "conditions": [
    {"feature": "causal_z_amount", "op": ">=", "value": 4.0}
  ]
}
```

- Supported operators (`VALID_RULE_OPS`): `>=`, `>`, `<=`, `<`, `==`, `!=`.
- Supported minimum tiers (`VALID_RULE_TIERS`): `MFA`, `ALERT`, `BLOCK`.
- **Safety invariant:** Rules are strictly **max-protective post-inference overlays**—they can escalate a decision tier upward, never downgrade it, and never leak into training labels.

## Schema Hash & `PipelineManager` (`core/pipeline.py`)

Every `DatasetProfile` computes a deterministic `schema_hash()` covering columns, dtypes, semantic roles, feature packs, split policy, and rules. `PipelineManager` stores profiles at `artifacts/datasets/<dataset_id>/profile.json` and uses the schema hash to:

1. **Detect staleness:** `pipeline status` and `pipeline run` automatically skip fresh stages and re-run downstream stages whenever a profile edit changes `schema_hash()`.
2. **Prevent silent incompatibilities:** Evaluating or rolling back a checkpoint trained against a different feature schema raises `ModelCompatibilityError` / `VersionCompatibilityError`.

```bash
uv run python -m cli pipeline register --source data/events.parquet --dataset-id my_events
uv run python -m cli pipeline entities --dataset-id my_events --min-events 30
uv run python -m cli pipeline status --dataset-id my_events --entity-id acct_01
uv run python -m cli pipeline run --dataset-id my_events --entity-id acct_01 --autotune-preprocess
```

## Model Version Registry & Rollback (`core/registry.py`)

Every `train` run atomically commits an immutable snapshot under `<model_dir>/versions/<version_id>/` containing `best_model.pt`, `model_config.json`, `val_errors.npy`, and `val_error_stats.npz`, and mirrors the active version into `<model_dir>/`.

- **List versions:** `uv run python -m cli model list --model-dir artifacts/model`
- **Safe rollback:** `uv run python -m cli model rollback --model-dir artifacts/model --version <id> --data-dir artifacts/processed` (verifies `data_meta_hash` unless `--force` is passed)
- **Prune old checkpoints:** `uv run python -m cli model prune --model-dir artifacts/model --keep-last 5` (never deletes the active version)
