# Architecture

`rba_lstm` is an **Adaptive Sequential Anomaly Detection Pipeline Manager** organized into **three modular layers** with strict, one-way dependency boundaries:

```mermaid
flowchart LR
    CLI["cli/ (CLI Layer)"] --> CORE["core/ (ML, Schema & Streaming Library)"]
    APP["app/ (Streamlit UI)"] --> CORE
    CORE --> DATA[("data/*.parquet")]
    CORE --> ART[("artifacts/datasets/<dataset_id>/entities/<entity_slug>/")]
```

- **`core/`** has zero dependencies on `cli/`, `app/`, `argparse`, or `streamlit`.
- **`cli/`** depends only on `core/` and provides thin `argparse` command wrappers (all 11 subcommands).
- **`app/`** depends only on `core/` (and its own `app/components/` and `app/utils/` helpers) and never imports from `cli/`.

## Repository Layout

```text
rba_lstm/
├── core/                         # Pure ML, schema, decision & streaming library
│   ├── __init__.py               # Lazy PEP 562 public API re-exports
│   ├── schema.py                 # DatasetProfile, ColumnSpec, CustomRuleSpec, schema_hash
│   ├── profiler.py               # AutoProfiler (CSV, Parquet, JSONL/glob inference)
│   ├── presets.py                # Built-in domain presets (rba_dataset, ecs_auth, splunk_cim, transactions)
│   ├── connectors.py             # Lazy Polars loaders for CSV, Parquet, JSONL/NDJSON, Kaggle RBA
│   ├── artifacts.py              # EntityWorkspace layout & artifact discovery/cleanup
│   ├── pipeline.py               # Unified PipelineManager (register, freshness, run, stream session)
│   ├── extract.py                # Lazy candidate entity discovery & chronological Parquet export
│   ├── synthetic.py              # Profile-driven heuristic & SDV synthetic entity generator
│   ├── sdv_engine.py             # SDV 2.2 synthesizers (GaussianCopula, CTGAN, TVAE, PAR) + CAG
│   ├── features/
│   │   ├── engine.py             # Modular causal FeaturePlan, batch computation & O(1) CausalStreamState
│   │   └── parsing.py            # Timestamps, binary normalization, UA/IP parsing helpers
│   ├── preprocess.py             # Adaptive chronological splitting, Train-only scaling, 3D windowing
│   ├── model.py                  # RBADataset & LSTMAutoencoder (LSTM/GRU + Entity Embeddings)
│   ├── train.py                  # Device resolution, early stopping, denoising, ReduceLROnPlateau
│   ├── registry.py               # Versioned model checkpoints, compatibility checks, rollback, prune
│   ├── evaluate.py               # MSE & Mahalanobis scoring, supervised/unsupervised metrics, plots
│   ├── scoring.py                # OneOfNScoreModel, ScoreNormalizer (0–100), FeatureEqualizer
│   ├── decision.py               # 4-tier RBA decision engine (ALLOW/MFA/ALERT/BLOCK) & rule escalation
│   ├── explain.py                # Per-feature reconstruction error attribution & plain-language reasons
│   ├── ecs.py                    # Strict ECS 8.11 dataclasses & timestamp/field validators
│   ├── autotune.py               # Bounded preprocess suggestion, HP search & sigma calibration
│   ├── benchmark.py              # Latency/EPS, per-scenario evaluation & behavioral drift study
│   └── siem/
│       ├── __init__.py           # Lazy PEP 562 re-exports (avoids eager torch import)
│       ├── schema.py             # EventRecord, SIEMAlert, Elasticsearch ECS, Splunk HEC & BucketRollupAggregator
│       ├── config.py             # Typed WorkerConfig, ElasticConfig, ApiConfig, DlqConfig, LoggingConfig
│       ├── detector.py           # StreamingDetector (prequential online learning & cold-start warmup)
│       ├── drift.py              # TimeDecayedStats, UndoableChangePointDetector, Persistence & Sketches
│       ├── manager.py            # Multi-user DetectorManager (two-level locking, LRU + idle-TTL eviction)
│       ├── state_store.py        # StateStore protocol & WAL-mode SQLiteStateStore
│       ├── _state_codec.py       # Compact RBZ1 zlib + deduplicated window state serialization
│       ├── elastic_source.py     # Elasticsearch PIT + search_after EventSource & SQLiteCursorStore
│       ├── elastic_sink.py       # Idempotent Elasticsearch Bulk AlertSink, template & ILM provisioning
│       ├── dlq.py                # Dead-letter queue protocol, JSONL & Elasticsearch DLQ backends
│       ├── logging_utils.py      # Structured JSON logging & secret redaction formatters
│       ├── worker.py             # Long-running SIEMWorker (EventSource -> DetectorManager -> AlertSink)
│       ├── api.py                # Thin FastAPI service (/health, /metrics, Bearer-auth /feedback)
│       ├── live_session.py       # LiveElasticSession & CompositeAlertSink for Streamlit live mode
│       ├── soak.py               # Multi-user 10K soak, memory & SQLite I/O benchmark harness
│       ├── adapters.py           # ParquetReplaySource, InMemorySink, JsonlFileSink, AnomalyInjectorFactory
│       └── engine.py             # SIEMSimulationEngine & prequential simulation runner
├── cli/                          # Unified CLI (`uv run python -m cli <subcommand>` / `rba-lstm <subcommand>`)
│   ├── __main__.py / main.py     # Subcommand dispatcher (11 subcommands, lazy imports)
│   ├── _profile.py               # Profile resolution helper (JSON path, preset, or dataset ID)
│   ├── profile.py                # `profile` (presets, inspect)
│   ├── pipeline.py               # `pipeline` (register, datasets, entities, status, run)
│   ├── extract.py                # `extract`
│   ├── synthetic.py              # `synthetic`
│   ├── preprocess.py             # `preprocess`
│   ├── train.py                  # `train`
│   ├── evaluate.py               # `evaluate`
│   ├── model.py                  # `model` (list, rollback, prune)
│   ├── benchmark.py              # `benchmark` (latency, scenarios, drift, all, soak)
│   ├── simulate.py               # `simulate`
│   └── worker.py                 # `worker` (Elasticsearch sidecar worker & FastAPI server)
├── app/                          # Multipage Streamlit web application
│   ├── main.py                   # Entrypoint (`uv run streamlit run app/main.py`)
│   ├── app_pages/
│   │   ├── data_explorer.py      # Guided 4-step drag-and-drop Data Pipeline (Load -> Select columns -> Preprocess -> Launch SIEM)
│   │   ├── model_studio.py       # Batch preprocessing, training & anomaly analysis
│   │   └── siem_simulation.py    # Step 4: Live auto-streaming SIEM & SOC feedback dashboard
│   ├── components/
│   │   ├── column_dnd.py         # Drag-and-drop column role mapping board (CCv2 + keyboard/select fallback)
│   │   ├── siem_elastic.py       # Live Elasticsearch SIEM & seeding controls
│   │   ├── studio_preprocess.py  # Preprocessing card + auto-bounds + CLI tip
│   │   ├── studio_train.py       # Training card + HP search + version rollback + CLI tip
│   │   └── studio_eval.py        # Evaluation controls, KPIs, ECharts plots, window inspector + CLI tip
│   ├── utils/
│   │   ├── artifacts.py          # Cached workspace loaders & evaluation helpers
│   │   ├── charts.py             # Apache ECharts builders (timeline, loss, histogram, sigma, live SIEM)
│   │   ├── glossary.py           # Localized tooltip lookup (`TERMS`)
│   │   ├── i18n.py               # Bilingual TOML translator (`en` / `tr`)
│   │   └── ui.py                 # 4-step workflow gate, progress bar, sidebar, KPI cards, CLI tip popover
│   └── locales/
│       ├── en.toml               # English UI & glossary catalog
│       └── tr.toml               # Turkish UI & glossary catalog
├── docs/                         # Project documentation
├── tests/                        # Unit, integration, i18n & Streamlit AppTest suite
├── .streamlit/config.toml        # Streamlit theme and server configuration
├── data/                         # Standalone extracted/synthetic Parquet files
└── artifacts/                    # Managed datasets, entity workspaces & versioned checkpoints
```

## Core Module Responsibilities (`core/`)

| Module | Key Symbols | Responsibility |
| :--- | :--- | :--- |
| `core/schema.py` | `DatasetProfile`, `ColumnSpec`, `CustomRuleSpec`, `RuleCondition` | Defines dataset schemas, semantic roles, feature packs, split policies, declarative rules, and deterministic `schema_hash()`. |
| `core/profiler.py` | `AutoProfiler` | Samples CSV, Parquet, JSONL, or glob sources to infer column types, semantic roles, embedding eligibility, and skewness (`log_scale`). |
| `core/presets.py` | `list_presets`, `get_preset` | Ships curated profiles for `rba_dataset`, `ecs_auth`, `splunk_cim`, and `transactions`. |
| `core/connectors.py` | `scan_source`, `resolve_rba_csv_path` | Provides lazy Polars `LazyFrame` scanning across CSV, Parquet, JSONL/NDJSON, glob patterns, and KaggleHub RBA downloads. |
| `core/artifacts.py` | `EntityWorkspace`, `entity_workspace`, `discover_dataset_ids` | Defines isolated directory paths per `(dataset_id, entity_slug)` and checks/clears stage artifacts. |
| `core/pipeline.py` | `PipelineManager` | Orchestrates dataset registration, entity extraction, freshness checks, batch pipeline execution, and SIEM stream session creation. |
| `core/features/` | `build_feature_plan`, `compute_causal_features` | Computes generic and semantic-pack causal features with zero future leakage and batch-stream numerical parity. |
| `core/preprocess.py` | `compute_split_indices`, `create_windows`, `run_preprocessing` | Performs adaptive chronological splitting, Train-only scaling/vocab fitting, and 3D PyTorch tensor export. |
| `core/model.py` | `RBADataset`, `LSTMAutoencoder` | Sequence-to-sequence Autoencoder supporting `lstm` and `gru` backbones with learned categorical entity embeddings. |
| `core/train.py` | `available_devices`, `resolve_device`, `train_model` | Trains exclusively on normal Train windows with grad clipping, optional denoising noise, `ReduceLROnPlateau`, and early stopping; commits versioned checkpoints. |
| `core/registry.py` | `list_versions`, `rollback_model`, `prune_versions` | Manages atomic versioned checkpoints under `model/versions/<version_id>/` with `data_meta_hash` compatibility guards. |
| `core/evaluate.py` | `compute_test_errors`, `run_full_evaluation`, `save_anomaly_plot` | Computes scalar MSE or Ledoit-Wolf Mahalanobis scores, supervised/unsupervised metrics, RBA decisions, and per-feature explanations. |
| `core/scoring.py` | `OneOfNScoreModel`, `ScoreNormalizer`, `FeatureEqualizer`, `piecewise_raw_score` | Calibrates upper-tail `p_values`, `0–100` anomaly scores, and per-feature equalized influence. |
| `core/decision.py` | `decide_window`, `decide_batch`, `summarize_decisions` | Maps ML scores to `ALLOW`, `MFA`, `ALERT`, `BLOCK` with max-protective post-inference rule escalation (never used as training labels). |
| `core/explain.py` | `explain_window_errors`, `format_explanation_summary` | Ranks final-timestep per-feature squared errors to surface the top-K contributing anomaly signals. |
| `core/ecs.py` | `ECSDocument`, `format_ecs_timestamp`, `validate_required_siem_fields` | Typed ECS 8.11 document models and required-field validation shared across streaming and sink layers. |
| `core/autotune.py` | `suggest_preprocess_params`, `tune_model_hyperparams`, `find_optimal_sigma` | Provides leakage-free preprocessing recommendations, validation-MSE HP search, and conformal/FAR-constrained sigma calibration. |
| `core/sdv_engine.py` | `SYNTHESIZER_CHOICES`, `generate_sdv_data` | Runs SDV 2.2 synthesizers with `FixedCombinations` (CAG) constraints and official SDV quality/diagnostic reports. |
| `core/synthetic.py` | `SCENARIO_CHOICES`, `available_synthetic_scenarios`, `generate_synthetic_entity` | Synthesizes profile-compatible single-entity Parquet datasets with domain or generic anomaly injection. |
| `core/siem/` | `StreamingDetector`, `DetectorManager`, `SQLiteStateStore`, `ElasticsearchEventSource`, `ElasticsearchAlertSink`, `SIEMWorker`, `create_app` | Real-time prequential online learning, multi-user LRU/TTL routing, WAL SQLite persistence, compact `RBZ1` codec, Elasticsearch PIT/bulk sidecar worker, FastAPI `/health`/`/metrics`/`/feedback`, and ECS/Splunk output. |
| `core/benchmark.py` | `run_latency_benchmark`, `run_scenario_eval`, `run_drift_study` | Measures CPU/GPU latency & EPS throughput, per-scenario batch/SIEM detection, and behavioral drift resilience. |

## Managed Workspace & Artifact Layout

`PipelineManager` isolates every dataset and extracted entity under `artifacts/datasets/` so multiple datasets and entities never overwrite one another:

```text
artifacts/
├── uploads/<dataset_id>/                   # User-uploaded raw files (Streamlit Step 1)
└── datasets/<dataset_id>/
    ├── profile.json                        # Saved DatasetProfile (with schema_hash & rules)
    └── entities/<entity_slug>/
        ├── events.parquet                  # Chronological single-entity events
        ├── processed/
        │   ├── train.pt / val.pt / test.pt # 3D sliding-window tensors
        │   ├── scaler.pkl                  # Train-only StandardScaler
        │   └── meta.json                   # Feature lists, vocab, split strategy, schema hash
        ├── model/
        │   ├── best_model.pt               # Active checkpoint (loaded with weights_only=True)
        │   ├── model_config.json           # Architecture, training history & active version_id
        │   ├── val_errors.npy              # Normal validation MSEs
        │   ├── val_error_stats.npz         # Ledoit-Wolf mean & precision for Mahalanobis scoring
        │   ├── registry.json               # Version registry manifest
        │   └── versions/<version_id>/      # Immutable historical checkpoint snapshots
        ├── siem/
        │   └── siem_meta.json              # Stream scaler, vocab, and profile snapshot
        └── eval/
            └── anomaly_scores.png          # Optional static evaluation plot
```

Standalone CLI commands (`preprocess`, `train`, `evaluate`, `model`) also continue to support custom flat directories such as `artifacts/processed` and `artifacts/model`.
