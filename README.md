# RBA-LSTM: Adaptive Sequential Anomaly Detection Pipeline Manager

An unsupervised/semi-supervised behavioral anomaly detection framework and **Adaptive Pipeline Manager** for **any entity-level sequential event dataset** (authentication logs, payment transactions, API/access logs, numeric telemetry) using a **PyTorch LSTM/GRU Autoencoder** — supporting both batch evaluation and real-time prequential SIEM streaming.

![How the LSTM-Autoencoder flags an anomaly](docs/assets/readme.gif)

## Capabilities

- **Schema-First `DatasetProfile` & `AutoProfiler`:** Auto-profiles any local CSV, Parquet, JSONL/NDJSON (or multi-file glob) to infer timestamps, entity IDs, optional labels, cardinality-gated embeddings, skewness (`log1p`), and semantic roles (`ip`, `country`, `asn`, `outcome`, `user_agent`, `device`, `amount`). Ships built-in presets (`rba_dataset`, `ecs_auth`, `splunk_cim`, `transactions`).
- **Composable Causal Feature Engine (`core/features/`):** Always-on generic causal generators (temporal circular stats, Welford numeric z-scores & deltas, categorical novelty/change/velocity) + auto-activated semantic packs (`ip`, `geo`, `outcome`, `user_agent`) with guaranteed **batch-stream numerical parity** and zero future/label leakage.
- **Unified `PipelineManager` (`core/pipeline.py`):** Manages registered datasets, per-entity artifact namespaces (`artifacts/datasets/<dataset_id>/entities/<entity_id>/`), schema-hash freshness checks, and adaptive chronological splitting (unlabeled, clean-prefix anchored, or scattered-anomaly filtered).
- **Capability-Gated Decisions & Explainability:** 4-tier decisions (`ALLOW` / `MFA` / `ALERT` / `BLOCK`) combining ML scores with capability-gated semantic rules and declarative `CustomRuleSpec` rules, plus bilingual EN/TR per-feature explanations.
- **Profile-Driven SIEM Streaming, SDV Synthesis & Benchmarks:** Real-time prequential online learning (`core/siem/`) with semantic + generic anomaly injectors (`numeric_spike`, `unseen_category_burst`, `cadence_shift`), profile-driven SDV 2.2.0 synthesis (`GaussianCopula`, `CTGAN`, `TVAE`, `PAR`), and dataset-agnostic benchmarks.
- **Interactive Streamlit App:** Multipage workspace (`Model & Analysis`, `Data Explorer` with interactive `DatasetProfile` editor, and `SIEM Simulation`) with English/Turkish localization.

## Quickstart

```bash
# 1. Inspect built-in presets or auto-profile any CSV / Parquet / JSONL dataset
uv run python -m cli profile presets
uv run python -m cli profile inspect --source path/to/events.csv --register

# 2. Run the adaptive end-to-end pipeline (extract -> preprocess -> train -> evaluate)
uv run python -m cli pipeline register --source path/to/events.csv --dataset-id my_dataset
uv run python -m cli pipeline entities --dataset-id my_dataset
uv run python -m cli pipeline run --dataset-id my_dataset --entity-id acct_01 --autotune-preprocess

# 3. Or generate synthetic entity data for any preset/profile and stream via SIEM
uv run python -m cli synthetic --profile transactions --num-events 300 --scenario numeric_spike --output-dir data
uv run python -m cli simulate --parquet data/synthetic_transactions_*.parquet --profile transactions --format ecs --output -

# 4. Run dataset-agnostic benchmarks
uv run python -m cli benchmark all --profile transactions

# 5. Launch the interactive Streamlit application
uv run streamlit run app/main.py
```

## Documentation

Detailed guides live in the `docs/` directory:

- [**Architecture**](docs/architecture.md) — 3-part modular design (`core/`, `cli/`, `app/`), dependency rules, and managed workspace layout.
- [**Dataset Profiles & Pipeline Manager**](docs/dataset-profiles.md) — Schema-first `DatasetProfile`, `AutoProfiler`, built-in presets, declarative rules, `PipelineManager`, and model version rollback.
- [**ML Methodology & Data Integrity**](docs/ml-methodology.md) — Modular causal feature packs, adaptive chronological splitting, LSTM/GRU architecture, Mahalanobis scoring, 4-tier RBA decisions, and auto-tuning.
- [**Real-Time SIEM Streaming**](docs/siem-streaming.md) — Prequential online learning, O(1) incremental causal parity, adaptive threshold guardrails, SOC analyst feedback, and ECS / Splunk HEC outputs.
- [**ELK Quickstart (4-Step Automated Guide)**](docs/elk-quickstart.md) — Prepare an existing Elasticsearch + Kibana stack, seed demo events, run detection, and analyze results with Python scripts in `deploy/scripts/`.
- [**SIEM Integration Guide**](docs/siem-integration-guide.md) — End-to-end guide for connecting `rba_lstm` to Elasticsearch/Kibana (or custom SIEMs), index/schema contracts, and SOC `/feedback`.
- [**CLI Reference**](docs/cli-reference.md) — Command and flag documentation for `profile`, `pipeline`, `extract`, `synthetic`, `preprocess`, `train`, `evaluate`, `model`, `benchmark`, and `simulate`.
- [**Benchmarks & Drift Study**](docs/benchmarks.md) — Latency/throughput (p50/p95/p99, EPS), per-scenario eval, and behavioral drift study.
- [**Streamlit Application**](docs/streamlit-app.md) — Guided 4-step drag-and-drop Data Pipeline, Model & Analysis, live SIEM Simulation, bilingual tooltips, and interactive CLI tip bubbles.

### New to the Project?

- [**Getting Started Tutorial**](docs/getting-started.md) — Step-by-step walkthrough with synthetic data (no Kaggle account needed)
- [**Jupyter Notebook Tutorial**](notebooks/tutorial.ipynb) — Interactive end-to-end pipeline demo
- [**Glossary**](docs/glossary.md) — Quick reference for ML and project terminology
- [**Troubleshooting**](docs/troubleshooting.md) — Common issues and solutions
- [**Roadmap**](docs/roadmap.md) — Planned features, known limitations, and version targets
- [**Contributing**](CONTRIBUTION.md) — How to contribute, including good first issues

### Community

- [**Code of Conduct**](CODE_OF_CONDUCT.md) — Contributor Covenant v2.1


## Recent Elastic ML-Inspired Upgrades
- **Causal Features**: IPv6 `/32` subnetting, time-decayed Welford + relative CV floor, Dirichlet-Multinomial `cat_surprisal_*`, and 2x24 Von Mises `causal_tod_surprisal`.
- **Probabilistic Scoring & Calibration**: `OneOfNScoreModel` (`p_values`), 4-ceiling `0–100` `ScoreNormalizer`, `aggregate_two_signal`, and `FeatureEqualizer`.
- **Adaptive SIEM Streaming**: `UndoableChangePointDetector`, `MultiEventPersistenceTracker`, continuous outlier weight derating, `TimeDecayedStats`, progressive cold-start ceiling, and `PopulationSketchTracker`.
- **ECS & Decision Engine**: Strict ES mapping fix, `record`/`bucket`/`influencer` hierarchy, bidirectional post-inference rules/annotations, and dynamic Kibana `risk_score_mapping`/`severity_mapping`.
