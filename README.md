# RBA-LSTM: Behavioral Account Takeover Detection

An unsupervised/semi-supervised anomaly detection framework for identifying **Account Takeover (ATO)** events in single-user login histories using a **PyTorch LSTM/GRU Autoencoder** — supporting both batch evaluation and real-time SIEM streaming.

![How the LSTM-Autoencoder flags an ATO login](docs/assets/readme.gif)

## Capabilities

- **Batch Pipeline & Model Studio:** Leakage-free causal feature engineering, chronological windowing, LSTM/GRU Autoencoder training (`--rnn-type lstm|gru`), auto-tuning, 4-tier RBA decisions (`ALLOW` / `MFA` / `ALERT` / `BLOCK`), and per-feature anomaly explanations.
- **Real-Time SIEM Simulation:** Prequential online-learning stream detector (`core/siem/`) with live attack injection and Elasticsearch ECS / Splunk HEC JSONL alert output.
- **Synthetic Data Generation:** Heuristic and SDV-backed (`GaussianCopula`, `CTGAN`, `TVAE`, `PAR`) single-user session generation with quality diagnostics.
- **Interactive Streamlit App:** Multipage workspace (`Model & Analysis`, `Data Explorer`, and `SIEM Simulation`) with English/Turkish localization.

## Quickstart

```bash
# Launch the Streamlit application
uv run streamlit run app/main.py
```

## Documentation

Detailed guides live in the `docs/` directory:

- [**Architecture**](docs/architecture.md) — 3-part modular design (`core/`, `cli/`, `app/`), dependency rules, file layout, and artifact isolation.
- [**ML Methodology & Data Integrity**](docs/ml-methodology.md) — Causal feature engineering, chronological splitting, LSTM/GRU model architecture, evaluation metrics, and auto-tuning.
- [**CLI Reference**](docs/cli-reference.md) — Command and flag documentation for `extract`, `synthetic`, `preprocess`, `train`, `evaluate`, `model`, `benchmark`, and `simulate`.
- [**Benchmarks & Drift Study**](docs/benchmarks.md) — Measured SIEM latency/throughput (p50/p95/p99, EPS), per-scenario batch + SIEM eval breakdown, and behavioral drift study.
- [**Streamlit Application**](docs/streamlit-app.md) — Interactive Model Studio, Data Explorer, and SIEM Simulation workflows.

## Dataset

Built for the **Risk-Based Authentication (RBA) Dataset** on Kaggle: [dasgroup/rba-dataset](https://www.kaggle.com/datasets/dasgroup/rba-dataset).

> Risk-Based Authentication (RBA) Dataset (`dasgroup/rba-dataset`). Available at: https://www.kaggle.com/datasets/dasgroup/rba-dataset
