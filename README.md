# RBA-LSTM: Behavioral Account Takeover Detection

An unsupervised/semi-supervised anomaly detection framework for identifying **Account Takeover (ATO)** events in single-user login histories using a **PyTorch LSTM-Autoencoder**.

![How the LSTM-Autoencoder flags an ATO login](docs/assets/readme.gif)

## Quickstart

```bash
# Generate a synthetic user (or use `extract` with the Kaggle RBA dataset)
uv run python -m cli synthetic --num-logins 400 --seed 42 --output-dir data

# Run preprocessing, training, and evaluation
uv run python -m cli preprocess --input-parquet data/synthetic_user_*.parquet
uv run python -m cli train
uv run python -m cli evaluate --no-show

# Launch the interactive Streamlit application
uv run streamlit run app/main.py
```

## Documentation

Detailed guides live in the `docs/` directory:

- [**Architecture**](docs/architecture.md) — 3-part modular design, dependency rules, file layout, and artifact isolation.
- [**ML Methodology & Data Integrity**](docs/ml-methodology.md) — Causal feature engineering, chronological splitting, model architecture, evaluation metrics, and auto-tuning.
- [**CLI Reference**](docs/cli-reference.md) — Full command and flag documentation for `extract`, `synthetic`, `preprocess`, `train`, and `evaluate`.
- [**Streamlit Application**](docs/streamlit-app.md) — Interactive Model Studio and Data Explorer workflows.

## Dataset

Built for the **Risk-Based Authentication (RBA) Dataset** on Kaggle: [dasgroup/rba-dataset](https://www.kaggle.com/datasets/dasgroup/rba-dataset).

> Risk-Based Authentication (RBA) Dataset (`dasgroup/rba-dataset`). Available at: https://www.kaggle.com/datasets/dasgroup/rba-dataset
