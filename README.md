# RBA-LSTM: Behavioral Account Takeover Detection

An unsupervised/semi-supervised anomaly detection pipeline for identifying **Account Takeover (ATO)** events in user login histories using a **PyTorch LSTM-Autoencoder**.

## Overview

Account takeover events are rare, high-impact anomalies buried within normal authentication traffic. Rather than relying on supervised labels or static attack-IP blocklists, this project models a single user's sequential authentication behavior:

1. **Normal-only representation learning:** An LSTM-Autoencoder with learned entity embeddings is trained exclusively on normal chronological login sequences.
2. **Causal behavioral features:** Temporal patterns, session transitions (country, ASN, device), login failure dynamics, and novelty signals are computed strictly from past observations.
3. **Reconstruction-based scoring:** At inference time, anomalous login windows yield higher reconstruction error relative to a validation-calibrated threshold ($\mu + \sigma \cdot s$), evaluated with imbalance-aware metrics (**ATO Rank**, **PR-AUC**, **ROC-AUC**, and **False Alarm Rate**).

## Project Architecture

The repository is organized into **three modular parts** with strict dependency boundaries (`cli/` and `app/` both depend on `core/`, and never on each other):

### 1. Core Library (`core/`)
Pure Python ML and data-processing modules with zero CLI or UI dependencies:

| Module | Responsibility |
| :--- | :--- |
| `core/extract.py` | Streams the raw RBA dataset via Polars `LazyFrame`, lists candidate users, and exports chronologically sorted sessions to Parquet. |
| `core/synthetic.py` | Generates realistic single-user synthetic RBA authentication datasets with configurable ATO scenarios. |
| `core/preprocess.py` | Engineers causal features, performs chronological Train/Val/Test splitting with a pre-ATO buffer, fits scalers/vocabularies on Train only, and builds sliding-window tensors. |
| `core/model.py` | Defines `RBADataset` and `LSTMAutoencoder` (categorical entity embeddings + multi-layer LSTM encoder/decoder). |
| `core/train.py` | Trains on normal windows with early stopping and persists best weights (`best_model.pt`) and validation reconstruction errors (`val_errors.npy`). |
| `core/evaluate.py` | Calibrates the anomaly threshold from validation errors, computes test metrics (`ATO Rank`, `FAR`, `PR-AUC`, `ROC-AUC`), and saves static anomaly plots. |
| `core/autotune.py` | Leakage-free parameter recommendation for preprocessing, validation-MSE hyperparameter search, and sigma threshold calibration. |

### 2. Command-Line Interface (`cli/`)
Thin `argparse` wrappers calling `core/`. Run either via the unified dispatcher (`uv run python -m cli <command>`) or directly per module (`uv run cli/<command>.py`):

```bash
# 1. Extract a single user's chronological login history (or generate synthetic data)
uv run python -m cli extract --user-id 7470558100220665624 --output-dir data
# Optional: generate a realistic synthetic user without downloading the raw CSV
uv run python -m cli synthetic --num-logins 400 --scenario impossible_travel --seed 42 --output-dir data

# 2. Engineer causal features and build 3D sequence tensors
uv run python -m cli preprocess \
  --input-parquet data/user_7470558100220665624.parquet \
  --output-dir artifacts/processed \
  --seq-len 10 \
  --test-buffer 30

# 3. Train the LSTM-Autoencoder on normal sessions
uv run python -m cli train \
  --data-dir artifacts/processed \
  --output-dir artifacts/model \
  --epochs 50 \
  --hidden-dim 32 \
  --lr 0.001 \
  --patience 5

# 4. Evaluate on the test split and save the anomaly score plot
uv run python -m cli evaluate \
  --data-dir artifacts/processed \
  --model-dir artifacts/model \
  --sigma 3.0 \
  --plot-path artifacts/anomaly_scores.png \
  --no-show
```

### 3. Interactive Streamlit Application (`app/`)
Launch the multipage interactive demo to extract users, inspect causal features, train the LSTM-Autoencoder with live progress, and tune the anomaly threshold interactively:

```bash
uv run streamlit run app/main.py
```

The application is self-contained under `app/`:
- `app/main.py`: Multipage entrypoint using `st.navigation`.
- `app/app_pages/`: `model_studio.py` (Parquet selection, preprocessing, LSTM training, overview, and anomaly inspection) and `data_explorer.py` (real user extraction, synthetic generation, and feature inspection).
- `app/utils/`: Streamlit-specific helpers (`artifacts.py`, `charts.py`, `glossary.py`, `ui.py`) that reuse `core/` directly without duplicating ML logic.

## Design Principles

- **Leakage-free processing:** `Is Account Takeover` is strictly reserved for evaluation, `Is Attack IP` is excluded from model inputs, and all scalers, vocabularies, and rolling statistics are fit/computed causally without future lookahead.
- **Chronological integrity:** Data is split strictly by `Login Timestamp` with Train and Validation containing only normal sessions (`ATO == 0`), and `--test-buffer >= --seq-len` to preserve ATO context windows.
- **Imbalance-aware evaluation:** Prioritizes ranking and precision-recall behavior (`ATO Rank`, `PR-AUC`, `ROC-AUC`, `FAR`) over raw accuracy.

## Dataset

This project uses the **Risk-Based Authentication (RBA) Dataset** hosted on Kaggle:

- **Source:** [dasgroup/rba-dataset](https://www.kaggle.com/datasets/dasgroup/rba-dataset)

If you use this dataset or build upon this project, please cite the original RBA dataset published by `dasgroup` on Kaggle:

> Risk-Based Authentication (RBA) Dataset (`dasgroup/rba-dataset`). Available at: https://www.kaggle.com/datasets/dasgroup/rba-dataset
