# Architecture

`rba_lstm` is organized into **three modular parts** with strict, one-way dependency boundaries:

```mermaid
flowchart LR
    CLI["cli/ (CLI Layer)"] --> CORE["core/ (ML & Data Library)"]
    APP["app/ (Streamlit UI)"] --> CORE
    CORE --> DATA[("data/*.parquet")]
    CORE --> ART[("artifacts/")]
```

- **`core/`** has zero dependencies on `cli/`, `app/`, `argparse`, or `streamlit`.
- **`cli/`** depends only on `core/` and provides thin `argparse` command wrappers.
- **`app/`** depends only on `core/` (and its own `app/utils/` helpers) and never imports from `cli/`.

## Repository Layout

```text
rba_lstm/
├── core/                         # Pure ML & data-processing library
│   ├── __init__.py               # Public API re-exports
│   ├── extract.py                # Raw RBA CSV scanning & single-user export
│   ├── synthetic.py              # Realistic synthetic single-user generator
│   ├── preprocess.py             # Causal feature engineering, splitting, 3D windowing
│   ├── model.py                  # RBADataset & LSTMAutoencoder (PyTorch)
│   ├── train.py                  # Device resolution & early-stopping training loop
│   ├── evaluate.py               # Test error scoring, metrics & static plotting
│   └── autotune.py               # Automated preprocessing, HP search & sigma tuning
├── cli/                          # Command-line interface
│   ├── __init__.py
│   ├── __main__.py               # Entrypoint for `python -m cli`
│   ├── main.py                   # Unified subcommand dispatcher
│   ├── extract.py                # `extract` subcommand / standalone script
│   ├── synthetic.py              # `synthetic` subcommand / standalone script
│   ├── preprocess.py             # `preprocess` subcommand / standalone script
│   ├── train.py                  # `train` subcommand / standalone script
│   └── evaluate.py               # `evaluate` subcommand / standalone script
├── app/                          # Multipage Streamlit web application
│   ├── __init__.py
│   ├── main.py                   # Entrypoint (`uv run streamlit run app/main.py`)
│   ├── app_pages/
│   │   ├── model_studio.py       # Preprocessing, training, evaluation & inspection
│   │   └── data_explorer.py      # User extraction, synthetic data & feature preview
│   └── utils/
│       ├── __init__.py
│       ├── artifacts.py          # Cached loaders & per-user artifact path resolution
│       ├── charts.py             # Interactive charts (timeline, loss, distribution, sigma)
│       ├── glossary.py           # Contextual Turkish tooltips & metric definitions
│       └── ui.py                 # Shared state, sidebar status, cards & KPI row
├── docs/                         # Detailed project documentation
├── .streamlit/config.toml        # Streamlit theme and server configuration
├── data/                         # Extracted and synthetic single-user Parquet files
└── artifacts/                    # Processed tensors, trained models, and plots
```

## Core Module Responsibilities (`core/`)

| Module | Public Symbols | Responsibility |
| :--- | :--- | :--- |
| `core/extract.py` | `resolve_csv_path`, `list_candidate_users`, `extract_user_sessions` | Lazily scans the Kaggle RBA CSV via Polars `LazyFrame`, ranks ATO-bearing users, and writes chronologically sorted Parquet files. |
| `core/synthetic.py` | `SCENARIO_CHOICES`, `generate_synthetic_user` | Synthesizes single-user chronological login histories with configurable ATO attack scenarios (`impossible_travel`, `credential_stuffing`, `new_device_night`). |
| `core/preprocess.py` | `build_features`, `compute_split_indices`, `create_windows`, `run_preprocessing` | Computes causal behavioral features, performs chronological Train/Val/Test splitting with a pre-ATO buffer, fits `StandardScaler` and categorical vocabularies on Train only, and saves 3D PyTorch tensors. |
| `core/model.py` | `RBADataset`, `LSTMAutoencoder` | Defines the PyTorch dataset and the sequence-to-sequence LSTM-Autoencoder with learned categorical entity embeddings. |
| `core/train.py` | `available_devices`, `resolve_device`, `train_model` | Trains exclusively on normal sessions with `MSELoss`, Adam, and early stopping; persists `best_model.pt`, `val_errors.npy`, and `model_config.json`. |
| `core/evaluate.py` | `compute_test_errors`, `evaluate_predictions`, `save_anomaly_plot` | Computes per-window test reconstruction errors, calibrates threshold ($\mu + \sigma \cdot s$), computes ranking/AUC/FAR metrics, and optionally saves a static Matplotlib chart. |
| `core/autotune.py` | `suggest_preprocess_params`, `tune_model_hyperparams`, `find_optimal_sigma` | Provides bounded, leakage-free parameter recommendations, validation-MSE hyperparameter search, and automated sigma selection. |

## Data & Artifact Layout

- **Input datasets (`data/`):** Single-user chronological Parquet files (`user_<id>.parquet` or `synthetic_user_<id>.parquet`).
- **CLI default artifacts:**
  - `artifacts/processed/`: `train.pt`, `val.pt`, `test.pt`, `scaler.pkl`, `meta.json`
  - `artifacts/model/`: `best_model.pt`, `val_errors.npy`, `model_config.json`
  - `artifacts/anomaly_scores.png`: Static test reconstruction-error plot
- **Streamlit isolated artifacts:** The Streamlit app scopes artifacts per selected Parquet stem via `artifact_dirs_for_parquet()` (`artifacts/<parquet_stem>/processed/` and `artifacts/<parquet_stem>/model/`) so switching users never overwrites another user's model or tensors.
