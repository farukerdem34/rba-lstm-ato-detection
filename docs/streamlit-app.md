# Streamlit Application

The interactive web dashboard lives under `app/` and reuses `core/` directly without duplicating ML logic.

## Launching the App

Run from the project root:

```bash
uv run streamlit run app/main.py
```

Streamlit theme and layout configuration is stored in `.streamlit/config.toml`.

## Application Structure

- **`app/main.py`**: Initializes shared session state (`selected_parquet`, `sigma`, `data_dir`), configures top-level `st.navigation`, and renders the workspace sidebar.
- **`app/app_pages/model_studio.py` (*Model ve analiz*)**: Unified end-to-end workspace for a selected user Parquet file.
- **`app/app_pages/data_explorer.py` (*Veri keşfi*)**: Data acquisition, synthetic user generation, chronological session exploration, and causal feature inspection.
- **`app/utils/`**:
  - `artifacts.py`: `@st.cache_data` loaders, per-Parquet artifact path isolation (`artifacts/<stem>/processed` and `artifacts/<stem>/model`), test-window table builder, and sigma sweep helper.
  - `charts.py`: Interactive charts for anomaly timelines, training/validation loss curves, reconstruction error distributions, sigma sensitivity, and chronological split breakdowns.
  - `glossary.py`: Contextual tooltips explaining behavioral features, pipeline parameters, and imbalance-aware metrics.
  - `ui.py`: Shared state initialization, sidebar pipeline status, card headers, Parquet selector, and KPI summary row.

## Page Workflows

### 1. Model Studio (`model_studio.py`)
1. **Select a user dataset:** Choose any `.parquet` file discovered in `data/`. All preprocessed tensors and trained checkpoints are automatically isolated under `artifacts/<parquet_stem>/`.
2. **Preprocess & Auto-Tune:** Configure `seq_len`, `test_buffer`, `train_ratio`, `fail_window`, and `fast_switch_sec` manually, or click **Otomatik öner** (`core.autotune.suggest_preprocess_params`) with configurable bounds.
3. **Train & Hyperparameter Search:** Train the `LSTMAutoencoder` with live per-epoch progress and loss curve visualization, or run bounded validation-MSE hyperparameter search (`core.autotune.tune_model_hyperparams`).
4. **Analyze & Calibrate Threshold:** Inspect KPI metrics (**ATO Rank**, **FAR**, **PR-AUC**, **ROC-AUC**), explore the reconstruction error timeline and distribution, interactively adjust $\sigma$ or run **Otomatik σ bul** (`core.autotune.find_optimal_sigma`), and inspect flagged test windows row by row.

### 2. Data Explorer (`data_explorer.py`)
1. **Extract from RBA CSV:** Scan a local or Kaggle-downloaded RBA CSV for ATO-bearing candidate users and export a specific `User ID` to `data/`.
2. **Generate Synthetic User:** Create realistic single-user datasets directly in the UI with selectable attack scenarios (`impossible_travel`, `credential_stuffing`, `new_device_night`), login counts, ATO position, and noise level.
3. **Inspect Sessions & Causal Features:** View chronological Train/Val/Test split breakdowns and preview engineered causal behavioral features before preprocessing.
