# CLI Reference

All pipeline stages are exposed through the `cli/` package. Commands can be executed from the project root either via the unified dispatcher:

```bash
uv run python -m cli <command> [options]
```

or directly via individual command modules:

```bash
uv run cli/<command>.py [options]
```

---

## `extract` — Extract Single-User Data from RBA CSV

Streams the raw Kaggle RBA CSV via Polars `LazyFrame`, optionally lists top ATO-bearing candidate users, and saves a chronologically sorted Parquet file.

```bash
uv run python -m cli extract --user-id 7470558100220665624 --output-dir data
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset` | `str` | `dasgroup/rba-dataset` | Kaggle dataset identifier (used if local CSV is absent). |
| `--csv-name` | `str` | `rba-dataset.csv` | CSV filename inside `rba-data/` or the downloaded dataset directory. |
| `--csv-path` | `str` | `None` | Explicit path to a local RBA CSV (skips Kaggle download). |
| `--min-logins` | `int` | `100` | Minimum login count when listing candidate users. |
| `--top-k` | `int` | `10` | Number of top active candidate users to display. |
| `--user-id` | `int` | `None` | Target `User ID` to extract. If omitted, selects the most active candidate. |
| `--output-dir` | `str` | `data` | Directory where `user_<id>.parquet` is saved. |

---

## `synthetic` — Generate Synthetic Single-User Data

Generates a realistic single-user chronological RBA Parquet dataset with a configurable ATO attack scenario (no Kaggle download required).

```bash
uv run python -m cli synthetic \
  --num-logins 400 \
  --scenario impossible_travel \
  --seed 42 \
  --output-dir data
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--user-id` | `int` | `None` | Synthetic `User ID` (derived from `--seed` if omitted). |
| `--num-logins` | `int` | `400` | Total number of login rows to generate (minimum `100`). |
| `--ato-position` | `float` | `0.75` | Relative position of the ATO event on the timeline (`0.4`–`0.9`). |
| `--scenario` | `str` | `impossible_travel` | Attack pattern: `impossible_travel`, `credential_stuffing`, or `new_device_night`. |
| `--noise-level` | `float` | `0.05` | Rate of benign IP/ASN/city variation in normal traffic (`0.0`–`0.25`). |
| `--seed` | `int` | `42` | Random seed for reproducibility. |
| `--output-dir` | `str` | `data` | Directory where `synthetic_user_<id>.parquet` is saved. |

---

## `preprocess` — Feature Engineering & 3D Windowing

Computes causal features, splits chronologically into Train/Val/Test, fits `StandardScaler` and categorical vocabularies on Train only, and exports PyTorch tensors.

```bash
uv run python -m cli preprocess \
  --input-parquet data/user_7470558100220665624.parquet \
  --output-dir artifacts/processed \
  --seq-len 10 \
  --test-buffer 30
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input-parquet` | `str` | *(required)* | Input single-user Parquet file path. |
| `--output-dir` | `str` | `artifacts/processed` | Output directory for `train.pt`, `val.pt`, `test.pt`, `scaler.pkl`, `meta.json`. |
| `--seq-len` | `int` | `10` | Sliding window sequence length. |
| `--train-ratio` | `float` | `0.8` | Train fraction of the pre-buffer normal timeline. |
| `--test-buffer` | `int` | `30` | Normal rows placed before the ATO event in Test (must be `>= --seq-len`). |
| `--fail-window` | `int` | `5` | Rolling window size for `recent_fail_rate_5`. |
| `--fast-switch-sec` | `int` | `7200` | Threshold in seconds for `fast_country_switch`. |

---

## `train` — Train the LSTM-Autoencoder

Trains `LSTMAutoencoder` on normal `Train` windows with validation-based early stopping and saves the best model checkpoint and validation errors.

```bash
uv run python -m cli train \
  --data-dir artifacts/processed \
  --output-dir artifacts/model \
  --epochs 50 \
  --hidden-dim 32 \
  --lr 0.001 \
  --patience 5
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data-dir` | `str` | `artifacts/processed` | Directory containing preprocessed tensors and `meta.json`. |
| `--output-dir` | `str` | `artifacts/model` | Output directory for `best_model.pt`, `val_errors.npy`, `model_config.json`. |
| `--hidden-dim` | `int` | `32` | LSTM hidden state size. |
| `--num-layers` | `int` | `2` | Number of stacked LSTM layers in encoder and decoder. |
| `--dropout` | `float` | `0.2` | Dropout probability (active when `--num-layers > 1`). |
| `--batch-size` | `int` | `32` | Mini-batch size. |
| `--epochs` | `int` | `50` | Maximum training epochs. |
| `--lr` | `float` | `0.001` | Adam learning rate. |
| `--patience` | `int` | `5` | Early stopping patience on validation MSE. |
| `--seed` | `int` | `42` | Random seed (`numpy` and `torch`). |
| `--device` | `str` | `auto` | Compute device: `auto`, `cpu`, `cuda`, or `mps`. |

---

## `evaluate` — Evaluate & Plot Anomaly Scores

Loads the trained model and `test.pt`, computes anomaly threshold ($\mu_{\text{val}} + \sigma \cdot s_{\text{val}}$), prints ranking/AUC/FAR metrics, and saves a static reconstruction-error plot.

```bash
uv run python -m cli evaluate \
  --data-dir artifacts/processed \
  --model-dir artifacts/model \
  --sigma 3.0 \
  --plot-path artifacts/anomaly_scores.png \
  --no-show
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--data-dir` | `str` | `artifacts/processed` | Directory containing `test.pt` and `meta.json`. |
| `--model-dir` | `str` | `artifacts/model` | Directory containing `best_model.pt`, `val_errors.npy`, `model_config.json`. |
| `--batch-size` | `int` | `32` | Evaluation batch size. |
| `--sigma` | `float` | `3.0` | Standard deviation multiplier for the anomaly threshold. |
| `--plot-path` | `str` | `artifacts/anomaly_scores.png` | Output path for the Matplotlib anomaly score plot. |
| `--no-show` | `flag` | `False` | Save the plot to disk without opening an interactive window. |
