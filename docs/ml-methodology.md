# ML Methodology & Data Integrity

## Problem Formulation

Account Takeover (ATO) events are rare anomalies embedded in a user's chronological authentication history (typically 1 ATO event per user in the RBA dataset). Instead of training a supervised classifier on severely imbalanced labels or relying on static attack-IP blocklists, `rba_lstm` models a **single user's normal sequential behavior** using an **LSTM-Autoencoder**:

1. Train exclusively on normal (`Is Account Takeover == 0`) historical sequences.
2. Score incoming test windows by their numerical reconstruction error (MSE).
3. Flag windows whose reconstruction error exceeds a validation-calibrated threshold ($\mu_{\text{val}} + \sigma \cdot s_{\text{val}}$).

## Data Integrity Rules

The pipeline enforces four strict integrity constraints:

1. **Label isolation:** `Is Account Takeover` is strictly reserved for evaluation and is never included in model features.
2. **Purely behavioral features:** `Is Attack IP` is excluded from model inputs (it may only be inspected during secondary analysis).
3. **Train-only fitting:** `StandardScaler` and categorical vocabularies are `fit` exclusively on the `Train` split and applied via `transform` to `Val` and `Test`. Unseen categories map to index `0` (`<UNK>`).
4. **Strict causality:** Every temporal, cumulative, and rolling feature is computed strictly from past observations with zero future lookahead.

## Causal Feature Engineering (`core/preprocess.py`)

`build_features()` sorts sessions chronologically by `Login Timestamp`, drops non-behavioral identifier columns (`index`, `User ID`, `Round-Trip Time [ms]`), normalizes missing `Region`/`City` placeholders (`"-"` → `"Unknown"`), and engineers:

### Numeric Features (`num_cols`)
- **Session flags:** `is_private_ip` (IP starts with `10.`), `Login Successful`
- **Cyclical time encodings:** `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`
- **Inter-arrival & transition signals:** `log_time_delta` ($\log(1 + \Delta t)$), `country_changed`, `asn_changed`, `device_changed`, `prev_login_failed`, `fast_country_switch` (country changed within `fast_switch_sec`, default `7200s`)
- **Rolling failure dynamics:** `recent_fail_rate_5` — causal rolling mean of prior failed logins over `fail_window` (default `5`)
- **Causal novelty & historical frequency:** For each of `IP Address`, `ip_subnet_16`, `ASN`, `Country`, `City`, `User Agent String`, `browser_family`, `os_family`, and `Device Type`:
  - `is_new_<col>`: `1` if this is the first time the value has appeared for the user, else `0`
  - `hist_freq_<col>`: cumulative prior occurrence ratio up to the current row

### Categorical Features (`cat_cols`)
Embedded via learned PyTorch `nn.Embedding` layers:
- `Country`, `ASN`, `Device Type`, `browser_family`, `os_family`

## Chronological Splitting & Pre-ATO Buffer

Random train/test splits are never used. `compute_split_indices()` locates the first ATO row (`ato_idx`) and partitions the timeline strictly in chronological order:

```text
|<-------- Train (normal) -------->|<-- Val (normal) -->|<-- Buffer (normal) -->[ATO]... Test ...|
0                            train_end_idx        val_end_idx                 ato_idx       total_rows
```

- **`val_end_idx`**: `max(seq_len * 2, ato_idx - max(test_buffer, seq_len))`
- **`train_end_idx`**: `int(val_end_idx * train_ratio)`
- **Constraint:** `test_buffer >= seq_len` is enforced so the ATO record always has a full preceding context window in the `Test` split.

Sliding windows of length `seq_len` produce 3D tensors `(num_windows, seq_len, num_features)` and `(num_windows, seq_len, num_cat_cols)`, where each window's evaluation label `y` is the `Is Account Takeover` value of the **final step** in the window.

## Model Architecture (`core/model.py`)

`LSTMAutoencoder` combines categorical embeddings with scaled numerical inputs:

1. **Entity Embeddings:** Each categorical feature $c$ with vocabulary size $V_c$ is mapped to an embedding of dimension $\min(16, \lfloor(V_c + 1)/2\rfloor)$.
2. **Input Concatenation:** Numerical features and concatenated embeddings form the per-timestep input vector.
3. **Encoder LSTM:** Multi-layer LSTM (`hidden_dim`, `num_layers`, `dropout`) encodes the sequence; the final hidden state $h_n[-1]$ serves as the sequence bottleneck.
4. **Decoder LSTM:** The latent vector is repeated across `seq_len` timesteps and decoded by a multi-layer LSTM, followed by a linear projection reconstructing the numerical feature sequence.
5. **Objective:** Mean Squared Error (`MSELoss`) between reconstructed and input numerical sequences, trained with Adam and early stopping on validation MSE. All checkpoints are loaded with `weights_only=True`.

## Evaluation Metrics (`core/evaluate.py`)

Because ATO events represent a tiny fraction of test windows, raw **Accuracy** is not reported as a standalone success metric. Primary evaluation metrics are:

- **Threshold:** $\tau = \mu_{\text{val}} + \sigma \cdot s_{\text{val}}$, computed from `val_errors.npy`.
- **ATO Rank:** Position of the ATO window when all test windows are sorted by descending reconstruction error (`1 / N` is ideal).
- **Detected:** Whether the ATO window's reconstruction error exceeds $\tau$.
- **False Alarm Rate (FAR):** Fraction of normal (`y == 0`) test windows exceeding $\tau$.
- **PR-AUC & ROC-AUC:** Threshold-independent ranking quality across the test split.

## Automated Tuning (`core/autotune.py`)

- **`suggest_preprocess_params()`**: Recommends `seq_len`, `test_buffer`, `train_ratio`, `fail_window`, and `fast_switch_sec` within user-defined bounds using only the pre-ATO normal prefix (leakage-free).
- **`tune_model_hyperparams()`**: Randomly samples configurations from the hyperparameter grid (`hidden_dim`, `num_layers`, `dropout`, `lr`, `batch_size`) and selects the lowest **Validation MSE** (no test leakage).
- **`find_optimal_sigma()`**: Supports two modes:
  - `validation_quantile` *(leakage-free)*: Selects $\sigma$ matching the $(1 - \text{target\_far})$ quantile of validation errors.
  - `test_far_constrained` *(post-hoc analysis)*: Sweeps $\sigma$ across test errors to keep the ATO detected while minimizing FAR.
