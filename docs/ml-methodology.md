# ML Methodology & Data Integrity

## Problem Formulation

Sequential anomalies—such as Account Takeover (ATO) in authentication logs or sudden fraud bursts in payment streams—are rare events embedded in an entity's chronological history (often 1–2 positive events among hundreds of normal records, or completely unlabeled in production). Instead of training a supervised classifier on extreme class imbalance or relying solely on static blocklists, `rba_lstm` models **each entity's normal sequential behavior** using a **PyTorch LSTM/GRU Autoencoder**:

1. Train exclusively on normal (`label == 0`, or clean historical prefix when unlabeled) sequences.
2. Score incoming test windows using either scalar **Reconstruction MSE** or regularized multivariate **Mahalanobis distance**.
3. Map anomaly scores to **4-tier RBA decisions** (`ALLOW`, `MFA`, `ALERT`, `BLOCK`) with optional **post-inference rule escalation** and **per-feature explainability**.

## Non-Negotiable Data Integrity Rules

The pipeline enforces four strict ML integrity constraints across batch training, auto-tuning, and live SIEM streaming:

1. **Label isolation:** Ground-truth label columns (e.g., `Is Account Takeover`) are strictly reserved for evaluation and are **never** fed into model inputs.
2. **Purely behavioral features:** Secondary threat indicators marked with role `attack_ip` (e.g., `Is Attack IP`) are excluded from training features and kept only for post-hoc analysis.
3. **Train-only fitting:** `StandardScaler` and categorical vocabularies are `fit` exclusively on the `Train` split (or warmup prefix in SIEM mode) and applied via `transform` to `Val` and `Test`. Unseen categories map deterministically to index `0` (`<UNK>`).
4. **Strict causality:** Every temporal, cumulative, Welford z-score, novelty, and rolling window feature is computed strictly from past observations with zero future lookahead, guaranteeing **batch-stream numerical parity** between batch and `CausalStreamState` inside `core/features/engine.py`.

## Profile-Driven Causal Feature Engineering (`core/features/engine.py`)

`build_feature_plan(profile)` compiles a deterministic `FeaturePlan` from the active `DatasetProfile`. Features are grouped into always-available **generic packs** and role-activated **semantic packs**:

### Generic Packs
- **`temporal`:** Cyclical encodings (`hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`), `is_weekend`, `causal_hour_zscore` (deviation from the entity's past circular hour distribution), `log_time_delta` ($\log(1 + \Delta t)$), `log_event_count_1h`, `log_event_count_24h`.
- **`numeric`:** Binary flags plus per numeric column: scaled raw or `log1p`-compressed value (`log_<col>`), step delta (`delta_<col>`), and strictly causal Welford running z-score (`causal_z_<col>`).
- **`categorical_novelty`:** Per configured categorical column: step transition (`<col>_changed`), causal 24-hour cardinality (`log_distinct_<col>_24h`), first-seen novelty (`is_new_<col>`), and prior occurrence frequency (`hist_freq_<col>`).

### Semantic Packs (Auto-Activated by Column Roles)
- **`ip`** (requires `ip` role): `is_private_ip`, `is_new_ip_subnet_16`, `hist_freq_ip_subnet_16`.
- **`geo`** (requires `country` role): `fast_country_switch` (country changed within `fast_switch_sec`, default `7200s`).
- **`outcome`** (requires `outcome` role): `prev_failed`, `recent_fail_rate` (rolling mean over `fail_window`), `log_failed_count_1h`, `log_failed_count_24h`.
- **`user_agent`** (requires `user_agent` role): `is_legacy_or_auto_ua`, `is_new_browser_family`, `hist_freq_browser_family`, `is_new_os_family`, `hist_freq_os_family`, plus derived embedded categories `browser_family` and `os_family`.

### Categorical Entity Embeddings (`cat_cols`)
Any column with `embed=True` (plus `browser_family` and `os_family` when `user_agent` is active) is mapped via Train-only vocabulary lookup (`0 = <UNK>`) into learned PyTorch `nn.Embedding` layers of dimension $\min(16, \lfloor(V_c + 1)/2\rfloor)$.

## Adaptive Chronological Splitting (`core/preprocess.py`)

Random train/test splits are never used. `compute_split_indices()` supports four chronological `split_policy` strategies depending on dataset labels:

- **`pre_anomaly_anchor`:** Locates the first labeled anomaly (`ato_idx`), reserves `test_buffer >= seq_len` normal rows immediately before it for `Test`, and splits the preceding clean prefix into `Train` (`train_ratio`) and `Val`.
  ```text
  |<-------- Train (normal) -------->|<-- Val (normal) -->|<-- Buffer (normal) -->[ANOM]... Test ...|
  ```
- **`chronological_filter`:** Used when labeled anomalies are scattered throughout history—splits chronologically and filters out positive labels from `Train` and `Val` so the autoencoder trains strictly on normal windows.
- **`chronological_tail`:** Used for unlabeled datasets (`label_col=None`)—reserves the chronological tail for unsupervised test scoring and splits the prefix into `Train` and `Val`.
- **`auto` (default):** Automatically selects `pre_anomaly_anchor`, `chronological_filter`, or `chronological_tail` based on label availability and timeline geometry. Short histories automatically apply adaptive splitting and window padding.

Sliding windows of length `seq_len` produce 3D tensors `(num_windows, seq_len, num_features)` and `(num_windows, seq_len, num_cat_cols)`. Each window's evaluation label is the ground-truth label of its **final timestep**.

## Model Architecture & Training (`core/model.py`, `core/train.py`)

`LSTMAutoencoder` supports both **LSTM** and **GRU** backbones (`--rnn-type lstm|gru`):

1. **Entity Embeddings + Continuous Inputs:** Scaled numeric features and concatenated categorical embeddings form each timestep's input vector.
2. **Encoder (`LSTM` or `GRU`):** Multi-layer recurrent encoder (`hidden_dim`, `num_layers`, `dropout`) compresses the sequence into its final hidden state bottleneck.
3. **Decoder (`LSTM` or `GRU`):** Repeats the latent bottleneck across `seq_len` timesteps and projects back to the continuous feature dimension.
4. **Regularization & Stability:**
   - **Gradient Clipping (`grad_clip`):** Caps gradient norms (`clip_grad_norm_`) to stabilize multi-layer RNN training.
   - **Denoising Noise (`noise_std`):** Adds Gaussian noise to continuous inputs during **Training only** (Val and Test remain clean) to prevent identity memorization.
   - **Adaptive LR (`ReduceLROnPlateau`):** Automatically lowers learning rate when Validation MSE plateaus.
   - **Early Stopping & Security:** Saves the lowest Validation MSE checkpoint to a versioned registry (`core/registry.py`) and always loads checkpoints with `weights_only=True`.

## Anomaly Scoring, 4-Tier Decisions & Explainability

### Scoring Modes (`core/evaluate.py`)
- **Reconstruction MSE (`mse`):** Scalar mean squared reconstruction error across each window.
- **Mahalanobis Distance (`mahalanobis`):** Fits a Ledoit-Wolf regularized multivariate error covariance (`val_error_stats.npz`) strictly on Validation errors to account for feature correlations and heterogeneous scales.

### Metrics (Never Standalone Accuracy)
- **Supervised datasets:** `Anomaly Rank` (`1 / N` ideal), `PR-AUC`, `ROC-AUC`, `False Alarm Rate (FAR)`, `F2 / F0.5` scores, empirical anomaly percentile, and threshold detection status ($\tau = \mu_{\text{val}} + \sigma \cdot s_{\text{val}}$).
- **Unsupervised datasets:** `Test Windows`, `Flagged Rate`, `P95 Score` vs. median, `Max Score` vs. threshold, and top anomalous windows.

### 4-Tier RBA Decision Engine (`core/decision.py`)
Maps each window's anomaly score (by `sigma` thresholds `2σ / σ / 4.5σ` or empirical `percentile` thresholds `90% / 98% / 99.5%`) to:
- `ALLOW` → `MFA` → `ALERT` → `BLOCK`

When rule escalation is enabled, built-in capability-gated rules (e.g., fast country switch + new ASN, high recent fail rate, legacy/automation UA + new network) and user-defined `CustomRuleSpec` rules can **only escalate** the tier (max-protective). Rules are strictly post-inference and never become training labels.

### Per-Feature Explainability (`core/explain.py`)
Ranks squared reconstruction errors at the final timestep of each window to report the **Top-3 contributing features**, their percentage error shares, and localized EN/TR plain-language explanations.

## Automated Tuning (`core/autotune.py`)

- **`suggest_preprocess_params()`:** Analyzes pre-anomaly normal counts and Train-only timing/failure distributions (leakage-free) to recommend `seq_len`, `test_buffer`, `train_ratio`, `fail_window`, and `fast_switch_sec` within user bounds.
- **`tune_model_hyperparams()`:** Evaluates candidate architectures (`rnn_type`, `hidden_dim`, `num_layers`, `dropout`, `lr`, `batch_size`, `noise_std`) strictly on **Validation MSE** without touching Test.
- **`find_optimal_sigma()`:** Supports `validation_quantile` (leakage-free conformal quantile + IQR drift margin on validation errors) and `test_far_constrained` (post-hoc FAR-capped sensitivity sweep).

## Synthetic Data Generation (`core/sdv_engine.py`, `core/synthetic.py`)

Supports both fast `heuristic` generation and **SDV 2.2** deep generative models (`gaussian_copula`, `ctgan`, `tvae`, `par`) enforcing `FixedCombinations` (Constraint-Augmented Generation) for geo/ASN and device/UA consistency, accompanied by official SDV quality (`Column Shapes` + `Column Pair Trends`) and diagnostic (`Data Validity` + `Structure`) reports.


## Elastic ML-Inspired Causal & Probabilistic Enhancements
- **IPv6-Aware Subnets (`core/features/parsing.py`)**: `extract_ip_subnet` extracts `/16` prefixes for IPv4 and `/32` ISP prefixes for IPv6.
- **Time-Decayed Welford & Relative CV Floor (`core/features/engine.py`, `core/preprocess.py`)**: Exponentially decayed Welford Z-scores (`decay_half_life_sec = 30d`) with a relative variance floor `max(1e-3, 1e-4 * abs(mu))` (`MINIMUM_COEFFICIENT_OF_VARIATION = 1e-4`).
- **Dirichlet-Multinomial Categorical Surprisal (`core/features/engine.py`)**: Lazy $O(1)$ time-decayed counts emit strictly causal `cat_surprisal_<key>` with symmetric prior $\alpha_0 = 0.5$.
- **Multimodal Circular Time-of-Day Density (`core/features/engine.py`)**: $2 \times 24$ (weekday/weekend) decayed histogram with Von Mises kernel density ($\kappa = 4.0$) emitting `causal_tod_surprisal`.
- **Bayesian `OneOfNScoreModel` & `ScoreNormalizer` (`core/scoring.py`)**: BIC-weighted mixture of Conjugate Log-Normal (Student-$t$), Shifted Gamma, and 2-component Log-GMM (`n_val >= 24`) for calibrated upper-tail `p_values`, paired with Elastic's 3-piecewise raw score and 4-ceiling `0–100` `ScoreNormalizer` plus `FeatureEqualizer` (`equalized_z`, `feature_influence`).
