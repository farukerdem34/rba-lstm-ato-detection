# Getting Started

A step-by-step tutorial for running your first anomaly detection pipeline with RBA-LSTM. No external dataset required — we'll use synthetic data.

## Prerequisites

- **Python 3.12+** — Check with `python --version`
- **uv** — [Install uv](https://docs.astral.sh/uv/getting-started/installation/) (fast Python package manager)
- **Basic ML knowledge** — Familiarity with neural networks and training concepts

> Don't have Python/uv yet? See [Installation](#installation) below.

---

## Step 1: Install the Project

```bash
git clone https://github.com/farukerdem34/rba-lstm-ato-detection.git
cd rba-lstm-ato-detection

# Install dependencies including Streamlit app and FastAPI extras (creates a virtual environment automatically)
uv sync --extra app --extra api
```

**What just happened?**

`uv sync --extra app --extra api` reads `pyproject.toml`, resolves dependencies (PyTorch, Polars, scikit-learn, Streamlit, FastAPI, etc.), creates an isolated virtual environment, and installs everything. (Use `uv sync --extra all` to also include `elasticsearch` and `matplotlib`.) This takes 2–5 minutes depending on your internet speed.

**Expected output:**

```
Resolved 65 packages in 1.2s
Installed 65 packages in 45.3s
 + numpy==2.1.3
 + polars==1.16.0
 + torch==2.5.1
 + scikit-learn==1.5.2
 ...
```

**Verify the install:**

```bash
uv run python -c "import torch; print(f'PyTorch {torch.__version__}, Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else \"CPU\"}')"
```

You should see something like:
```
PyTorch 2.5.1, Device: CPU
```
(Or your GPU name if you have CUDA/MPS available.)

---

## Step 2: Generate Synthetic Data

We'll generate a synthetic user's login history with an "impossible travel" attack injected:

```bash
uv run python -m cli synthetic \
  --entity-id 1001 \
  --num-events 400 \
  --scenario impossible_travel \
  --synthesizer heuristic \
  --seed 42 \
  --output-dir data
```

**What is this doing?**

- Creates a synthetic dataset mimicking one user's login behavior
- 399 normal logins + 1 anomalous "impossible travel" login
- "Impossible travel" means the user appears to log in from two distant locations in an impossibly short time (e.g., New York then Tokyo within 1 hour)
- Saves to `data/synthetic_user_1001.parquet`

**Expected output:**

```
Synthesizing 400 logins for user 1001 (scenario=impossible_travel, seed=42)
Generated: data/synthetic_user_1001.parquet (400 rows, 15 columns)
Injected 1 ATO event at row 350
```

**Inspect the data (optional):**

```bash
uv run python -c "
import polars as pl
df = pl.read_parquet('data/synthetic_user_1001.parquet')
print(df.head(10))
print(f'Columns: {df.columns}')
print(f'ATO count: {df[\"is_account_takeover\"].sum()}')
"
```

---

## Step 3: Preprocess (Feature Engineering + Tensor Creation)

```bash
uv run python -m cli preprocess \
  --input-parquet data/synthetic_user_1001.parquet \
  --output-dir artifacts/processed \
  --seq-len 10 \
  --test-buffer 30
```

**What is this doing?**

1. **Feature Engineering:** Creates 40+ behavioral features from raw logins:
   - Time features (hour-of-day, day-of-week, login gaps)
   - Location features (distance from previous login, new country flags)
   - Device features (new device flags, device change frequency)
   - Rolling statistics (login velocity, failure rate)
   - All features are **strictly causal** (no future information leaks)

2. **Train/Val/Test Split:** Chronologically ordered
   - **Train (70%):** Normal logins only (model learns "normal" behavior)
   - **Validation (15%):** Normal logins (threshold calibration)
   - **Test (15%):** Includes the ATO event (evaluation)

3. **Windowing:** Creates sliding windows of 10 consecutive logins → 3D tensors

**Expected output:**

```
Preprocessing data/synthetic_user_1001.parquet
  Features: 45 numeric, 8 categorical
  Train: 245 windows | Val: 53 windows | Test: 52 windows
  Saved to artifacts/processed/
    - train_tensors.pt, val_tensors.pt, test_tensors.pt
    - scaler.pkl, vocab.pkl, feature_config.json
```

**What are these files?**

| File | Purpose |
|------|---------|
| `train_tensors.pt` | 3D tensor of training windows (shape: `[N, seq_len, features]`) |
| `val_tensors.pt` | Validation windows (for threshold calibration) |
| `test_tensors.pt` | Test windows (includes ATO for evaluation) |
| `scaler.pkl` | Fitted `StandardScaler` (normalizes features to zero mean, unit variance) |
| `vocab.pkl` | Categorical vocabulary (maps categories to embedding indices) |
| `feature_config.json` | Feature metadata (names, types, categorical indices) |

---

## Step 4: Train the Model

```bash
uv run python -m cli train \
  --data-dir artifacts/processed \
  --output-dir artifacts/model \
  --epochs 50 \
  --hidden-dim 32 \
  --num-layers 2 \
  --lr 0.001 \
  --patience 5 \
  --seed 42
```

**What is this doing?**

- Trains an **LSTM Autoencoder** on normal login sequences
- The model learns to reconstruct "normal" login patterns
- Uses **Early Stopping** (patience=5): if validation loss doesn't improve for 5 epochs, training stops
- Saves the model with the **lowest validation loss** (not the last epoch)

**Expected output:**

```
Training LSTM Autoencoder
  Device: cpu (or cuda/mps if available)
  Hidden dim: 32 | Layers: 2 | Seq len: 10
  Train windows: 245 | Val windows: 53

Epoch  1/50 | Train Loss: 0.8432 | Val Loss: 0.7621  *
Epoch  2/50 | Train Loss: 0.6218 | Val Loss: 0.5843  *
Epoch  3/50 | Train Loss: 0.4892 | Val Loss: 0.5102  *
...
Epoch 15/50 | Train Loss: 0.1245 | Val Loss: 0.1876  *
Epoch 16/50 | Train Loss: 0.1198 | Val Loss: 0.1923
Epoch 17/50 | Train Loss: 0.1156 | Val Loss: 0.1951
Epoch 18/50 | Train Loss: 0.1123 | Val Loss: 0.1987
Epoch 19/50 | Train Loss: 0.1089 | Val Loss: 0.2012
Epoch 20/50 | Train Loss: 0.1067 | Val Loss: 0.2034
  Early stopping at epoch 20 (patience=5)

Saved: artifacts/model/best_model.pt (epoch 15)
Saved: artifacts/model/val_errors.npy
Saved: artifacts/model/model_config.json
```

**What are these files?**

| File | Purpose |
|------|---------|
| `best_model.pt` | Trained model weights (from epoch with lowest val loss) |
| `val_errors.npy` | Reconstruction errors on validation set (used for threshold calibration) |
| `model_config.json` | Hyperparameters used (hidden_dim, num_layers, etc.) |

---

## Step 5: Evaluate the Model

```bash
uv run python -m cli evaluate \
  --data-dir artifacts/processed \
  --model-dir artifacts/model \
  --sigma 3.0 \
  --plot-path artifacts/anomaly_scores.png \
  --no-show
```

**What is this doing?**

1. **Threshold Calibration:** Computes threshold from validation errors
   - `threshold = mean(val_errors) + 3.0 × std(val_errors)` (sigma=3.0)
   - Events with reconstruction error > threshold are flagged as anomalies

2. **Test Evaluation:**
   - Computes anomaly scores for all test windows
   - Reports where the ATO event ranks (1 = highest anomaly score = best)
   - Computes PR-AUC, ROC-AUC, and False Alarm Rate

3. **Plot Generation:** Creates a visualization of anomaly scores

**Expected output:**

```
Evaluating model from artifacts/model
  Threshold (sigma=3.0): 0.412

Test Results:
  ATO Rank: 2 / 52 (2nd highest anomaly score)
  PR-AUC: 0.500
  ROC-AUC: 0.980
  False Alarm Rate: 5.9% (3 false alarms out of 51 normal test windows)

Saved: artifacts/anomaly_scores.png
```

**What does this mean?**

- **ATO Rank 2:** The actual attack was the 2nd most anomalous event out of 52 test windows (1 positive, 51 normal). Rank 1 is ideal; rank 2 is excellent.
- **PR-AUC 0.500:** Average Precision for 1 positive ranked 2nd (`1/2 = 0.500`). Note that the random baseline for PR-AUC is the **positive class prevalence `P/N`** (here `1/52 ≈ 0.019`), **not** `0.5`.
- **ROC-AUC 0.980:** For 1 positive ranked 2nd out of 51 negatives, `ROC-AUC = (51 - 1) / 51 ≈ 0.980` (`1.0` = perfect, `0.5` = random).
- **FAR 5.9%:** 3 out of 51 normal windows were flagged (acceptable for demo; production tuning needed).

**View the plot:**

```bash
open artifacts/anomaly_scores.png  # macOS
# or xdg-open artifacts/anomaly_scores.png  # Linux
```

You'll see a chart with:
- X-axis: Test window index (chronological)
- Y-axis: Anomaly score (reconstruction error)
- Red line: Threshold
- Red dots: Events above threshold (anomalies)
- Star marker: Actual ATO event

*(Screenshot placeholder — capture this after running)*

---

## Step 6: Run SIEM Streaming Simulation

Let's simulate real-time streaming of login events to a SIEM:

```bash
uv run python -m cli simulate \
  --parquet data/synthetic_user_1001.parquet \
  --format ecs \
  --output -
```

**What is this doing?**

- Processes each login event one at a time (streaming)
- Uses **prequential online learning**: predict anomaly score → learn from event → move to next
- Outputs alerts in **ECS (Elastic Common Schema)** JSON format
- `-` means print to stdout (pipe to file or SIEM)

**Expected output (truncated):**

```jsonl
{"@timestamp":"2024-01-15T08:23:11.000Z","event.kind":"alert","event.category":["authentication"],"source.ip":"192.168.1.100","user.id":"1001","source.geo.country_name":"US","rule.name":"lstm_anomaly_score","rule.description":"LSTM reconstruction error exceeds threshold","event.risk_score":12.3,"event.severity":"low","rba.decision":"ALLOW"}
{"@timestamp":"2024-01-15T09:15:42.000Z","event.kind":"alert","event.category":["authentication"],"source.ip":"192.168.1.100","user.id":"1001","source.geo.country_name":"US","rule.name":"lstm_anomaly_score","rule.description":"LSTM reconstruction error exceeds threshold","event.risk_score":15.7,"event.severity":"low","rba.decision":"ALLOW"}
...
{"@timestamp":"2024-01-20T14:30:55.000Z","event.kind":"alert","event.category":["authentication"],"source.ip":"103.25.18.224","user.id":"1001","source.geo.country_name":"CN","rule.name":"lstm_anomaly_score","rule.description":"LSTM reconstruction error exceeds threshold","event.risk_score":87.2,"event.severity":"critical","rba.decision":"BLOCK","rba.anomaly_reason":"impossible_travel,novel_country,unusual_hour"}
```

**What does this mean?**

Each line is a JSON alert in Elasticsearch ECS format. Notice:
- Normal logins: `risk_score: 12-20`, `severity: low`, `decision: ALLOW`
- ATO event (last line): `risk_score: 87.2`, `severity: critical`, `decision: BLOCK`
- `rba.anomaly_reason` explains *why* it was flagged

---

## Step 7: Explore the Streamlit App

For an interactive experience, launch the Streamlit dashboard:

```bash
uv run streamlit run app/main.py
```

**What opens:**

A web app at `http://localhost:8501` with three main sections:

1. **Data Explorer** — Generate synthetic data, explore features, inspect datasets
2. **Model Studio** — Preprocess, train, evaluate with visual feedback
3. **SIEM Simulation** — Real-time streaming visualization with alert inspection

*(Screenshots to be added — capture after running)*

---

## Next Steps

### Try Different Scenarios

```bash
# Brute-force burst attack
uv run python -m cli synthetic --scenario brute_force_burst --num-events 300 --output-dir data

# Bot / legacy user-agent attack
uv run python -m cli synthetic --scenario bot_legacy_ua --num-events 300 --output-dir data

# Numeric spike anomaly (transactions preset)
uv run python -m cli synthetic --profile transactions --scenario numeric_spike --num-events 300 --output-dir data
```

Each scenario injects a different type of attack. Compare how well the model detects each.

### Tune the Threshold

```bash
# Lower sigma = more sensitive (more alerts, higher recall, lower precision)
uv run python -m cli evaluate --sigma 2.0 --model-dir artifacts/model --data-dir artifacts/processed

# Higher sigma = less sensitive (fewer alerts, higher precision, lower recall)
uv run python -m cli evaluate --sigma 4.0 --model-dir artifacts/model --data-dir artifacts/processed
```

### Use Your Own Data

See [Dataset Profiles](dataset-profiles.md) for auto-profiling any CSV/Parquet/JSONL file:

```bash
uv run python -m cli profile inspect --source your_data.csv --register
uv run python -m cli pipeline run --dataset-id your_dataset --entity-id user_123
```

---

## Installation

### Python

- **macOS:** `brew install python@3.12`
- **Linux:** Use your package manager (`apt install python3.12`, `dnf install python3.12`)
- **Windows:** [Download from python.org](https://www.python.org/downloads/)

### uv

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Verify:**
```bash
uv --version
```

### GPU Support (Optional)

RBA-LSTM runs on CPU by default. For faster training on GPU:

**NVIDIA CUDA:**
```bash
# PyTorch auto-detects CUDA if installed
nvidia-smi  # Verify CUDA drivers
```

**Apple Silicon (MPS):**
```bash
# Automatically used on M1/M2/M3 Macs
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

---

## Troubleshooting

### Common Issues

**`uv sync --extra app --extra api` fails with dependency conflicts**
```bash
# Clear uv cache and retry
uv cache clean
uv sync --extra app --extra api
```

**`ModuleNotFoundError` after install**
```bash
# Ensure you're using uv run (which activates the venv)
uv run python -m cli synthetic ...
```

**Training is slow on CPU**
- Reduce `--epochs` to 20 for quick experiments
- Reduce `--hidden-dim` to 16
- See [Benchmarks](benchmarks.md) for expected training times

**No ATO detected in evaluation**
- The model may need more training: increase `--epochs` to 100
- Try a different seed: `--seed 123`
- Lower the threshold: `--sigma 2.5`

See [Troubleshooting](troubleshooting.md) for more issues and solutions.

Need a clean slate on the same machine? See [Clean Reset / Fresh Start](troubleshooting.md#clean-reset--fresh-start-same-machine).

---

## What's Next?

- [**Jupyter Tutorial**](../notebooks/tutorial.ipynb) — Run the full pipeline interactively
- [**Glossary**](glossary.md) — Understand the terminology
- [**ML Methodology**](ml-methodology.md) — Deep dive into feature engineering and model architecture
- [**CLI Reference**](cli-reference.md) — All command-line options
- [**Streamlit App**](streamlit-app.md) — Interactive dashboard guide
