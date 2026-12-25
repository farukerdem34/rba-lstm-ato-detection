# Troubleshooting

Common issues and their solutions when setting up or running RBA-LSTM.

---

## Installation Issues

### `uv sync` Fails

**Error:**
```
error: Failed to download and build `torch`
```
or dependency resolution conflicts.

**Solutions:**

```bash
# 1. Clear the uv cache
uv cache clean

# 2. Remove the lockfile and virtual environment
rm -rf uv.lock .venv/

# 3. Retry
uv sync
```

If still failing, check your Python version:
```bash
python --version  # Must be >=3.12, <3.14
```

**Slow download?** uv downloads from PyPI by default. If behind a proxy or in a region with slow PyPI access, set a mirror:
```bash
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple/
uv sync
```

---

### `ModuleNotFoundError` After Installation

**Error:**
```
ModuleNotFoundError: No module named 'polars'
```

**Cause:** Running `python` directly instead of `uv run python`. The virtual environment created by uv is not activated in your shell.

**Fix:**
```bash
# Always use uv run
uv run python -m cli synthetic ...

# Or activate the environment first
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
python -m cli synthetic ...
```

---

### `ImportError: libcuda.so.1: cannot open shared object file`

**Cause:** PyTorch was installed with CUDA support but CUDA drivers are missing.

**Solution:**

Option A: Use CPU-only (simplest):
```bash
# Reinstall PyTorch CPU-only
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Option B: Install CUDA drivers:
- NVIDIA: [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
- Verify: `nvidia-smi`

---

### PyTorch Not Detecting GPU

**Check device:**
```bash
uv run python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'MPS available: {torch.backends.mps.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"
```

**If CUDA not detected:**
1. Check `nvidia-smi` works
2. Verify PyTorch was installed with CUDA:
   ```bash
   uv run python -c "import torch; print(torch.version.cuda)"
   ```
3. If None, reinstall with CUDA:
   ```bash
   uv pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

**If MPS (Apple Silicon) not detected:**
- Ensure macOS >= 12.3
- PyTorch >= 2.0 required (already satisfied by pyproject.toml)

---

## Data & Preprocessing Issues

### `ValueError: test_buffer (X) must be >= seq_len (Y)`

**Cause:** The test buffer must be at least as large as the sequence length. This prevents ATO events from being dropped during windowing.

**Fix:**
```bash
# Increase test-buffer or decrease seq-len
uv run python -m cli preprocess --seq-len 10 --test-buffer 30 ...
# or
uv run python -m cli preprocess --seq-len 5 --test-buffer 10 ...
```

---

### `ValueError: Sequence length (X) is smaller than window size (Y)`

**Cause:** Your dataset has fewer events than the sequence length.

**Fix:**
- Use a larger dataset
- Reduce `--seq-len` to match your data:
  ```bash
  uv run python -m cli preprocess --seq-len 5 ...
  ```

---

### `ValueError: Dataset is empty; at least 1 event is required`

**Cause:** No events match the filter criteria (e.g., wrong `--entity-id`).

**Fix:**
```bash
# List available entities first
uv run python -m cli extract --source data/rba-dataset.csv --top-k 10
```

---

### Preprocessing Runs But All Splits Are Empty

**Cause:** All events might be labeled as ATO, leaving nothing for Train/Val (which use only normal events).

**Fix:** Check your data:
```bash
uv run python -c "
import polars as pl
df = pl.read_parquet('data/your_file.parquet')
print(f'Total rows: {len(df)}')
print(f'ATO count: {df[\"is_account_takeover\"].sum()}')
print(f'Normal count: {len(df) - df[\"is_account_takeover\"].sum()}')
"
```

For this project, ATO count should be very small (typically 0–5 per user).

---

## Training Issues

### `RuntimeError: No training data found in ...`

**Cause:** Preprocessed tensors not found in the specified directory.

**Fix:**
1. Ensure you ran `preprocess` first
2. Check the path:
   ```bash
   ls artifacts/processed/
   # Should contain: train_tensors.pt, val_tensors.pt, test_tensors.pt
   ```
3. Pass the correct `--data-dir`:
   ```bash
   uv run python -m cli train --data-dir artifacts/processed ...
   ```

---

### Training Is Very Slow on CPU

**Expected times** (see [Benchmarks](benchmarks.md)):
- 400 events, hidden_dim=32, seq_len=10: ~2–5 minutes per 50 epochs (CPU)

**Solutions:**

1. **Reduce model size:**
   ```bash
   uv run python -m cli train --hidden-dim 16 --num-layers 1 --epochs 20 ...
   ```

2. **Reduce data size:**
   ```bash
   uv run python -m cli synthetic --num-events 200 ...
   ```

3. **Use GPU** (if available):
   ```bash
   uv run python -m cli train --device cuda ...   # NVIDIA
   uv run python -m cli train --device mps ...    # Apple Silicon
   uv run python -m cli train --device auto ...   # Auto-detect
   ```

---

### Model Not Converging (Loss Stays High)

**Symptoms:**
- Train/val loss plateaus above 0.5
- No improvement after 10+ epochs

**Solutions:**

1. **Increase learning rate:**
   ```bash
   uv run python -m cli train --lr 0.01 ...
   ```

2. **Increase model capacity:**
   ```bash
   uv run python -m cli train --hidden-dim 64 --num-layers 3 ...
   ```

3. **Check data normalization:** Ensure `scaler.pkl` was created during preprocessing.

4. **Try a different seed:**
   ```bash
   uv run python -m cli train --seed 123 ...
   ```

---

### `RuntimeError: Early stopping triggered but no model was saved`

**Cause:** Validation loss never improved below the initial value.

**Fix:**
- Increase `--epochs` to give the model more time
- Increase `--patience` to wait longer before stopping
- Check if val data has enough variance

---

## Evaluation Issues

### `ModelCompatibilityError: Model config mismatch`

**Cause:** The model was trained with different hyperparameters than what's in `model_config.json`.

**Fix:**
- Ensure you're using the correct `--model-dir` that matches the preprocessed data
- Don't mix models from different preprocessing runs
- Retrain if needed:
  ```bash
  uv run python -m cli train --data-dir artifacts/processed --output-dir artifacts/model ...
  ```

---

### `FileNotFoundError: best_model.pt not found`

**Cause:** Training didn't complete or saved to a different directory.

**Fix:**
```bash
ls artifacts/model/
# Should contain: best_model.pt, val_errors.npy, model_config.json
```

If missing, retrain.

---

### ATO Rank Is Poor (> 10)

**Cause:** The model isn't detecting the attack effectively.

**Solutions:**

1. **Lower the threshold (more sensitive):**
   ```bash
   uv run python -m cli evaluate --sigma 2.0 ...
   ```

2. **Check if the ATO is in the test set:**
   ```bash
   uv run python -c "
   import torch
   test = torch.load('artifacts/processed/test_tensors.pt', weights_only=True)
   print(f'Test windows: {test[\"windows\"].shape}')
   print(f'ATO labels: {test[\"labels\"].sum()}')
   "
   ```

3. **Try a different scenario:** Some attacks are harder to detect than others.
   ```bash
   uv run python -m cli synthetic --scenario impossible_travel ...  # Usually easiest
   ```

4. **Increase training:**
   ```bash
   uv run python -m cli train --epochs 100 --patience 10 ...
   ```

---

### `ImportError: matplotlib is required for plotting`

**Cause:** The `plot` optional dependency is not installed.

**Fix:**
```bash
uv sync --extra plot
# or
uv pip install matplotlib
```

---

## SIEM Streaming Issues

### No Alerts Generated

**Cause:** All events scored below the threshold during streaming.

**Solutions:**

1. **Check if the model was trained:** The SIEM engine needs a trained model for scoring.

2. **Lower the warmup period:**
   ```bash
   uv run python -m cli simulate --warmup-events 10 ...
   ```

3. **Check the data:** Ensure the parquet file contains the ATO event.

---

### `KeyError: 'source.ip'` in SIEM Output

**Cause:** Your dataset doesn't have the expected column names for ECS format.

**Fix:**
- Ensure your dataset has IP address columns
- Use `--format jsonl` instead of `--format ecs` for generic output
- Or register a custom dataset profile:
  ```bash
  uv run python -m cli profile inspect --source your_data.csv --register
  ```

---

### Streaming Is Very Slow

**Expected:** ~330 EPS (events per second) for full online learning + ECS output on CPU.

**Solutions:**
1. Use `--format jsonl` (faster than ECS)
2. Use `--scoring-only` (skip online learning)
3. Process in batches if real-time isn't needed

---

## Streamlit App Issues

### `streamlit: command not found`

**Fix:**
```bash
uv run streamlit run app/main.py
```

---

### App Crashes on Startup

**Error:**
```
ModuleNotFoundError: No module named 'streamlit'
```

**Fix:**
```bash
uv sync --extra app
# or
uv sync --all-extras
```

---

### Changes Don't Appear in the App

**Cause:** Streamlit caches aggressively.

**Fix:**
- Click "Rerun" in the Streamlit UI
- Or press `Ctrl+C` and restart:
  ```bash
  uv run streamlit run app/main.py
  ```

---

## Elasticsearch / ELK Issues

### Connection Refused

**Error:**
```
ConnectionError: Connection refused by localhost:9200
```

**Fix:**
1. Ensure Elasticsearch is running:
   ```bash
   curl http://localhost:9200
   ```
2. If using Docker:
   ```bash
   docker ps | grep elasticsearch
   ```
3. Start ES:
   ```bash
   docker compose up -d
   ```

See [ELK Quickstart](elk-quickstart.md) for setup instructions.

---

### Authentication Failed

**Error:**
```
AuthenticationException: security_exception
```

**Fix:**
- Set credentials:
  ```bash
  export ELASTIC_PASSWORD=your_password
  export KIBANA_PASSWORD=your_password
  ```
- Or use the setup scripts:
  ```bash
  uv run python deploy/scripts/setup_elasticsearch.py --env-file elastic/elastic-start-local/.env
  ```

---

## Clean Reset / Fresh Start (Same Machine)

Reset only the layer you need from the repository root:

### 1. Artifacts, Synthetic Data & SQLite State/Cursor DBs

Remove trained models, `PipelineManager` workspaces, synthetic Parquet files, and local SQLite state/cursor databases (`.db`, `-wal`, `-shm`):

```bash
rm -rf artifacts/ data/
```

To reset only the demo state/cursor DB without deleting other artifacts:

```bash
uv run python deploy/scripts/run_demo_detection.py --reset-state
```

*(Note: `run_elk_demo.py` resets the demo state DB by default unless `--keep-state` is passed.)*

### 2. Elasticsearch, Kibana & Sidecar Docker Volumes

- **Root `docker-compose.yml`:**
  ```bash
  docker compose down -v
  ```
- **`elastic-start-local` stack:**
  ```bash
  cd elastic/elastic-start-local && docker compose down -v
  cd ../..
  # Optional: remove elastic/ to regenerate .env credentials from scratch
  rm -rf elastic/
  ```
  To recreate the local ELK stack afterward, see [ELK Quickstart — Step 0](elk-quickstart.md#step-0-start-a-local-elasticsearch--kibana-stack-optional).

### 3. Python Virtual Environment & Caches (Full Factory Reset)

```bash
rm -rf .venv .pytest_cache
uv cache clean                 # optional: also clear uv's download cache
uv sync --all-extras           # or sidecar-only: uv sync --extra elastic --extra api
```

### 4. Verify the Clean Setup

```bash
uv run pytest -q
# If using local ELK:
uv run python deploy/scripts/run_elk_demo.py --env-file elastic/elastic-start-local/.env
```

---

## General Tips

### Enable Verbose Logging

```bash
export LOG_LEVEL=DEBUG
uv run python -m cli train ...
```

### Check System Resources

```bash
# Memory
free -h  # Linux
vm_stat  # macOS

# Disk
df -h

# CPU
top
```

Training requires ~2 GB RAM for small datasets. Large datasets (10k+ events) may need 8+ GB.

### Get Help

- [GitHub Issues](https://github.com/farukerdem34/rba-lstm-ato-detection/issues)
- [Glossary](glossary.md) — Understand the terminology
- [ML Methodology](ml-methodology.md) — Deep dive into the approach
