---
name: run-rba-lstm
description: Run, build, train and evaluate the rba_lstm LSTM-autoencoder ATO-detection pipeline end to end. Use when asked to run, train, evaluate, smoke-test or screenshot (plot) this project, or to verify a change to preprocess/train/evaluate/model.
---

# run-rba-lstm

RBA (Account-Takeover detection) LSTM autoencoder: a 4-stage CLI pipeline —
`src/extract_user.py` (Kaggle download) → `src/preprocess.py` → `src/train.py` →
`src/evaluate.py`. No GUI, no server. The agent path is the committed driver,
`.claude/skills/run-rba-lstm/driver.py`, which generates a synthetic RBA-schema
parquet and runs preprocess → train → evaluate on it, so no Kaggle credentials
or the ~1 GB real dataset are needed. All paths below are relative to the repo
root.

## Prerequisites

`uv` must be installed (Homebrew). Torch has no wheels for Python ≥3.13, so the
venv pins 3.12:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch polars scikit-learn numpy matplotlib kagglehub
```

(The venv already exists in this checkout; skip if `.venv/bin/python` works.)

## Run (agent path) — smoke pipeline

```bash
.venv/bin/python .claude/skills/run-rba-lstm/driver.py --epochs 5
```

Runs all three stages on synthetic data (seeded, deterministic), asserts every
artifact exists (tensors, `best_model.pt`, `val_errors.npy`, plot PNG), asserts
the ATO window crosses the anomaly threshold, and exits non-zero on any stage
failure. Takes ~15 s on CPU. Outputs land in `artifacts/smoke/`:

- `artifacts/smoke/anomaly_scores.png` — the "screenshot": reconstruction error
  vs. threshold with the ATO event marked. Read this file to confirm detection.
- `artifacts/smoke/{processed,model}/` — tensors, scaler, meta, weights.

Options: `--workdir DIR` (default `artifacts/smoke`), `--epochs N`, `--device cpu|mps|cuda`.
Use `--device mps` only when verifying GPU code paths (slower to start, same result here).

## Direct invocation (model internals)

Most PRs touch `model.py` / one function. Import it directly — scripts are plain
modules, so run with `src/` as cwd (or it on `sys.path`):

```bash
cd src && ../.venv/bin/python -c "
import torch
from model import LSTMAutoencoder
m = LSTMAutoencoder(num_dim=13, cat_dims=[3,4,5,6,7])
print(m(torch.randn(2,10,13), torch.randint(0,3,(2,10,5))).shape)  # (2,10,13)
"
```

## Run (human path)

Real data, in order (needs `~/.kaggle/kaggle.json` — absent in this checkout):

```bash
.venv/bin/python src/extract_user.py                 # -> data/user_<id>.parquet
.venv/bin/python src/preprocess.py --input-parquet data/user_<id>.parquet
.venv/bin/python src/train.py
.venv/bin/python src/evaluate.py                     # opens a plot window; add --no-show headless
```

`evaluate.py` calls `plt.show()` unless `--no-show`; with no display set
`MPLBACKEND=Agg` (the driver does this).

## Gotchas

- Scripts do `from model import ...` — they only resolve when launched as
  `python src/train.py` (script dir lands on `sys.path`) or from inside `src/`.
  `python -m src.train` fails with ModuleNotFoundError.
- Default `--device auto` picks MPS on Apple Silicon. For smoke runs pass
  `--device cpu`: deterministic and faster to start.
- Synthetic timestamps must be **monotonic**: `preprocess.py` sorts by
  `Login Timestamp`, so out-of-order rows silently move ATO rows to the middle
  and produce absurd splits (e.g. `Train: 31 | Val: 2`). The driver's generator
  is fixed; keep it that way if you edit it.
- `preprocess.py` hard-requires at least one `Is Account Takeover == 1` row,
  and `n_rows > seq_len` per split, else it raises before writing anything.
- There is no requirements/pyproject file — the `uv pip install` line above is
  the dependency list. Don't add packages to it unless a script imports them.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | venv missing/not used — run the Prerequisites block, invoke `.venv/bin/python` |
| torch install fails on Python 3.15/3.14 | `uv venv --python 3.12 .venv` (no wheels for ≥3.13) |
| `ModuleNotFoundError: No module named 'model'` | launched as module or wrong cwd — see Gotchas |
| `Veri uzunluğu (...) pencere boyutundan (...) küçük` | input user has < `--seq-len` rows; pick another `--user-id` or generate more synthetic rows |
| Plot window pops up / hangs headless | pass `--no-show` and set `MPLBACKEND=Agg` |
| `kagglehub` auth error in `extract_user.py` | expected without credentials — use the driver's synthetic path |

## Test

No test suite exists. The driver is the smoke test; there is nothing else to run.
