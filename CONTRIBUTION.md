# Contributing to RBA-LSTM

Thank you for your interest in contributing to **RBA-LSTM**! Whether you are fixing a bug, adding a new SIEM adapter, improving anomaly detection or drift handling, expanding test coverage, or updating documentation, your contributions are welcome.

Before diving in, it helps to skim the core project docs:

- [README.md](README.md) — Project overview and quickstart
- [docs/architecture.md](docs/architecture.md) — Three-layer modular architecture
- [docs/ml-methodology.md](docs/ml-methodology.md) — Feature engineering, chronological splitting, and evaluation rules
- [docs/cli-reference.md](docs/cli-reference.md) — CLI command reference
- [docs/benchmarks.md](docs/benchmarks.md) — SIEM latency, scenario evaluation, and behavioral drift benchmarks
- [docs/streamlit-app.md](docs/streamlit-app.md) — Interactive Streamlit dashboard overview

---

## 1. Development Environment Setup

### Prerequisites

- **Python** `>=3.12,<3.14`
- **[uv](https://docs.astral.sh/uv/)** for dependency and virtual environment management (dependencies are pinned in `uv.lock`)
- **Git**

### Clone and Install

```bash
git clone https://github.com/farukerdem34/rba-lstm-ato-detection.git
cd rba-lstm-ato-detection

# Install runtime, dev (pytest, ruff), and all optional extras
uv sync --group dev --extra all

# Or install only what your scenario needs:
#   uv sync --group dev --extra research            # Polars, PyArrow, Pandas, KaggleHub, SDV
#   uv sync --group dev --extra app                 # Streamlit dashboard (includes research)
#   uv sync --group dev --extra elastic --extra api # Elasticsearch sidecar worker & FastAPI
#   uv sync --group dev --extra plot                # Matplotlib static plots
```

> **Hardware Acceleration:** PyTorch automatically selects `cuda`, Apple Silicon `mps`, or `cpu` via `core.train.resolve_device()` (`--device auto|cpu|cuda|mps`). No extra setup is required to develop on CPU.

### Verify Your Setup (No External Dataset Required)

You can run the full test suite and a complete end-to-end smoke test using synthetic data without downloading the Kaggle RBA dataset:

```bash
# 1. Run the test suite
uv run pytest

# 2. Generate a synthetic single-user dataset (fast heuristic mode)
uv run python -m cli synthetic \
  --entity-id 1001 \
  --num-events 400 \
  --scenario impossible_travel \
  --synthesizer heuristic \
  --seed 42 \
  --output-dir data

# 3. Run the batch pipeline (preprocess -> train -> evaluate)
uv run python -m cli preprocess \
  --input-parquet data/synthetic_user_1001.parquet \
  --output-dir artifacts/processed \
  --seq-len 10 \
  --test-buffer 30

uv run python -m cli train \
  --data-dir artifacts/processed \
  --output-dir artifacts/model \
  --epochs 20 \
  --hidden-dim 32

uv run python -m cli evaluate \
  --data-dir artifacts/processed \
  --model-dir artifacts/model \
  --sigma 3.0 \
  --no-show

# 4. Run a real-time SIEM streaming simulation (ECS JSONL to stdout)
uv run python -m cli simulate \
  --parquet data/synthetic_user_1001.parquet \
  --format ecs \
  --output -

# 5. Launch the interactive Streamlit application
uv run streamlit run app/main.py
```

### Optional: Working with the Real Kaggle RBA Dataset

If your change requires real user histories from [dasgroup/rba-dataset](https://www.kaggle.com/datasets/dasgroup/rba-dataset):

- Place `rba-dataset.csv` inside `rba-data/` (auto-detected by `core.artifacts.detect_local_csv()`), or pass `--source /path/to/rba-dataset.csv` to `cli extract`.
- Alternatively, configure Kaggle credentials so `kagglehub` can download the dataset on demand:

```bash
uv run python -m cli extract --entity-id 7470558100220665624 --output-dir data
```

> **Never commit raw data or generated artifacts.** `data/`, `artifacts/`, `*.csv`, and `*.zip` are intentionally ignored in `.gitignore`.

### AI Coding Agents & MCP Setup

This repository ships agent guidelines in [`.agents/AGENTS.md`](.agents/AGENTS.md) and bundled skills under `.agents/skills/` (symlinked from `.claude/skills/`).

To let AI coding agents query the local code knowledge graph instead of brute-force grep/glob, install **[`codebase-memory-mcp`](https://github.com/DeusData/codebase-memory-mcp)**:

```bash
# macOS / Linux (recommended)
curl -fsSL https://raw.githubusercontent.com/DeusData/codebase-memory-mcp/main/install.sh | bash

# Alternative (cross-platform PyPI wrapper)
pip install codebase-memory-mcp
```

For Windows or manual binaries, download the archive for your platform from the [GitHub Releases](https://github.com/DeusData/codebase-memory-mcp/releases) page.

After installation:

1. Restart your IDE or coding agent so it loads the registered MCP server.
2. On first use, run `index_repository` on the repository root (project name: `rba_lstm`).

> **Skills note:** `ponytail` is already bundled in `.agents/skills/`. The `atomic-commits` skill referenced in `.agents/AGENTS.md` should be installed in your agent environment if you use it; otherwise follow the commit guidelines in Section 8 below.

---

## 2. Project Structure & Dependency Boundaries

`rba_lstm` enforces a strict one-way, three-layer architecture:

```text
rba_lstm/
├── core/                 # Pure ML, synthesis, decision, registry, benchmark & SIEM library
│   ├── extract.py        # Polars LazyFrame RBA CSV scanner & single-user Parquet exporter
│   ├── synthetic.py      # Single-user synthetic session generator & ATO scenario injector
│   ├── sdv_engine.py     # SDV synthesizers (GaussianCopula, CTGAN, TVAE, PAR) + CAG
│   ├── preprocess.py     # Causal feature engineering, chronological splits, 3D windowing
│   ├── model.py          # RBADataset & LSTMAutoencoder (LSTM / GRU + Entity Embeddings)
│   ├── train.py          # Normal-only training loop, early stopping, Mahalanobis stats
│   ├── evaluate.py       # Test scoring, ranking/AUC/FAR metrics, static plot export
│   ├── autotune.py       # Leakage-free parameter suggestion, HP search, sigma calibration
│   ├── decision.py       # 4-tier RBA decision engine (ALLOW / MFA / ALERT / BLOCK)
│   ├── explain.py        # Per-feature reconstruction error attribution & reason templates
│   ├── registry.py       # Immutable model versioning, schema compatibility, rollback & prune
│   ├── artifacts.py      # Workspace discovery & per-Parquet artifact path isolation
│   ├── benchmark.py      # SIEM latency, per-scenario eval, and behavioral drift benchmarks
│   ├── features/
│   │   ├── engine.py     # Modular causal FeaturePlan, batch features & O(1) CausalStreamState
│   │   └── parsing.py    # Timestamps, binary normalization, UA/IP parsing helpers
│   └── siem/             # Real-time prequential online-learning & Elasticsearch sidecar package
│       ├── schema.py     # EventRecord, SIEMAlert, Elasticsearch ECS, Splunk HEC & rollups
│       ├── detector.py   # StreamingDetector (online learning, cold-start warmup)
│       ├── manager.py    # Multi-user DetectorManager (two-level locking, LRU + idle-TTL)
│       ├── state_store.py # StateStore protocol & WAL-mode SQLiteStateStore
│       ├── elastic_source.py # Elasticsearch PIT + search_after EventSource & cursor store
│       ├── elastic_sink.py   # Elasticsearch Bulk AlertSink, template & ILM provisioning
│       ├── worker.py     # Long-running SIEMWorker orchestrator
│       ├── api.py        # Thin FastAPI service (/health, /metrics, /feedback)
│       ├── engine.py     # SIEMSimulationEngine & prequential runner
│       └── adapters.py   # EventSource / AlertSink protocols, ParquetReplaySource, sinks
├── cli/                  # Thin argparse wrappers calling core/ (`python -m cli <cmd>`)
│   ├── main.py           # Unified dispatcher (11 subcommands, lazy imports)
│   └── ...               # profile, pipeline, extract, synthetic, preprocess, train,
│                         # evaluate, model, benchmark, simulate, worker
├── app/                  # Multipage Streamlit dashboard calling core/
│   ├── main.py           # Entrypoint (`uv run streamlit run app/main.py`)
│   ├── app_pages/        # model_studio.py, data_explorer.py, siem_simulation.py
│   ├── components/       # studio_preprocess.py, studio_train.py, studio_eval.py
│   ├── locales/          # Bilingual UI catalogs: en.toml and tr.toml
│   └── utils/            # artifacts.py, charts.py, glossary.py, i18n.py, ui.py
└── tests/                # Pytest suite (batch, SIEM, SDV, versioning, autotune, i18n, benchmarks)
```

### Boundary Rules

- **`core/`** must have **zero** dependencies on `cli/`, `app/`, `argparse`, or `streamlit`.
- **`cli/`** depends only on `core/`. Expose all paths and hyperparameters via `argparse` rather than hardcoding them, and support running both via `uv run python -m cli <cmd>` and directly as `uv run cli/<cmd>.py`.
- **`app/`** depends only on `core/` and `app/utils/`. Never import from `cli/`. Keep per-user artifacts isolated via `core.artifacts.artifact_dirs_for_parquet()` and `core.artifacts.siem_dir_for_parquet()`.

---

## 3. Critical ML & Data Integrity Rules

Pull requests that violate any of the following invariants will not be accepted:

1. **Zero Data Leakage**
   - `Is Account Takeover` is **strictly** an evaluation label and must never enter model features.
   - `Is Attack IP` is excluded from training features to keep the model purely behavioral (secondary analysis/validation only).
   - `StandardScaler` and categorical vocabularies must be `fit` **exclusively on the Train split** (or SIEM warmup baseline) and only `transform`ed on Validation/Test splits. Unseen categories map to index `0` (`<UNK>`).
   - All rolling, cumulative, and temporal features must be **strictly causal** (past-looking only; zero future lookahead).
2. **Batch / Stream Feature Parity**
   - Any feature added or modified in `core/features/engine.py` (batch path) must remain numerically consistent with `CausalStreamState` in `core/features/engine.py`. Parity is verified by `tests/test_siem_stream.py::test_stream_features_match_batch_preprocess`.
3. **Chronological Splitting & Pre-ATO Buffer**
   - Never use random `train_test_split`. All timelines are strictly ordered by `Login Timestamp`.
   - Train and Validation splits must contain only normal (`ATO == 0`) sessions.
   - `test_buffer >= seq_len` must be preserved so ATO sessions retain a complete preceding context window.
4. **Post-Inference Rules Only**
   - Deterministic rules in `core/decision.py` perform strictly post-inference max-protective tier escalation and must never be used as training labels.
5. **Evaluation Discipline**
   - Because ATO events are extremely rare (typically 1 per user), never report raw **Accuracy** as a standalone success metric. Use **ATO Rank**, **PR-AUC**, **ROC-AUC**, **FAR**, and supplementary **F-beta** scores.
6. **Reproducibility & Model Security**
   - Keep random seeds (`numpy`, `torch`) configurable and deterministic.
   - Always use `weights_only=True` in `torch.load` calls, and avoid pickle for new artifact metadata (persist scalers/configs in JSON or NumPy formats).

---

## 4. Coding, UI & Localization Standards

- **Core stack:** Use `polars` for data processing, `torch` for modeling, and `scikit-learn` for scaling and metrics.
- **Bilingual Streamlit UI (`app/locales/`):**
  - The UI supports **English (`en.toml`)** and **Turkish (`tr.toml`)** via `app.utils.i18n.t()`.
  - Never hardcode user-facing UI copy in `app/`. Add every new translation key to **both** `app/locales/en.toml` and `app/locales/tr.toml` with identical format placeholders (e.g., `{name}`, `{count}`).
  - Verify localization integrity with:
    ```bash
    uv run pytest tests/test_i18n.py
    ```
- **Model Versioning:** When modifying checkpoint files or metadata schemas in `core/train.py`, `core/registry.py`, or `core/evaluate.py`, maintain backward compatibility and schema hash validation (`tests/test_model_versioning.py`).

---

## 5. Testing & Benchmarking

Run the full test suite before opening a PR:

```bash
uv run pytest
```

Run targeted test files while iterating on a specific subsystem:

| Area | Command |
| :--- | :--- |
| Core pipeline, leakage & edge cases | `uv run pytest tests/test_audit_fixes.py tests/test_phase1_phase2.py` |
| SIEM online learning, guardrails & ECS/Splunk | `uv run pytest tests/test_siem_stream.py` |
| Autotuning & sigma calibration | `uv run pytest tests/test_autotune_improvements.py` |
| Model versioning & rollback | `uv run pytest tests/test_model_versioning.py` |
| Synthetic & SDV generators | `uv run pytest tests/test_sdv_synthetic.py` |
| Streamlit i18n key/placeholder parity | `uv run pytest tests/test_i18n.py` |
| Benchmark harness | `uv run pytest tests/test_benchmarks.py` |

If your change impacts SIEM streaming performance, detection rates, or behavioral drift adaptation, reproduce and inspect the benchmark suite:

```bash
uv run python -m cli benchmark latency
uv run python -m cli benchmark scenarios
uv run python -m cli benchmark drift
# Or regenerate Sections 1–3 into a separate file (without overwriting the 10K soak section in docs/benchmarks.md):
uv run python -m cli benchmark all --markdown-out benchmarks_latest.md
```

---

## 6. Start Here: Good First Issues

New to the project? These contributions are beginner-friendly, well-scoped, and don't require deep ML knowledge.

### Quick Wins (1–4 hours)

| Task | Skills Needed | Where to Start |
|------|--------------|----------------|
| **Fix typos in docs** | Reading, writing | `docs/*.md`, `README.md` |
| **Add missing translations** | Turkish or English | `app/locales/en.toml`, `app/locales/tr.toml` |
| **Improve error messages** | Python basics | `core/preprocess.py`, `core/train.py` error paths |
| **Write a new test case** | pytest, Python | `tests/` — pick an untested edge case |

### Medium Effort (1–2 days)

| Task | Skills Needed | Where to Start |
|------|--------------|----------------|
| **Add a new synthetic scenario** | Python, basic ML concepts | `core/synthetic.py` — follow `impossible_travel` pattern |
| **Improve a CLI help message** | argparse, Python | `cli/*.py` — `add_arguments()` functions |
| **Create a benchmark script** | Python, timing | `core/benchmark.py` — add a new benchmark type |
| **Enhance Streamlit chart** | Streamlit, Apache ECharts | `app/utils/charts.py` |

### Advanced (3–5 days)

| Task | Skills Needed | Where to Start |
|------|--------------|----------------|
| **10K-user load & memory soak test (`P2.1`)** | Python, profiling, pytest | `core/siem/manager.py`, `core/benchmark.py` — see [docs/roadmap.md](docs/roadmap.md) |
| **FastAPI auth / mTLS & DLQ (`P2.2`)** | FastAPI, security, JSON logging | `core/siem/api.py`, `core/siem/worker.py` — see [docs/roadmap.md](docs/roadmap.md) |
| **Optional Redis `StateStore` / Kafka `EventSource` (`P2.3`)** | Python protocols, Redis/Kafka | `core/siem/state_store.py`, `core/siem/adapters.py` |
| **Live Splunk `EventSource` / `AlertSink` (`P3.1`)** | Python, Splunk REST / HEC | `core/siem/adapters.py`, `core/siem/schema.py` |

### Finding Good First Issues on GitHub

Browse issues labeled **`good first issue`** on GitHub:
→ [github.com/farukerdem34/rba-lstm-ato-detection/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22](https://github.com/farukerdem34/rba-lstm-ato-detection/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

**Tips for your first PR:**
1. Comment on the issue before starting (so we know you're working on it)
2. Ask questions — we're happy to help
3. Keep your PR small and focused
4. Reference the issue number in your PR (e.g., "Fixes #42")

---

## 7. Ways to Contribute

Looking for a place to start? High-impact areas include:

- **SIEM Integrations (`core/siem/adapters.py`, `core/siem/schema.py`):** Implement new `EventSource` / `AlertSink` adapters (e.g., Kafka, Webhook, CEF/LEEF formatters) without coupling `core/` to heavyweight runtime services.
- **Drift & Online Learning Stability (`core/siem/engine.py`):** Improve adaptive thresholding, drift recovery, and SOC analyst feedback mechanisms (see the drift study in [docs/benchmarks.md](docs/benchmarks.md)).
- **Synthetic Attack Scenarios (`core/synthetic.py`, `core/siem/adapters.py`):** Add realistic ATO patterns and corresponding behavioral tests.
- **Model & Scoring Experiments (`core/model.py`, `core/evaluate.py`, `core/explain.py`):** Explore alternative sequence architectures, calibration strategies, or feature attribution methods while maintaining leakage-free evaluation.
- **Streamlit UX & Localization (`app/`):** Enhance interactive diagnostics, charts, or translation quality across `en.toml` and `tr.toml`.
- **Documentation & Examples (`docs/`):** Keep architecture, CLI reference, and methodology guides synchronized with newly added commands and flags.
- **Bug Reports:** Open an issue with your Python/OS/PyTorch version, exact CLI command or UI steps, seed/parameters (if synthetic), and full traceback.

---

## 8. Git & Pull Request Workflow

1. **Fork & Branch:** Fork the repository and create a focused feature or fix branch from `main`:
   ```bash
   git checkout -b feat/short-description
   # or
   git checkout -b fix/short-description
   ```
2. **Atomic Commits:** Keep each commit small, self-contained, and focused on a single logical change with a clear imperative subject line (for example, `Add Kafka EventSource adapter for SIEM streaming`). Do not bundle unrelated refactors, formatting sweeps, and feature changes in the same commit.
3. **Add Tests:** Every bug fix should include a regression test, and every new feature should include unit/integration tests under `tests/`.
4. **Update Docs:** If you add or change CLI flags, core APIs, or UI workflows, update the corresponding document under `docs/` (and `app/locales/*.toml` for UI strings).
5. **Open a Pull Request:** Target `main` and include:
   - A concise summary of **what** changed and **why**
   - Verification commands run (e.g., `uv run pytest`, benchmarks, or CLI/UI checks)
   - Screenshots or sample CLI output for UI or CLI changes

### Pre-PR Checklist

- [ ] Architecture boundaries respected (`core/` has no `cli/` or `app/` imports)
- [ ] No data leakage, future lookahead, or random train/test splitting introduced
- [ ] Batch and SIEM streaming feature parity preserved (if features changed)
- [ ] `torch.load` calls retain `weights_only=True`
- [ ] `app/locales/en.toml` and `app/locales/tr.toml` updated in lockstep (if UI strings changed)
- [ ] No raw datasets (`data/`, `*.csv`) or generated checkpoints (`artifacts/`) staged
- [ ] `uv run pytest` passes locally
