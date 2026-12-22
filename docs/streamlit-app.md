# Streamlit Application

The interactive multipage web application lives under `app/` and invokes `core/` directly without duplicating ML or streaming logic.

## Launching the App

Run from the project root:

```bash
uv run streamlit run app/main.py
```

Theme and server settings live in `.streamlit/config.toml`.

## Key UX Features

- **Strict 6-Step Linear Workflow & Gate:** `app/utils/ui.py` tracks live readiness across Steps 1–6 and gates **Model & Analysis** (Step 6A) and **SIEM Simulation** (Step 6B) until a dataset is registered, its `DatasetProfile` is confirmed, and an entity timeline is ready.
- **Bilingual Localization (EN / TR):** Full UI copy, feature reasons, rule labels, and 160+ glossary tooltips are stored in `app/locales/en.toml` and `app/locales/tr.toml` and switched live from the sidebar.
- **Per-Step Contextual Tooltips:** Every progress badge, sidebar row, card header, form input, popover bound, KPI metric, attack injector button, and table column header provides hover explanations via `app/utils/glossary.py` (`TERMS`).
- **Live CLI Tip Bubbles (`render_cli_tip`):** Every UI step that has a CLI counterpart displays a compact **`CLI`** terminal popover (`st.popover` + `st.code`) in the card header or action area. Opening the bubble reveals the exact shell-escaped `uv run python -m cli ...` command synchronized with your active dataset, entity, and widget settings, with one-click copy support.

## Application Structure

- **`app/main.py`**: Initializes shared `st.session_state`, renders the workspace sidebar, configures top-level `st.navigation` across the 3 pages, and displays localized page titles with tooltips.
- **`app/app_pages/data_explorer.py` (*Data Explorer / Veri keşfi*)**: Guided 6-step Data Pipeline (Steps 1–6).
- **`app/app_pages/model_studio.py` (*Model & Analysis / Model ve analiz*)**: Step 6A batch modeling workspace composing `app/components/studio_preprocess.py`, `studio_train.py`, and `studio_eval.py`.
- **`app/app_pages/siem_simulation.py` (*SIEM Simulation / SIEM simülasyonu*)**: Step 6B real-time prequential online-learning SIEM dashboard.
- **`app/utils/`**:
  - `artifacts.py`: `@st.cache_data` loaders, workspace discovery, test-window table builder, and sigma sweep computation.
  - `charts.py`: Interactive Apache ECharts (`st.echarts_chart`) builders for anomaly timelines, training/validation loss curves, error histograms, sigma sensitivity, and live SIEM streams.
  - `glossary.py` & `i18n.py`: Bilingual TOML lookup and localized explanation formatters.
  - `ui.py`: 6-step progress bar, workflow gate, workspace sidebar, KPI metric cards, `card_header()`, and `render_cli_tip()` popover helper.

## Page Workflows

### 1. Data Explorer — 6-Step Linear Pipeline (`data_explorer.py`)

1. **Step 1 — Register data:** Upload a CSV/Parquet/JSONL file, point to a local path/glob, or start from a built-in preset (`rba_dataset`, `ecs_auth`, `splunk_cim`, `transactions`). *CLI tip: `profile presets`, `pipeline register`, `profile inspect`.*
2. **Step 2 — Save `DatasetProfile`:** Edit dataset name, chronological `split_policy`, active `feature_packs`, per-column dtypes/semantic roles/feature flags (`Embed`, `Novelty`, `Changed`, `Distinct 24h`, `Log1p`) in `st.data_editor`, and declarative post-inference rules. Saving confirms the profile and locks in its `schema_hash()`. *CLI tip: `profile inspect` / `profile presets --show`, `pipeline status`.*
3. **Step 3 — Discover & extract entity:** Lazily scan the registered source (`min_events`, `top_k`, `require_positive_label`) and export one entity's chronological Parquet into `artifacts/datasets/<dataset_id>/entities/<entity_slug>/events.parquet`. *CLI tip: `pipeline entities`, `extract`.*
4. **Step 4 (Optional) — Profile-driven synthetic generator:** Generate a realistic single-entity timeline using `heuristic` or SDV (`gaussian_copula`, `ctgan`, `tvae`, `par`) with a profile-compatible anomaly scenario. *CLI tip: `synthetic`.*
5. **Step 5 — Active entity preview & causal features:** Inspect KPI counts and switch between chronological raw events and strictly causal engineered features. *CLI tip: `pipeline status`, `pipeline run`.*
6. **Step 6 — Launch workspace:** Proceed directly to **Model & Analysis** (Step 6A) or **SIEM Simulation** (Step 6B).

### 2. Model & Analysis — Step 6A (`model_studio.py`)

- **Workspace banner:** Displays active profile, entity slug, schema hash, a one-command **`CLI`** tip (`pipeline run ...`), and a quick return button to the Data Pipeline.
- **Preprocessing & Windowing (`studio_preprocess.py`):** Configure `seq_len`, `test_buffer`, `train_ratio`, `fail_window`, and `fast_switch_sec` manually or via **Auto-suggest parameters** with bounded popover controls. Includes live **`CLI`** tip (`cli preprocess ...`).
- **LSTM/GRU Training (`studio_train.py`):** Configure backbone (`LSTM`/`GRU`), `hidden_dim`, `num_layers`, `dropout`, `batch_size`, `grad_clip`, `epochs`, `lr`, `patience`, `seed`, `noise_std`, `ReduceLROnPlateau`, and compute device—or run bounded **Auto-tune hyperparameters** on Validation MSE. Includes a **Model versions** expander for inspecting checkpoints and rolling back to compatible versions, plus live **`CLI`** tips (`cli train ...`, `cli model list/rollback`).
- **Evaluation & Anomaly Analysis (`studio_eval.py`):** Switch between **Overview** (ECharts anomaly timeline, top anomaly summary + top-3 feature reasons, training loss curve) and **Anomaly Inspector** (Validation vs. Test error distribution, linear/log sigma sensitivity sweep, filterable test-window table with CSV export). Adjust scoring mode (`MSE` / `Mahalanobis`), RBA threshold mode (`Sigma` / `Percentile`), post-inference rule escalation, and $\sigma$ live (or auto-calibrate with **Auto-find threshold**). Includes live **`CLI`** tip (`cli evaluate ...`).

### 3. SIEM Simulation — Step 6B (`siem_simulation.py`)

- **SIEM Backend Mode Selector:** Switch between **Simulated SIEM (Parquet Replay)** and **Use existing Elasticsearch** (`app/components/siem_elastic.py`). In **Use existing Elasticsearch** mode you can bypass the local Parquet workflow gate, auto-load credentials from `elastic/elastic-start-local/.env`, test cluster health, provision the ILM policy and strict ECS index template, poll real events, inject synthetic/demo events directly into Elasticsearch, apply closed-loop SOC analyst feedback, and jump to Kibana dashboards. See the [**ELK Quickstart Guide**](elk-quickstart.md) for local Elasticsearch setup (`elastic.co/start-local`).
- **Online Detector Configuration:** Configure `seq_len`, `Warmup events`, `Hidden dim`, `Backbone` (`lstm`/`gru`), `Sigma`, `Scoring` (`mse`/`mahalanobis`), streaming pace (`Events per tick`, `Tick interval`), `Adaptive threshold`, `Rule escalation`, and `Auto SOC feedback`. Click **Initialize & start stream** to begin automatic live prequential streaming via `@st.fragment(run_every=...)`, with Pause/Resume, Step 1, and Reset controls. Includes live **`CLI`** tip (`cli simulate ...`).
- **Live Anomaly Injector:** One-click buttons for every profile-compatible attack scenario (`impossible_travel`, `brute_force_burst`, `bot_legacy_ua`, `numeric_spike`, `unseen_category_burst`, `cadence_shift`) plus an editable **Custom JSON** event injector. Includes live **`CLI`** tip (`cli simulate --inject ...`).
- **Live Stream Dashboard & SOC Feedback:** Real-time progress bar, KPI cards (`Processed Events`, `ALERT / BLOCK`, `Online Train Steps`, `Avg Latency`), 4-tier RBA badge counts, interactive ECharts live score timeline (`Max events` window + `Log MSE` toggle), reverse-chronological SOC alert feed, interactive analyst verdict loop (`false_positive`, `false_negative`, `default`), and one-click **Elasticsearch ECS** / **Splunk HEC** JSONL downloads with a matching **`CLI`** tip.
