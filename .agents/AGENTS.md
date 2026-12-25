# rba_lstm — Agent Guidelines

Single-user Account Takeover (ATO) anomaly detection using a PyTorch LSTM/GRU Autoencoder.

## Workflow & Skills
- Use `codebase-memory-mcp` (project `rba_lstm`) for codebase discovery before grep/glob (setup: [CONTRIBUTION.md](CONTRIBUTION.md#ai-coding-agents--mcp-setup)).
- Use the `rba-lstm-po` skill for GitHub Issue/Milestone planning, backlog triage, DoD verification, and contributor onboarding.
- Use the `ponytail` skill in `full` mode for coding tasks (minimal, clean changes).
- Use the `atomic-commits` skill when staging and committing changes.

## Commands
- `uv sync --group dev` — install runtime and test dependencies
- `uv run pytest` — run the test suite (run after changes)
- `uv run python -m cli --help` — inspect CLI subcommands
- `uv run streamlit run app/main.py` — launch the Streamlit app

## ML & Data Integrity (Non-Negotiable)
- Never use `Is Account Takeover` (eval label only) or `Is Attack IP` as training features.
- Fit `StandardScaler` and categorical vocabs on Train only; `transform` only on Val/Test (unseen → `0` / `<UNK>`).
- Keep cumulative (`cum_count`) and rolling (`rolling_mean`) features strictly causal (past-only).
- Split chronologically by `Login Timestamp` (no random split); Train and Val must be normal-only (`ATO == 0`).
- Enforce `test_buffer >= seq_len` during windowing so ATO events are not dropped.
- Never report standalone `Accuracy`; use `ATO Rank`, `PR-AUC`, `ROC-AUC`, and `FAR`.

## Coding Rules
- Always pass `weights_only=True` to `torch.load`.
- Keep `numpy` and `torch` seeds fixed for reproducibility.
- Expose paths and hyperparameters via `argparse` instead of hardcoding.

## Docs (Read Only When Needed)
- [docs/architecture.md](docs/architecture.md) — system & module architecture
- [docs/ml-methodology.md](docs/ml-methodology.md) — feature engineering, splitting, and evaluation details
- [docs/cli-reference.md](docs/cli-reference.md) — full CLI pipeline commands and flags
- [docs/streamlit-app.md](docs/streamlit-app.md) — Streamlit dashboard guide
