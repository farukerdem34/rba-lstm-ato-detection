"""Step 6A — Model & Analysis: batch preprocessing, LSTM/GRU training, and anomaly evaluation."""

from __future__ import annotations

import streamlit as st

from app.components.studio_eval import render_evaluation_section
from app.components.studio_preprocess import render_preprocess_card
from app.components.studio_train import render_training_card
from app.utils.glossary import TERMS
from app.utils.i18n import t
from app.utils.ui import (
    card_header,
    compute_workflow_state,
    enforce_workflow_gate,
    format_cli_command,
    render_cli_tip,
    render_step_progress_bar,
)

_FORM_DEFAULTS = {
    "prep_seq_len": 10,
    "prep_train_ratio": 0.80,
    "prep_fail_window": 5,
    "prep_test_buffer": 30,
    "prep_fast_switch_sec": 7200,
    "train_hidden_dim": 32,
    "train_num_layers": 2,
    "train_dropout": 0.20,
    "train_batch_size": 32,
    "train_epochs": 50,
    "train_lr": 1e-3,
    "train_patience": 5,
    "train_seed": 42,
    "train_device": "auto",
    "train_rnn_type": "lstm",
    "train_grad_clip": 1.0,
    "train_noise_std": 0.0,
    "train_use_lr_scheduler": True,
}

pending_updates = st.session_state.pop("_pending_studio_updates", None)
if isinstance(pending_updates, dict):
    for k, v in pending_updates.items():
        st.session_state[k] = v
for k, v in _FORM_DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.caption(t("studio.page_caption"))

ds_id, ent_slug, profile, ws = enforce_workflow_gate()
render_step_progress_bar(compute_workflow_state())

with st.container(border=True):
    ctrl = card_header(
        f"{profile.name} (`{ds_id}`) · `{ent_slug}`",
        t("studio.step1_caption"),
        badge=f":green-badge[:material/check_circle: {profile.schema_hash()}]",
        help=TERMS["schema_hash"],
    )
    pipeline_cli = format_cli_command(
        [
            "uv",
            "run",
            "python",
            "-m",
            "cli",
            "pipeline",
            "run",
            "--dataset-id",
            ds_id,
            "--entity-id",
            ent_slug,
            "--seq-len",
            str(int(st.session_state.prep_seq_len)),
            "--test-buffer",
            str(int(st.session_state.prep_test_buffer)),
            "--epochs",
            str(int(st.session_state.train_epochs)),
            "--hidden-dim",
            str(int(st.session_state.train_hidden_dim)),
            "--rnn-type",
            str(st.session_state.train_rnn_type),
            "--sigma",
            f"{float(st.session_state.sigma):.1f}",
            "--save-plot",
        ]
    )
    render_cli_tip(pipeline_cli, note=t("cli_tip.pipeline_run_note"), container=ctrl)
    if ctrl.button(
        t("workflow.change_data_btn"),
        icon=":material/arrow_back:",
        help=TERMS["workflow_back_pipeline"],
        key="studio_back_data",
    ):
        st.switch_page("app_pages/data_explorer.py")

prep_col, train_col = st.columns(2)
with prep_col:
    render_preprocess_card(ws.events_path, profile, ws.processed_dir, ws.model_dir)
with train_col:
    render_training_card(ws.processed_dir, ws.model_dir)

st.divider()
render_evaluation_section(ws.events_path, profile, ws.processed_dir, ws.model_dir)
