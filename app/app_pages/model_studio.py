"""Model Studio: Dataset/Entity workspace selection, preprocessing, training, and anomaly analysis."""

from __future__ import annotations

import os

import streamlit as st

from app.components.studio_eval import render_evaluation_section
from app.components.studio_preprocess import render_preprocess_card
from app.components.studio_train import render_training_card
from app.utils.i18n import t
from app.utils.ui import card_header, render_workspace_selector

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

with st.container(border=True):
    card_header(t("studio.step1_title"), t("studio.step1_caption"))
    ds_id, ent_slug, profile, ws = render_workspace_selector("studio")

if not ds_id or not ent_slug or profile is None or ws is None or not os.path.isfile(ws.events_path):
    st.info(
        t("studio.no_parquet_body"),
        title=t("studio.no_parquet_title"),
        icon=":material/info:",
    )
    st.stop()

prep_col, train_col = st.columns(2)
with prep_col:
    render_preprocess_card(ws.events_path, profile, ws.processed_dir, ws.model_dir)
with train_col:
    render_training_card(ws.processed_dir, ws.model_dir)

st.divider()
render_evaluation_section(ws.events_path, profile, ws.processed_dir, ws.model_dir)
