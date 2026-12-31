"""Preprocessing card component for Model Studio."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    clear_artifact_caches,
    clear_model_artifacts,
    has_processed_artifacts,
    load_processed_meta,
)
from app.utils.glossary import TERMS
from app.utils.i18n import t
from app.utils.ui import card_header, format_cli_command, render_cli_tip
from core.autotune import suggest_preprocess_params
from core.preprocess import run_preprocessing
from core.schema import DatasetProfile


_PREP_DEFAULTS = {
    "prep_seq_len": 10,
    "prep_train_ratio": 0.80,
    "prep_fail_window": 5,
    "prep_test_buffer": 30,
    "prep_fast_switch_sec": 7200,
}


def render_preprocess_card(
    selected_parquet: str,
    profile: DatasetProfile,
    processed_dir: str,
    model_dir: str,
    *,
    on_complete_rerun: bool = False,
) -> None:
    """Render leakage-free preprocessing auto-suggest, form, and processed tensor summary."""
    pending_updates = st.session_state.pop("_pending_studio_updates", None)
    if isinstance(pending_updates, dict):
        for k, v in pending_updates.items():
            st.session_state[k] = v
    for k, v in _PREP_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    with st.container(border=True):
        prep_ctrl = card_header(
            t("studio.prep_title"),
            t("studio.prep_caption"),
            help=TERMS["data_leakage"],
        )
        st.caption(t("studio.selected_input", path=selected_parquet))

        if st.session_state.get("_prep_success_notice"):
            st.success(
                st.session_state.pop("_prep_success_notice"),
                title=t("studio.prep_done_title"),
                icon=":material/check_circle:",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover(
                t("studio.auto_bounds_btn"),
                icon=":material/tune:",
                help=TERMS["auto_bounds_popover"],
            ):
                b_seq = st.slider(
                    t("studio.bound_seq_len"),
                    3,
                    40,
                    (5, 20),
                    help=TERMS["seq_len"],
                    key="bound_seq_len",
                )
                b_buf = st.slider(
                    t("studio.bound_test_buffer"),
                    10,
                    150,
                    (15, 60),
                    help=TERMS["test_buffer"],
                    key="bound_test_buffer",
                )
                b_ratio = st.slider(
                    t("studio.bound_train_ratio"),
                    0.50,
                    0.90,
                    (0.65, 0.85),
                    step=0.05,
                    help=TERMS["train_ratio"],
                    key="bound_train_ratio",
                )
                b_fail = st.slider(
                    t("studio.bound_fail_window"),
                    2,
                    20,
                    (3, 10),
                    help=TERMS["fail_window"],
                    key="bound_fail_window",
                )
                b_fast = st.slider(
                    t("studio.bound_fast_switch"),
                    600,
                    28800,
                    (1800, 14400),
                    step=300,
                    help=TERMS["fast_switch_sec"],
                    key="bound_fast_switch",
                )
                b_min_val = st.number_input(
                    t("studio.bound_min_val"),
                    min_value=5,
                    max_value=100,
                    value=15,
                    help=TERMS["bound_min_val"],
                    key="bound_min_val",
                )

            auto_prep_clicked = st.button(
                t("studio.auto_prep_btn"),
                icon=":material/auto_fix_high:",
                help=TERMS["auto_preprocess"],
                key="btn_auto_preprocess",
            )

        if auto_prep_clicked:
            try:
                suggested, _ = suggest_preprocess_params(
                    selected_parquet,
                    profile,
                    seq_len_min=int(b_seq[0]),
                    seq_len_max=int(b_seq[1]),
                    buffer_min=int(b_buf[0]),
                    buffer_max=int(b_buf[1]),
                    train_ratio_min=float(b_ratio[0]),
                    train_ratio_max=float(b_ratio[1]),
                    fail_window_min=int(b_fail[0]),
                    fail_window_max=int(b_fail[1]),
                    fast_switch_min=int(b_fast[0]),
                    fast_switch_max=int(b_fast[1]),
                    min_val_windows=int(b_min_val),
                )
                st.session_state._pending_studio_updates = {
                    "prep_seq_len": suggested["seq_len"],
                    "prep_test_buffer": suggested["test_buffer"],
                    "prep_train_ratio": suggested["train_ratio"],
                    "prep_fail_window": suggested["fail_window"],
                    "prep_fast_switch_sec": suggested["fast_switch_sec"],
                }
                st.session_state.auto_prep_notice = t(
                    "studio.auto_prep_summary",
                    seq_len=suggested["seq_len"],
                    test_buffer=suggested["test_buffer"],
                    train_ratio=suggested["train_ratio"],
                    fail_window=suggested["fail_window"],
                    fast_switch_sec=suggested["fast_switch_sec"],
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(
                    t("studio.auto_prep_err_body", exc=exc),
                    title=t("studio.auto_prep_err_title"),
                )

        if st.session_state.get("auto_prep_notice"):
            st.info(
                st.session_state.pop("auto_prep_notice"),
                title=t("studio.auto_prep_updated_title"),
                icon=":material/auto_fix_high:",
            )

        with st.form("preprocess_form"):
            c1, c2 = st.columns(2)
            with c1:
                seq_len = st.number_input(
                    t("studio.seq_len_label"),
                    min_value=3,
                    max_value=50,
                    key="prep_seq_len",
                    help=TERMS["seq_len"],
                )
                train_ratio = st.slider(
                    t("studio.train_ratio_label"),
                    min_value=0.5,
                    max_value=0.9,
                    step=0.05,
                    key="prep_train_ratio",
                    help=TERMS["train_ratio"],
                )
                fail_window = st.number_input(
                    t("studio.fail_window_label"),
                    min_value=2,
                    max_value=20,
                    key="prep_fail_window",
                    help=TERMS["fail_window"],
                )
            with c2:
                test_buffer = st.number_input(
                    t("studio.test_buffer_label"),
                    min_value=10,
                    max_value=200,
                    key="prep_test_buffer",
                    help=TERMS["test_buffer"],
                )
                fast_switch_sec = st.number_input(
                    t("studio.fast_switch_label"),
                    min_value=300,
                    max_value=86400,
                    step=300,
                    key="prep_fast_switch_sec",
                    help=TERMS["fast_switch_sec"],
                )

            run_prep = st.form_submit_button(
                t("studio.run_prep_btn"),
                type="primary",
                icon=":material/tune:",
                help=TERMS["run_prep_btn"],
                width="stretch",
            )

        prep_cli = format_cli_command(
            [
                "uv",
                "run",
                "python",
                "-m",
                "cli",
                "preprocess",
                "--input-parquet",
                selected_parquet,
                "--profile",
                profile.profile_id,
                "--output-dir",
                processed_dir,
                "--seq-len",
                str(int(seq_len)),
                "--train-ratio",
                f"{float(train_ratio):.2f}",
                "--test-buffer",
                str(int(test_buffer)),
                "--fail-window",
                str(int(fail_window)),
                "--fast-switch-sec",
                str(int(fast_switch_sec)),
            ]
        )
        render_cli_tip(prep_cli, note=t("cli_tip.preprocess_note"), container=prep_ctrl)

        if run_prep:
            if test_buffer < seq_len:
                st.error(
                    t("studio.invalid_buffer_body", test_buffer=test_buffer, seq_len=seq_len),
                    title=t("studio.invalid_buffer_title"),
                )
            else:
                try:
                    with st.spinner(t("studio.prep_spinner")):
                        meta = run_preprocessing(
                            input_parquet=selected_parquet,
                            profile=profile,
                            output_dir=processed_dir,
                            seq_len=int(seq_len),
                            train_ratio=float(train_ratio),
                            test_buffer=int(test_buffer),
                            fail_window=int(fail_window),
                            fast_switch_sec=int(fast_switch_sec),
                        )
                    cleared_stale = clear_model_artifacts(model_dir)
                    clear_artifact_caches()
                    wc = meta["window_counts"]
                    adapted_note = (
                        t("studio.prep_adapted_note")
                        if meta.get("splits", {}).get("adapted")
                        else ""
                    )
                    stale_note = t("studio.prep_stale_note") if cleared_stale else ""
                    success_body = t(
                        "studio.prep_done_body",
                        train=wc["train"],
                        val=wc["val"],
                        test=wc["test"],
                        adapted_note=adapted_note,
                        stale_note=stale_note,
                    )
                    if on_complete_rerun:
                        st.session_state["_prep_success_notice"] = success_body
                        st.rerun()
                    st.success(
                        success_body,
                        title=t("studio.prep_done_title"),
                        icon=":material/check_circle:",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        t("studio.prep_err_body", exc=exc),
                        title=t("studio.prep_err_title"),
                    )

        if has_processed_artifacts(processed_dir):
            meta = load_processed_meta(processed_dir)
            wc = meta.get("window_counts", {})
            src_name = os.path.basename(meta.get("input_parquet", t("common.unknown")))
            st.markdown(t("studio.processed_tensors_heading"), help=TERMS["processed_tensors"])
            st.table(
                pd.DataFrame(
                    [
                        (t("studio.row_source_parquet"), src_name),
                        (
                            t("studio.row_profile_strategy"),
                            f"{meta.get('profile_id', '—')} ({meta.get('splits', {}).get('strategy', '—')})",
                        ),
                        (t("studio.row_seq_len"), str(meta.get("seq_len", "—"))),
                        (
                            t("studio.row_num_cat_features"),
                            f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}",
                        ),
                        (
                            t("studio.row_split_windows"),
                            f"{wc.get('train', '—')} / {wc.get('val', '—')} / {wc.get('test', '—')}",
                        ),
                    ],
                    columns=[t("studio.table_col_property"), t("studio.table_col_value")],
                ),
                alt=t("studio.processed_tensors_alt"),
            )

