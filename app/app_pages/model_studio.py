"""Unified workspace: Parquet selection, preprocessing, LSTM training, and anomaly analysis."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    artifact_dirs_for_parquet,
    build_test_window_table,
    clear_artifact_caches,
    clear_model_artifacts,
    compute_sigma_sweep,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
    load_evaluation_bundle,
    load_model_config,
    load_processed_meta,
)
from app.utils.charts import (
    render_anomaly_timeline,
    render_error_distribution,
    render_loss_curve,
    render_sigma_sensitivity,
)
from app.utils.glossary import TERMS
from app.utils.i18n import (
    format_pct,
    t,
    translate_feature_reason,
    translate_rule_text,
    translate_tier_label,
)
from app.utils.ui import card_header, render_kpi_metrics, render_parquet_selector
from core.autotune import (
    find_optimal_sigma,
    suggest_preprocess_params,
    tune_model_hyperparams,
)
from core.evaluate import ModelCompatibilityError
from core.preprocess import run_preprocessing
from core.train import available_devices, train_model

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

_STATUS_LABEL_KEYS = {
    "ATO": "common.status_ato",
    "False alarm": "common.status_false_alarm",
    "Normal": "common.status_normal",
}


def _init_studio_state() -> None:
    """Apply queued auto-tune updates and seed default form values before widget creation."""
    pending_updates = st.session_state.pop("_pending_studio_updates", None)
    if isinstance(pending_updates, dict):
        for k, v in pending_updates.items():
            st.session_state[k] = v

    for k, v in _FORM_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_preprocess_card(
    selected_parquet: str,
    processed_dir: str,
    model_dir: str,
) -> None:
    """Render leakage-free preprocessing auto-suggest, form, and processed tensor summary."""
    with st.container(border=True):
        card_header(
            t("studio.prep_title"),
            t("studio.prep_caption"),
            help=TERMS["data_leakage"],
        )
        st.caption(t("studio.selected_input", path=selected_parquet))

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover(t("studio.auto_bounds_btn"), icon=":material/tune:"):
                b_seq = st.slider(t("studio.bound_seq_len"), 3, 40, (5, 20), key="bound_seq_len")
                b_buf = st.slider(t("studio.bound_test_buffer"), 10, 150, (15, 60), key="bound_test_buffer")
                b_ratio = st.slider(
                    t("studio.bound_train_ratio"),
                    0.50,
                    0.90,
                    (0.65, 0.85),
                    step=0.05,
                    key="bound_train_ratio",
                )
                b_fail = st.slider(t("studio.bound_fail_window"), 2, 20, (3, 10), key="bound_fail_window")
                b_fast = st.slider(
                    t("studio.bound_fast_switch"),
                    600,
                    28800,
                    (1800, 14400),
                    step=300,
                    key="bound_fast_switch",
                )
                b_min_val = st.number_input(
                    t("studio.bound_min_val"),
                    min_value=5,
                    max_value=100,
                    value=15,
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
            except Exception as exc:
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
                width="stretch",
            )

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
                    st.success(
                        t(
                            "studio.prep_done_body",
                            train=wc["train"],
                            val=wc["val"],
                            test=wc["test"],
                            adapted_note=adapted_note,
                            stale_note=stale_note,
                        ),
                        title=t("studio.prep_done_title"),
                        icon=":material/check_circle:",
                    )
                except Exception as exc:
                    st.error(
                        t("studio.prep_err_body", exc=exc),
                        title=t("studio.prep_err_title"),
                    )

        if has_processed_artifacts(processed_dir):
            meta = load_processed_meta(processed_dir)
            wc = meta.get("window_counts", {})
            src_name = os.path.basename(meta.get("input_parquet", t("common.unknown")))
            st.markdown(t("studio.processed_tensors_heading"))
            st.table(
                pd.DataFrame(
                    [
                        (t("studio.row_source_parquet"), src_name),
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


def _render_training_card(processed_dir: str, model_dir: str) -> None:
    """Render hyperparameter search and LSTM/GRU-Autoencoder training controls."""
    with st.container(border=True):
        card_header(
            t("studio.train_title"),
            t("studio.train_caption"),
            help=TERMS["reconstruction_mse"],
        )
        if not has_processed_artifacts(processed_dir):
            st.info(
                t("studio.wait_tensors_body"),
                title=t("studio.wait_tensors_title"),
                icon=":material/info:",
            )
            return

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover(t("studio.search_bounds_btn"), icon=":material/tune:"):
                t_hidden = st.pills(
                    t("studio.tune_hidden_dims"),
                    options=[16, 32, 64, 128],
                    default=[16, 32, 64],
                    selection_mode="multi",
                    key="tune_hidden_dims",
                )
                t_layers = st.pills(
                    t("studio.tune_num_layers"),
                    options=[1, 2, 3],
                    default=[1, 2],
                    selection_mode="multi",
                    key="tune_num_layers",
                )
                t_drop = st.slider(
                    t("studio.tune_dropout"),
                    min_value=0.0,
                    max_value=0.5,
                    value=(0.1, 0.3),
                    step=0.05,
                    key="tune_dropout_range",
                )
                t_lrs = st.pills(
                    t("studio.tune_lrs"),
                    options=[0.0005, 0.001, 0.003, 0.005],
                    default=[0.0005, 0.001, 0.003],
                    selection_mode="multi",
                    key="tune_lrs",
                )
                t_batches = st.pills(
                    t("studio.tune_batches"),
                    options=[16, 32, 64],
                    default=[16, 32],
                    selection_mode="multi",
                    key="tune_batches",
                )
                t_rnn_types = st.pills(
                    t("studio.tune_rnn_types"),
                    options=["lstm", "gru"],
                    default=["lstm"],
                    selection_mode="multi",
                    key="tune_rnn_types",
                )
                t_noise_stds = st.pills(
                    t("studio.tune_noise_stds"),
                    options=[0.0, 0.05, 0.1],
                    default=[0.0],
                    selection_mode="multi",
                    key="tune_noise_stds",
                )
                tc1, tc2 = st.columns(2)
                with tc1:
                    t_trials = st.number_input(
                        t("studio.tune_max_trials"),
                        min_value=2,
                        max_value=24,
                        value=6,
                        key="tune_max_trials",
                    )
                with tc2:
                    t_epochs = st.number_input(
                        t("studio.tune_epochs"),
                        min_value=5,
                        max_value=50,
                        value=15,
                        key="tune_epochs",
                    )

            auto_train_clicked = st.button(
                t("studio.auto_train_btn"),
                icon=":material/auto_fix_high:",
                help=TERMS["auto_train"],
                key="btn_auto_train",
            )

        if auto_train_clicked:
            tune_bar = st.progress(0.0, text=t("studio.tune_starting"))
            tune_status = st.empty()

            def on_trial(idx: int, total: int, rec: dict, is_best: bool) -> None:
                tag = t("studio.tune_best_tag") if is_best else ""
                tune_bar.progress(
                    idx / total,
                    text=t(
                        "studio.tune_trial_progress",
                        idx=idx,
                        total=total,
                        hidden_dim=rec["hidden_dim"],
                        num_layers=rec["num_layers"],
                        lr=rec["lr"],
                        val_mse=rec["best_val_mse"],
                        tag=tag,
                    ),
                )

            try:
                best_hp, trials = tune_model_hyperparams(
                    data_dir=processed_dir,
                    hidden_dims=list(t_hidden) if t_hidden else [16, 32, 64],
                    num_layers_options=list(t_layers) if t_layers else [1, 2],
                    dropout_min=float(t_drop[0]),
                    dropout_max=float(t_drop[1]),
                    lr_options=list(t_lrs) if t_lrs else [5e-4, 1e-3, 3e-3],
                    batch_sizes=list(t_batches) if t_batches else [16, 32],
                    rnn_types=list(t_rnn_types) if t_rnn_types else ["lstm"],
                    noise_std_options=[float(x) for x in t_noise_stds] if t_noise_stds else [0.0],
                    grad_clip=float(st.session_state.train_grad_clip),
                    max_trials=int(t_trials),
                    tune_epochs=int(t_epochs),
                    patience=min(4, int(t_epochs)),
                    seed=int(st.session_state.train_seed),
                    device_arg=str(st.session_state.train_device),
                    on_trial_end=on_trial,
                )
                tune_bar.empty()
                st.session_state._pending_studio_updates = {
                    "train_rnn_type": best_hp["rnn_type"],
                    "train_hidden_dim": best_hp["hidden_dim"],
                    "train_num_layers": best_hp["num_layers"],
                    "train_dropout": best_hp["dropout"],
                    "train_lr": best_hp["lr"],
                    "train_batch_size": best_hp["batch_size"],
                    "train_noise_std": best_hp["noise_std"],
                }
                st.session_state.tune_trials_df = pd.DataFrame(trials)
                st.session_state.auto_train_notice = t(
                    "studio.auto_train_notice",
                    count=len(trials),
                    val_mse=trials[0]["best_val_mse"],
                    rnn_type=best_hp["rnn_type"],
                    hidden_dim=best_hp["hidden_dim"],
                    num_layers=best_hp["num_layers"],
                    dropout=best_hp["dropout"],
                    lr=best_hp["lr"],
                    batch_size=best_hp["batch_size"],
                    noise_std=best_hp["noise_std"],
                )
                st.rerun()
            except RuntimeError as exc:
                tune_bar.empty()
                tune_status.warning(
                    str(exc),
                    title=t("studio.device_unavailable_title"),
                    icon=":material/memory:",
                )
            except Exception as exc:
                tune_bar.empty()
                tune_status.error(
                    t("studio.auto_train_err_body", exc=exc),
                    title=t("studio.auto_prep_err_title"),
                )

        if st.session_state.get("auto_train_notice"):
            st.info(
                st.session_state.pop("auto_train_notice"),
                title=t("studio.auto_train_updated_title"),
                icon=":material/auto_fix_high:",
            )

        if "tune_trials_df" in st.session_state:
            trials_exp = st.expander(t("studio.recent_trials_exp"), on_change="rerun")
            if trials_exp.open:
                with trials_exp:
                    st.dataframe(
                        st.session_state.tune_trials_df,
                        hide_index=True,
                        alt=t("studio.recent_trials_alt"),
                    )

        with st.form("train_form"):
            rnn_type = st.segmented_control(
                t("studio.rnn_backbone_label"),
                options=["lstm", "gru"],
                format_func=lambda v: v.upper(),
                required=True,
                key="train_rnn_type",
                help=TERMS["rnn_type"],
            )
            t1, t2 = st.columns(2)
            with t1:
                hidden_dim = st.number_input(
                    t("studio.hidden_dim_label"),
                    min_value=8,
                    max_value=256,
                    step=8,
                    key="train_hidden_dim",
                    help=TERMS["hidden_dim"],
                )
                num_layers = st.number_input(
                    t("studio.num_layers_label"),
                    min_value=1,
                    max_value=4,
                    key="train_num_layers",
                    help=TERMS["num_layers"],
                )
                dropout = st.slider(
                    t("studio.dropout_label"),
                    min_value=0.0,
                    max_value=0.5,
                    step=0.05,
                    key="train_dropout",
                    help=TERMS["dropout"],
                )
                batch_size = st.number_input(
                    t("studio.batch_size_label"),
                    min_value=8,
                    max_value=256,
                    step=8,
                    key="train_batch_size",
                    help=TERMS["batch_size"],
                )
                grad_clip = st.number_input(
                    t("studio.grad_clip_label"),
                    min_value=0.0,
                    max_value=10.0,
                    step=0.5,
                    key="train_grad_clip",
                    help=TERMS["grad_clip"],
                )
            with t2:
                epochs = st.number_input(
                    t("studio.max_epochs_label"),
                    min_value=5,
                    max_value=200,
                    step=5,
                    key="train_epochs",
                    help=TERMS["epochs"],
                )
                lr = st.number_input(
                    t("studio.lr_label"),
                    min_value=1e-5,
                    max_value=1e-1,
                    format="%.5f",
                    key="train_lr",
                    help=TERMS["lr"],
                )
                patience = st.number_input(
                    t("studio.patience_label"),
                    min_value=2,
                    max_value=25,
                    key="train_patience",
                    help=TERMS["patience"],
                )
                seed = st.number_input(
                    t("studio.seed_label"),
                    min_value=0,
                    max_value=9999,
                    key="train_seed",
                    help=TERMS["seed"],
                )
                noise_std = st.number_input(
                    t("studio.noise_std_label"),
                    min_value=0.0,
                    max_value=0.5,
                    step=0.01,
                    format="%.2f",
                    key="train_noise_std",
                    help=TERMS["noise_std"],
                )

            use_lr_scheduler = st.checkbox(
                t("studio.lr_scheduler_label"),
                key="train_use_lr_scheduler",
            )

            device_choice = st.segmented_control(
                t("studio.device_label"),
                options=["auto", "cpu", "mps", "cuda"],
                required=True,
                key="train_device",
                help=TERMS["device"],
            )
            st.caption(
                t(
                    "studio.available_devices_caption",
                    devices=", ".join(f"`{d}`" for d in available_devices()),
                )
            )

            run_train = st.form_submit_button(
                t("studio.run_train_btn"),
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            )

        if run_train:
            progress_bar = st.progress(0.0, text=t("studio.train_starting"))
            status_slot = st.empty()

            def on_epoch(ep: int, total: int, tr_loss: float, va_loss: float, is_best: bool) -> None:
                best_tag = t("studio.train_best_tag") if is_best else ""
                progress_bar.progress(
                    ep / total,
                    text=t(
                        "studio.train_epoch_progress",
                        ep=ep,
                        total=total,
                        tr_loss=tr_loss,
                        va_loss=va_loss,
                        best_tag=best_tag,
                    ),
                )

            try:
                config = train_model(
                    data_dir=processed_dir,
                    output_dir=model_dir,
                    hidden_dim=int(hidden_dim),
                    num_layers=int(num_layers),
                    dropout=float(dropout),
                    batch_size=int(batch_size),
                    epochs=int(epochs),
                    lr=float(lr),
                    patience=int(patience),
                    seed=int(seed),
                    device_arg=str(device_choice),
                    rnn_type=str(rnn_type),
                    grad_clip=float(grad_clip),
                    noise_std=float(noise_std),
                    use_lr_scheduler=bool(use_lr_scheduler),
                    on_epoch_end=on_epoch,
                )
                clear_artifact_caches()
                progress_bar.progress(1.0, text=t("studio.train_done_progress"))
                early_note = t("studio.train_early_note") if config["stopped_early"] else ""
                status_slot.success(
                    t(
                        "studio.train_done_body",
                        best_val_loss=config["best_val_loss"],
                        best_epoch=config["best_epoch"],
                        epochs_run=config["epochs_run"],
                        early_note=early_note,
                    ),
                    title=t("studio.train_done_title"),
                    icon=":material/check_circle:",
                )
            except RuntimeError as exc:
                progress_bar.empty()
                status_slot.warning(
                    str(exc),
                    title=t("studio.device_unavailable_title"),
                    icon=":material/memory:",
                )
            except Exception as exc:
                progress_bar.empty()
                status_slot.error(
                    t("studio.train_err_body", exc=exc),
                    title=t("studio.train_err_title"),
                )


def _render_evaluation_section(
    selected_parquet: str,
    processed_dir: str,
    model_dir: str,
) -> None:
    """Render evaluation controls, KPIs, anomaly plots, and filterable test-window table."""
    if not (has_processed_artifacts(processed_dir) and has_model_artifacts(model_dir)):
        st.info(
            t("studio.eval_not_ready_body", name=os.path.basename(selected_parquet)),
            title=t("studio.eval_not_ready_title"),
            icon=":material/info:",
        )
        return

    has_maha = os.path.isfile(os.path.join(model_dir, "val_error_stats.npz"))
    scoring_options = ["mse", "mahalanobis"] if has_maha else ["mse"]

    model_cfg = load_model_config(model_dir)
    meta = load_processed_meta(processed_dir)
    evaluated_source = os.path.basename(meta.get("input_parquet", t("common.unknown")))

    with st.container(border=True):
        controls = card_header(
            t("studio.eval_title"),
            t("studio.eval_caption", source=evaluated_source),
            help=TERMS["threshold_sigma"],
        )
        analysis_view = controls.segmented_control(
            t("studio.analysis_view_label"),
            options=["overview", "inspect"],
            default="overview",
            format_func=lambda k: t(f"studio.view_{k}"),
            required=True,
            label_visibility="collapsed",
            key="studio_analysis_view",
        )

        mode_c1, mode_c2, mode_c3 = st.columns([2, 2, 1.5], vertical_alignment="center")
        with mode_c1:
            scoring_mode = st.segmented_control(
                t("studio.scoring_mode_label"),
                options=scoring_options,
                default="mse",
                format_func=lambda k: t(f"studio.scoring_{k}"),
                required=True,
                key="studio_scoring_mode",
                help=TERMS["scoring_mode"],
            )
        with mode_c2:
            decision_mode = st.segmented_control(
                t("studio.decision_mode_label"),
                options=["sigma", "percentile"],
                default="sigma",
                format_func=lambda k: t(f"studio.decision_{k}"),
                required=True,
                key="studio_decision_mode",
                help=TERMS["rba_decision"],
            )
        with mode_c3:
            enable_rule_escalation = st.toggle(
                t("studio.rule_escalation_label"),
                value=True,
                key="studio_rule_escalation",
                help=TERMS["rba_decision"],
            )

        if not has_maha:
            st.caption(t("studio.maha_retrain_note"))

        try:
            with st.spinner(t("spinners.evaluating_test")):
                eval_bundle = load_evaluation_bundle(
                    processed_dir,
                    model_dir,
                    scoring_mode=str(scoring_mode),
                )
        except ModelCompatibilityError as exc:
            st.warning(
                str(exc),
                title=t("studio.model_incompatible_title"),
                icon=":material/warning:",
            )
            return

        sig_col, btn_col = st.columns([3, 2], vertical_alignment="bottom")
        with sig_col:
            sigma = st.slider(
                t("studio.sigma_slider_label"),
                min_value=0.5,
                max_value=20.0,
                value=float(st.session_state.sigma),
                step=0.1,
                help=TERMS["threshold_sigma"],
                key="studio_sigma_slider",
            )
            st.session_state.sigma = sigma
        with btn_col:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                with st.popover(t("studio.threshold_bounds_btn"), icon=":material/tune:"):
                    s_method = st.segmented_control(
                        t("studio.sigma_method_label"),
                        options=["validation_quantile", "test_far_constrained"],
                        default="validation_quantile",
                        format_func=lambda k: (
                            t("studio.sigma_method_val")
                            if k == "validation_quantile"
                            else t("studio.sigma_method_test")
                        ),
                        required=True,
                        key="bound_sigma_method",
                    )
                    s_bounds = st.slider(
                        t("studio.sigma_range_label"),
                        min_value=0.5,
                        max_value=20.0,
                        value=(1.0, 15.0),
                        step=0.1,
                        key="bound_sigma_range",
                    )
                    s_target_far = st.slider(
                        t("studio.target_far_label"),
                        min_value=1.0,
                        max_value=20.0,
                        value=5.0,
                        step=0.5,
                        key="bound_sigma_far",
                    )
                auto_sigma_clicked = st.button(
                    t("studio.auto_sigma_btn"),
                    icon=":material/auto_fix_high:",
                    help=TERMS["auto_sigma"],
                    key="btn_auto_sigma",
                )

        if auto_sigma_clicked:
            try:
                best_sigma, _ = find_optimal_sigma(
                    eval_bundle["val_errors"],
                    eval_bundle["test_errors"],
                    eval_bundle["y_test"],
                    method=str(s_method),
                    sigma_min=float(s_bounds[0]),
                    sigma_max=float(s_bounds[1]),
                    sigma_step=0.1,
                    target_far=float(s_target_far) / 100.0,
                )
                st.session_state._pending_studio_updates = {
                    "sigma": best_sigma,
                    "studio_sigma_slider": best_sigma,
                }
                notice_key = (
                    "studio.auto_sigma_val_summary"
                    if s_method == "validation_quantile"
                    else "studio.auto_sigma_test_summary"
                )
                st.session_state.auto_sigma_notice = t(
                    notice_key,
                    sigma=best_sigma,
                    target_far=float(s_target_far),
                )
                st.rerun()
            except Exception as exc:
                st.error(
                    t("studio.auto_sigma_err_body", exc=exc),
                    title=t("studio.auto_sigma_err_title"),
                )

        if st.session_state.get("auto_sigma_notice"):
            st.info(
                st.session_state.pop("auto_sigma_notice"),
                title=t("studio.auto_sigma_updated_title"),
                icon=":material/auto_fix_high:",
            )

    window_df, metrics = build_test_window_table(
        eval_bundle,
        sigma=sigma,
        processed_dir=processed_dir,
        decision_mode=str(decision_mode),
        enable_rule_escalation=bool(enable_rule_escalation),
    )
    render_kpi_metrics(metrics)

    tsum = metrics["tier_summary"]
    st.markdown(
        f"{t('studio.rba_dist_heading')} "
        f":green-badge[ALLOW: {tsum['ALLOW']}] "
        f":blue-badge[MFA: {tsum['MFA']}] "
        f":orange-badge[ALERT: {tsum['ALERT']}] "
        f":red-badge[BLOCK: {tsum['BLOCK']}] "
        f":gray-badge[{t('studio.rba_rule_escalated_badge', count=tsum['escalated'])}]",
        help=TERMS["rba_decision"],
    )

    if analysis_view == "overview":
        with st.container(border=True):
            card_header(
                t("studio.timeline_title"),
                t("studio.timeline_caption"),
                badge=":blue-badge[:material/timeline: ECharts]",
                help=TERMS["anomaly_timeline"],
            )
            render_anomaly_timeline(
                window_df,
                threshold=metrics["threshold"],
                sigma=sigma,
                ato_idx=metrics["ato_idx"],
                scoring_mode=str(scoring_mode),
                key="studio_anomaly_timeline",
            )

        left_col, right_col = st.columns(2)
        with left_col:
            with st.container(border=True):
                card_header(
                    t("studio.ato_summary_title"),
                    t("studio.ato_summary_caption"),
                    help=TERMS["ato"],
                )
                if metrics["ato_idx"] is not None:
                    ato_row = window_df.loc[window_df["window_idx"] == metrics["ato_idx"]].iloc[0]
                    ato_dec = metrics["decisions"][metrics["ato_idx"]]
                    ato_reasons = metrics["explanations"][metrics["ato_idx"]]
                    ratio = metrics["ato_score"] / max(metrics["val_mean"], 1e-9)
                    score_label = (
                        t("studio.score_label_maha")
                        if scoring_mode == "mahalanobis"
                        else t("studio.score_label_mse")
                    )
                    summary_rows = [
                        (t("studio.row_ato_idx"), str(metrics["ato_idx"])),
                        (score_label, f"{metrics['ato_score']:.5f}"),
                        (
                            t("studio.row_anomaly_pct"),
                            format_pct(metrics["ato_percentile"] * 100.0, decimals=1),
                        ),
                        (t("studio.row_val_ratio"), f"{ratio:.2f}×"),
                        (t("studio.row_rank"), f"{metrics['rank']} / {metrics['total_windows']}"),
                        (
                            t("studio.row_rba_decision"),
                            f"{translate_tier_label(ato_dec['tier'])} (ML: {ato_dec['ml_tier']})",
                        ),
                        (
                            t("studio.row_threshold_decision"),
                            t("studio.threshold_alert_triggered")
                            if metrics["detected"]
                            else t("studio.threshold_missed"),
                        ),
                    ]
                    if ato_dec["triggered_rules"]:
                        localized_rules = [translate_rule_text(r) for r in ato_dec["triggered_rules"]]
                        summary_rows.append((t("studio.row_triggered_rules"), "; ".join(localized_rules)))
                    for col_name, label_key in (
                        ("Login Timestamp", "studio.ctx_timestamp"),
                        ("Country", "studio.ctx_country"),
                        ("City", "studio.ctx_city"),
                        ("ASN", "studio.ctx_asn"),
                        ("Device Type", "studio.ctx_device"),
                        ("Is Attack IP", "studio.ctx_attack_ip"),
                    ):
                        if col_name in ato_row.index:
                            summary_rows.append((t(label_key), str(ato_row[col_name])))

                    st.table(
                        pd.DataFrame(
                            summary_rows,
                            columns=[t("studio.table_col_field"), t("studio.table_col_value")],
                        ),
                        alt=t("studio.ato_summary_alt"),
                    )
                    st.markdown(t("studio.top_reasons_heading"), help=TERMS["explainability"])
                    st.table(
                        pd.DataFrame(
                            [
                                (
                                    translate_feature_reason(str(r["feature"])),
                                    r["feature"],
                                    format_pct(float(r["share_pct"]), decimals=1),
                                )
                                for r in ato_reasons
                            ],
                            columns=[
                                t("studio.table_col_explanation"),
                                t("studio.table_col_feature"),
                                t("studio.table_col_share"),
                            ],
                        ),
                        alt=t("studio.top_reasons_alt"),
                    )
                else:
                    st.warning(t("studio.no_ato_warning"), icon=":material/warning:")

        with right_col:
            with st.container(border=True):
                card_header(
                    t("studio.model_card_title"),
                    t(
                        "studio.model_card_caption",
                        device=model_cfg.get("device", "cpu"),
                        best_epoch=model_cfg.get("best_epoch", "—"),
                        best_val_loss=model_cfg.get("best_val_loss", 0.0),
                    ),
                    help=TERMS["loss_curve"],
                )
                history = model_cfg.get("history")
                if history:
                    render_loss_curve(
                        history,
                        best_epoch=model_cfg.get("best_epoch"),
                        height=260,
                        key="studio_loss_curve",
                    )
                config_rows = [
                    (t("studio.row_rnn_backbone"), str(model_cfg.get("rnn_type", "lstm")).upper()),
                    (t("studio.row_hidden_dim"), str(model_cfg.get("hidden_dim", "—"))),
                    (t("studio.row_num_layers"), str(model_cfg.get("num_layers", "—"))),
                    (t("studio.row_dropout"), str(model_cfg.get("dropout", "—"))),
                    (
                        t("studio.row_grad_noise"),
                        f"{model_cfg.get('grad_clip', 0.0)} / {model_cfg.get('noise_std', 0.0)}",
                    ),
                    (
                        t("studio.row_num_cat_features"),
                        f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}",
                    ),
                ]
                st.table(
                    pd.DataFrame(
                        config_rows,
                        columns=[t("studio.table_col_param"), t("studio.table_col_value")],
                    ),
                    alt=t("studio.model_config_alt"),
                )
    else:
        left_col, right_col = st.columns(2)
        with left_col:
            with st.container(border=True):
                card_header(
                    t("studio.error_dist_title"),
                    t("studio.error_dist_caption"),
                    help=TERMS["error_distribution"],
                )
                render_error_distribution(
                    eval_bundle["val_errors"],
                    eval_bundle["test_errors"],
                    threshold=metrics["threshold"],
                    scoring_mode=str(scoring_mode),
                    key="studio_error_dist",
                )

        with right_col:
            with st.container(border=True):
                sweep_ctrl = card_header(
                    t("studio.sigma_sweep_title"),
                    t("studio.sigma_sweep_caption"),
                    help=TERMS["sweep_sampling"],
                )
                sweep_sampling = sweep_ctrl.segmented_control(
                    t("studio.sweep_scale_label"),
                    options=["linear", "log"],
                    default="linear",
                    format_func=lambda v: t("studio.sweep_linear") if v == "linear" else t("studio.sweep_log"),
                    required=True,
                    label_visibility="collapsed",
                    key="studio_sweep_sampling",
                )
                sweep_df = compute_sigma_sweep(
                    eval_bundle["test_errors"],
                    eval_bundle["val_errors"],
                    eval_bundle["y_test"],
                    sampling=str(sweep_sampling),
                    sigma_max=max(6.0, float(sigma), float(s_bounds[1])),
                )
                render_sigma_sensitivity(
                    sweep_df,
                    current_sigma=sigma,
                    key="studio_sigma_sweep",
                )

        with st.container(border=True):
            table_controls = card_header(
                t("studio.windows_table_title"),
                t("studio.windows_table_caption"),
                help=TERMS["explainability"],
            )
            sort_mode = table_controls.segmented_control(
                t("studio.sort_label"),
                options=["score_desc", "chronological"],
                default="score_desc",
                format_func=lambda k: (
                    t("studio.sort_highest_score")
                    if k == "score_desc"
                    else t("studio.sort_chronological")
                ),
                required=True,
                label_visibility="collapsed",
                key="studio_sort_mode",
            )
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                selected_statuses = st.pills(
                    t("studio.filter_status_label"),
                    options=["ATO", "False alarm", "Normal"],
                    default=["ATO", "False alarm"],
                    format_func=lambda s: t(_STATUS_LABEL_KEYS[s]),
                    selection_mode="multi",
                    help=TERMS["ato"],
                    key="studio_status_pills",
                )
            with f_col2:
                selected_tiers = st.pills(
                    t("studio.filter_tier_label"),
                    options=["ALLOW", "MFA", "ALERT", "BLOCK"],
                    default=["ALLOW", "MFA", "ALERT", "BLOCK"],
                    selection_mode="multi",
                    help=TERMS["rba_decision"],
                    key="studio_tier_pills",
                )

            filtered_df = window_df.copy()
            if selected_statuses:
                filtered_df = filtered_df[filtered_df["status"].isin(selected_statuses)]
            if selected_tiers:
                filtered_df = filtered_df[filtered_df["rba_tier"].isin(selected_tiers)]

            if sort_mode == "score_desc":
                filtered_df = filtered_df.sort_values("score", ascending=False)
            else:
                filtered_df = filtered_df.sort_values("window_idx", ascending=True)

            st.dataframe(
                filtered_df,
                hide_index=True,
                height=380,
                alt=t("studio.windows_table_alt"),
            )

            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                t("studio.download_csv_btn"),
                data=csv_bytes,
                file_name=f"rba_lstm_test_windows_sigma_{sigma:.1f}.csv",
                mime="text/csv",
                icon=":material/download:",
            )


def main() -> None:
    _init_studio_state()

    st.caption(t("studio.page_caption"))

    parquets = discover_parquet_files(st.session_state.data_dir)
    with st.container(border=True):
        card_header(
            t("studio.step1_title"),
            t("studio.step1_caption"),
        )
        if not parquets:
            st.info(
                t("studio.no_parquet_body"),
                title=t("studio.no_parquet_title"),
                icon=":material/info:",
            )
            st.stop()

        selected_parquet = render_parquet_selector(key="studio_parquet_select")

    if not selected_parquet or not os.path.isfile(selected_parquet):
        st.info(
            t("studio.no_selection_body"),
            title=t("studio.no_selection_title"),
            icon=":material/info:",
        )
        st.stop()

    processed_dir, model_dir = artifact_dirs_for_parquet(selected_parquet)
    assert processed_dir is not None and model_dir is not None

    prep_col, train_col = st.columns(2)
    with prep_col:
        _render_preprocess_card(selected_parquet, processed_dir, model_dir)
    with train_col:
        _render_training_card(processed_dir, model_dir)

    st.divider()
    _render_evaluation_section(selected_parquet, processed_dir, model_dir)


main()
