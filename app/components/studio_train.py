"""Training & hyperparameter search card component for Model Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    clear_artifact_caches,
    has_processed_artifacts,
)
from app.utils.glossary import TERMS
from app.utils.i18n import t
from app.utils.ui import card_header, format_cli_command, render_cli_tip
from core.autotune import tune_model_hyperparams
from core.registry import VersionCompatibilityError, list_versions, rollback_model
from core.train import available_devices, train_model


def render_training_card(processed_dir: str, model_dir: str) -> None:
    """Render hyperparameter search and LSTM/GRU-Autoencoder training controls."""
    with st.container(border=True):
        train_ctrl = card_header(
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
            with st.popover(
                t("studio.search_bounds_btn"),
                icon=":material/tune:",
                help=TERMS["search_bounds_popover"],
            ):
                t_hidden = st.pills(
                    t("studio.tune_hidden_dims"),
                    options=[16, 32, 64, 128],
                    default=[16, 32, 64],
                    selection_mode="multi",
                    help=TERMS["hidden_dim"],
                    key="tune_hidden_dims",
                )
                t_layers = st.pills(
                    t("studio.tune_num_layers"),
                    options=[1, 2, 3],
                    default=[1, 2],
                    selection_mode="multi",
                    help=TERMS["num_layers"],
                    key="tune_num_layers",
                )
                t_drop = st.slider(
                    t("studio.tune_dropout"),
                    min_value=0.0,
                    max_value=0.5,
                    value=(0.1, 0.3),
                    step=0.05,
                    help=TERMS["dropout"],
                    key="tune_dropout_range",
                )
                t_lrs = st.pills(
                    t("studio.tune_lrs"),
                    options=[0.0005, 0.001, 0.003, 0.005],
                    default=[0.0005, 0.001, 0.003],
                    selection_mode="multi",
                    help=TERMS["lr"],
                    key="tune_lrs",
                )
                t_batches = st.pills(
                    t("studio.tune_batches"),
                    options=[16, 32, 64],
                    default=[16, 32],
                    selection_mode="multi",
                    help=TERMS["batch_size"],
                    key="tune_batches",
                )
                t_rnn_types = st.pills(
                    t("studio.tune_rnn_types"),
                    options=["lstm", "gru"],
                    default=["lstm"],
                    selection_mode="multi",
                    help=TERMS["rnn_type"],
                    key="tune_rnn_types",
                )
                t_noise_stds = st.pills(
                    t("studio.tune_noise_stds"),
                    options=[0.0, 0.05, 0.1],
                    default=[0.0],
                    selection_mode="multi",
                    help=TERMS["noise_std"],
                    key="tune_noise_stds",
                )
                tc1, tc2 = st.columns(2)
                with tc1:
                    t_trials = st.number_input(
                        t("studio.tune_max_trials"),
                        min_value=2,
                        max_value=24,
                        value=6,
                        help=TERMS["tune_max_trials"],
                        key="tune_max_trials",
                    )
                with tc2:
                    t_epochs = st.number_input(
                        t("studio.tune_epochs"),
                        min_value=5,
                        max_value=50,
                        value=15,
                        help=TERMS["tune_epochs"],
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
            except Exception as exc:  # noqa: BLE001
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
                help=TERMS["lr_scheduler"],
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
                help=TERMS["run_train_btn"],
                width="stretch",
            )

        train_cmd_parts = [
            "uv",
            "run",
            "python",
            "-m",
            "cli",
            "train",
            "--data-dir",
            processed_dir,
            "--output-dir",
            model_dir,
            "--rnn-type",
            str(rnn_type),
            "--hidden-dim",
            str(int(hidden_dim)),
            "--num-layers",
            str(int(num_layers)),
            "--dropout",
            f"{float(dropout):.2f}",
            "--batch-size",
            str(int(batch_size)),
            "--epochs",
            str(int(epochs)),
            "--lr",
            f"{float(lr):g}",
            "--patience",
            str(int(patience)),
            "--grad-clip",
            f"{float(grad_clip):.2f}",
            "--noise-std",
            f"{float(noise_std):.2f}",
            "--seed",
            str(int(seed)),
            "--device",
            str(device_choice),
        ]
        if not use_lr_scheduler:
            train_cmd_parts.append("--no-lr-scheduler")
        render_cli_tip(
            format_cli_command(train_cmd_parts),
            note=t("cli_tip.train_note"),
            container=train_ctrl,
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
            except Exception as exc:  # noqa: BLE001
                progress_bar.empty()
                status_slot.error(
                    t("studio.train_err_body", exc=exc),
                    title=t("studio.train_err_title"),
                )

        versions = list_versions(model_dir)
        if versions:
            active_ver = next((v["version_id"] for v in versions if v.get("is_active")), "-")
            with st.expander(
                t("studio.versions_expander", active=active_ver, count=len(versions)),
                expanded=False,
                icon=":material/history:",
            ):
                ver_df = pd.DataFrame(
                    [
                        {
                            "version_id": v.get("version_id"),
                            "active": "✓" if v.get("is_active") else "",
                            "val_mse": v.get("best_val_loss"),
                            "rnn_type": v.get("rnn_type"),
                            "hidden_dim": v.get("hidden_dim"),
                            "created_at": str(v.get("created_at", ""))[:19].replace("T", " "),
                        }
                        for v in versions
                    ]
                )
                st.dataframe(
                    ver_df,
                    hide_index=True,
                    column_config={
                        "version_id": st.column_config.TextColumn("version_id", help=TERMS["col_ver_id"]),
                        "active": st.column_config.TextColumn("active", help=TERMS["col_ver_active"]),
                        "val_mse": st.column_config.NumberColumn("val_mse", help=TERMS["reconstruction_mse"]),
                        "rnn_type": st.column_config.TextColumn("rnn_type", help=TERMS["rnn_type"]),
                        "hidden_dim": st.column_config.NumberColumn("hidden_dim", help=TERMS["hidden_dim"]),
                    },
                    width="stretch",
                    alt="Saved model versions and validation MSE scores in the local model registry",
                )

                inactive_ids = [v["version_id"] for v in versions if not v.get("is_active")]
                model_cli_lines = [
                    format_cli_command(["uv", "run", "python", "-m", "cli", "model", "list", "--model-dir", model_dir])
                ]
                if inactive_ids:
                    v_col1, v_col2 = st.columns([3, 1], vertical_alignment="bottom")
                    with v_col1:
                        target_ver = st.selectbox(
                            t("studio.rollback_select_label"),
                            options=inactive_ids,
                            help=TERMS["model_rollback"],
                            key=f"rollback_target_{model_dir}",
                        )
                    with v_col2:
                        do_rollback = st.button(
                            t("studio.rollback_btn"),
                            icon=":material/restore:",
                            help=TERMS["model_rollback"],
                            width="stretch",
                            key=f"rollback_btn_{model_dir}",
                        )
                    model_cli_lines.append(
                        format_cli_command(
                            [
                                "uv",
                                "run",
                                "python",
                                "-m",
                                "cli",
                                "model",
                                "rollback",
                                "--model-dir",
                                model_dir,
                                "--version",
                                str(target_ver),
                                "--data-dir",
                                processed_dir,
                            ]
                        )
                    )
                    if do_rollback and target_ver:
                        try:
                            rollback_model(model_dir, version_id=target_ver, data_dir=processed_dir)
                            clear_artifact_caches()
                            st.success(t("studio.rollback_done", version=target_ver))
                            st.rerun()
                        except (VersionCompatibilityError, ValueError, FileNotFoundError) as exc:
                            st.error(t("studio.rollback_err", exc=exc))
                render_cli_tip("\n".join(model_cli_lines), note=t("cli_tip.rollback_note"))

