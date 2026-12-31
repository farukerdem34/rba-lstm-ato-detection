"""Evaluation & anomaly analysis section component for Model Studio."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    build_test_window_table,
    compute_sigma_sweep,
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
from app.utils.ui import (
    card_header,
    format_cli_command,
    render_cli_tip,
    render_kpi_metrics,
)
from core.autotune import find_optimal_sigma
from core.evaluate import ModelCompatibilityError
from core.schema import DatasetProfile

_STATUS_LABEL_KEYS = {
    "Anomaly": "common.status_ato",
    "False alarm": "common.status_false_alarm",
    "Flagged": "common.status_false_alarm",
    "Normal": "common.status_normal",
}


@st.fragment
def render_evaluation_section(
    selected_parquet: str,
    profile: DatasetProfile,
    processed_dir: str,
    model_dir: str,
) -> None:
    """Render evaluation controls, KPIs, anomaly plots, and filterable test-window table."""
    pending_updates = st.session_state.pop("_pending_studio_updates", None)
    if isinstance(pending_updates, dict):
        for k, v in pending_updates.items():
            st.session_state[k] = v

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
            help=TERMS["analysis_view"],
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
                help=TERMS["rule_escalation"],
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
            if "studio_sigma_slider" not in st.session_state:
                st.session_state["studio_sigma_slider"] = float(st.session_state.sigma)
            sigma = st.slider(
                t("studio.sigma_slider_label"),
                min_value=0.5,
                max_value=20.0,
                step=0.1,
                help=TERMS["threshold_sigma"],
                key="studio_sigma_slider",
            )
            st.session_state.sigma = sigma

        eval_cmd_parts = [
            "uv",
            "run",
            "python",
            "-m",
            "cli",
            "evaluate",
            "--data-dir",
            processed_dir,
            "--model-dir",
            model_dir,
            "--sigma",
            f"{float(sigma):.1f}",
            "--scoring-mode",
            str(scoring_mode),
            "--decision-mode",
            str(decision_mode),
            "--no-show",
        ]
        if not enable_rule_escalation:
            eval_cmd_parts.append("--no-rule-escalation")
        render_cli_tip(
            format_cli_command(eval_cmd_parts),
            note=t("cli_tip.evaluate_note"),
            container=controls,
        )
        with btn_col:  # noqa: SIM117
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                with st.popover(
                    t("studio.threshold_bounds_btn"),
                    icon=":material/tune:",
                    help=TERMS["threshold_bounds_popover"],
                ):
                    has_test_labels = any(int(v) >= 0 for v in eval_bundle["y_test"])
                    sigma_methods = (
                        ["validation_quantile", "test_far_constrained"]
                        if has_test_labels
                        else ["validation_quantile"]
                    )
                    if st.session_state.get("bound_sigma_method") not in sigma_methods:
                        st.session_state["bound_sigma_method"] = "validation_quantile"
                    s_method = st.segmented_control(
                        t("studio.sigma_method_label"),
                        options=sigma_methods,
                        default="validation_quantile",
                        format_func=lambda k: (
                            t("studio.sigma_method_val")
                            if k == "validation_quantile"
                            else t("studio.sigma_method_test")
                        ),
                        required=True,
                        help=TERMS["auto_sigma"],
                        key="bound_sigma_method",
                    )
                    s_bounds = st.slider(
                        t("studio.sigma_range_label"),
                        min_value=0.5,
                        max_value=20.0,
                        value=(1.0, 15.0),
                        step=0.1,
                        help=TERMS["sigma_range"],
                        key="bound_sigma_range",
                    )
                    s_target_far = st.slider(
                        t("studio.target_far_label"),
                        min_value=1.0,
                        max_value=20.0,
                        value=5.0,
                        step=0.5,
                        help=TERMS["target_far"],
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
            except Exception as exc:  # noqa: BLE001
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
        profile=profile,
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
                anomaly_idx=metrics["anomaly_idx"],
                scoring_mode=str(scoring_mode),
                key="studio_anomaly_timeline",
            )

        left_col, right_col = st.columns(2)
        with left_col:  # noqa: SIM117
            with st.container(border=True):
                card_header(
                    t("studio.ato_summary_title"),
                    t("studio.ato_summary_caption"),
                    help=TERMS["ato"],
                )
                top_idx = (
                    metrics["anomaly_idx"]
                    if metrics["anomaly_idx"] is not None
                    else (
                        metrics["top_anomalies"][0]["window_idx"]
                        if metrics.get("top_anomalies")
                        else None
                    )
                )
                if top_idx is not None:
                    focus_row = window_df.loc[window_df["window_idx"] == top_idx].iloc[0]
                    focus_dec = metrics["decisions"][top_idx]
                    focus_reasons = metrics["explanations"][top_idx]
                    focus_score = float(focus_row["score"])
                    focus_pct = float(focus_row["percentile_pct"])
                    ratio = focus_score / max(metrics["val_mean"], 1e-9)
                    score_label = (
                        t("studio.score_label_maha")
                        if scoring_mode == "mahalanobis"
                        else t("studio.score_label_mse")
                    )
                    summary_rows = [
                        (t("studio.row_ato_idx"), str(top_idx)),
                        (score_label, f"{focus_score:.5f}"),
                        (t("studio.row_anomaly_pct"), format_pct(focus_pct, decimals=1)),
                        (t("studio.row_val_ratio"), f"{ratio:.2f}×"),
                        (
                            t("studio.row_rba_decision"),
                            f"{translate_tier_label(focus_dec['tier'])} (ML: {focus_dec['ml_tier']})",
                        ),
                    ]
                    if metrics["rank"] is not None:
                        summary_rows.append((t("studio.row_rank"), f"{metrics['rank']} / {metrics['total_windows']}"))
                    if focus_dec["triggered_rules"]:
                        rule_map = {r.rule_id: r.label for r in profile.rules}
                        localized_rules = [rule_map.get(r, translate_rule_text(r)) for r in focus_dec["triggered_rules"]]
                        summary_rows.append((t("studio.row_triggered_rules"), "; ".join(localized_rules)))
                    for col_name in profile.effective_context_cols():
                        if col_name in focus_row.index:
                            summary_rows.append((col_name, str(focus_row[col_name])))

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
                                for r in focus_reasons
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

        with right_col:  # noqa: SIM117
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
        with left_col, st.container(border=True):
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

        with right_col:  # noqa: SIM117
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
                    help=TERMS["sweep_sampling"],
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
                help=TERMS["table_sort_mode"],
                key="studio_sort_mode",
            )
            status_opts = ["Anomaly", "False alarm", "Normal"] if metrics["has_labels"] else ["Flagged", "Normal"]
            default_statuses = ["Anomaly", "False alarm"] if metrics["has_labels"] else ["Flagged", "Normal"]
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                selected_statuses = st.pills(
                    t("studio.filter_status_label"),
                    options=status_opts,
                    default=default_statuses,
                    format_func=lambda s: t(_STATUS_LABEL_KEYS.get(s, s)),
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

            filtered_df = window_df[
                window_df["status"].isin(selected_statuses)
                & window_df["tier"].isin(selected_tiers)
            ]

            if sort_mode == "score_desc":
                filtered_df = filtered_df.sort_values("score", ascending=False)
            else:
                filtered_df = filtered_df.sort_values("window_idx", ascending=True)

            st.dataframe(
                filtered_df,
                hide_index=True,
                height=380,
                column_config={
                    "window_idx": st.column_config.NumberColumn("window_idx", help=TERMS["col_window_idx"]),
                    "score": st.column_config.NumberColumn("score", help=TERMS["col_score"]),
                    "percentile_pct": st.column_config.NumberColumn(
                        "percentile_pct", help=TERMS["anomaly_percentile"]
                    ),
                    "tier": st.column_config.TextColumn("tier", help=TERMS["rba_decision"]),
                    "rule_escalated": st.column_config.CheckboxColumn(
                        "rule_escalated", help=TERMS["col_rule_escalated"]
                    ),
                    "label": st.column_config.NumberColumn("label", help=TERMS["col_label"]),
                    "flagged": st.column_config.NumberColumn("flagged", help=TERMS["col_flagged"]),
                    "status": st.column_config.TextColumn("status", help=TERMS["col_status"]),
                    "top_reasons": st.column_config.TextColumn("top_reasons", help=TERMS["explainability"]),
                },
                alt=t("studio.windows_table_alt"),
            )

            st.download_button(
                t("studio.download_csv_btn"),
                data=lambda: filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"rba_lstm_test_windows_sigma_{sigma:.1f}.csv",
                mime="text/csv",
                icon=":material/download:",
                help=TERMS["download_csv"],
            )

