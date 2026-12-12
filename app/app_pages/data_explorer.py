"""Data exploration and single-user extraction page."""

import os

import numpy as np
import polars as pl
import streamlit as st

from app.utils.artifacts import (
    clear_artifact_caches,
    detect_local_csv,
    discover_parquet_files,
    load_all_user_ids,
    load_candidate_users,
    load_engineered_features,
    load_user_parquet,
)
from app.utils.charts import render_split_breakdown
from app.utils.glossary import TERMS
from app.utils.i18n import format_pct, t
from app.utils.ui import card_header, render_parquet_selector
from core.extract import (
    extract_user_sessions,
    resolve_csv_path,
)
from core.preprocess import compute_split_indices
from core.synthetic import (
    SCENARIO_CHOICES,
    SYNTHESIZER_CHOICES,
    generate_synthetic_user,
    load_sdv_report,
)

st.caption(t("explorer.page_caption"))

local_csv = detect_local_csv()

with st.container(border=True):
    controls = card_header(
        t("explorer.source_title"),
        t("explorer.source_caption"),
        help=TERMS["synthetic_data"],
    )
    source_mode = controls.segmented_control(
        t("explorer.source_mode_label"),
        options=["csv", "synthetic"],
        default="csv",
        format_func=lambda k: t("explorer.source_csv") if k == "csv" else t("explorer.source_synthetic"),
        required=True,
        label_visibility="collapsed",
        key="explorer_source_mode",
    )

    if source_mode == "csv":
        st.caption(
            t("explorer.local_csv_found", path=local_csv)
            if local_csv
            else t("explorer.local_csv_missing")
        )
        with st.form("extract_user_form"):
            col1, col2, col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
            with col1:
                user_id_str = st.text_input(
                    t("explorer.target_uid_label"),
                    value="",
                    placeholder=t("explorer.target_uid_placeholder"),
                    help=t("explorer.target_uid_help"),
                )
            with col2:
                csv_override = st.text_input(
                    t("explorer.csv_override_label"),
                    value=local_csv or "",
                    placeholder="rba-data/rba-dataset.csv",
                )
            with col3:
                extract_submitted = st.form_submit_button(
                    t("explorer.extract_btn"),
                    type="primary",
                    icon=":material/download:",
                    width="stretch",
                )

        if extract_submitted:
            raw_input = user_id_str.strip()
            try:
                csv_path = resolve_csv_path(csv_override.strip() or None)
                if not raw_input:
                    with st.spinner(t("spinners.scanning_candidates")):
                        suggested_df = load_candidate_users(csv_path, min_logins=100, top_k=10)
                    st.session_state.candidate_users_df = suggested_df
                    st.info(
                        t("explorer.suggested_info_body"),
                        title=t("explorer.suggested_info_title"),
                        icon=":material/person_search:",
                    )
                else:
                    if raw_input.lower() in {"random", "rastgele"}:
                        with st.spinner(t("spinners.scanning_all_users")):
                            all_user_ids = load_all_user_ids(csv_path)
                        if all_user_ids.size == 0:
                            raise ValueError(t("explorer.no_valid_uid_err"))
                        target_uid = int(np.random.default_rng().choice(all_user_ids))
                        mode_note = t("explorer.random_mode_note")
                    else:
                        try:
                            target_uid = int(raw_input)
                        except ValueError as parse_err:
                            raise ValueError(t("explorer.invalid_uid_err", raw=raw_input)) from parse_err
                        mode_note = ""

                    with st.spinner(t("explorer.extracting_spinner", uid=target_uid)):
                        user_df, out_path = extract_user_sessions(
                            csv_path,
                            target_uid,
                            output_dir=st.session_state.data_dir,
                        )
                    clear_artifact_caches()
                    st.session_state.selected_parquet = out_path
                    st.session_state.last_extract_notice = t(
                        "explorer.extract_success_notice",
                        uid=target_uid,
                        mode_note=mode_note,
                        count=user_df.height,
                        out_path=out_path,
                    )
                    st.rerun()
            except Exception as exc:
                st.error(
                    t("explorer.extract_err_body", exc=exc),
                    title=t("explorer.extract_err_title"),
                )

        if "candidate_users_df" in st.session_state:
            st.markdown(t("explorer.candidates_heading"), help=TERMS["ato"])
            st.dataframe(
                st.session_state.candidate_users_df,
                hide_index=True,
                alt=t("explorer.candidates_alt"),
            )

        scan_exp = st.expander(
            t("explorer.custom_scan_exp"),
            icon=":material/person_search:",
            on_change="rerun",
        )
        if scan_exp.open:
            with scan_exp:
                st.caption(t("explorer.custom_scan_warning"))
                c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
                with c1:
                    min_logins = st.number_input(
                        t("explorer.min_logins_label"),
                        min_value=50,
                        max_value=5000,
                        value=100,
                        step=50,
                    )
                with c2:
                    top_k = st.number_input(
                        t("explorer.top_k_label"),
                        min_value=3,
                        max_value=30,
                        value=10,
                        step=1,
                    )
                with c3:
                    scan_clicked = st.button(
                        t("explorer.scan_csv_btn"),
                        icon=":material/search:",
                        width="stretch",
                    )

                if scan_clicked:
                    try:
                        csv_path = resolve_csv_path(csv_override.strip() or None)
                        with st.spinner(t("spinners.scanning_candidates")):
                            st.session_state.candidate_users_df = load_candidate_users(
                                csv_path, min_logins=int(min_logins), top_k=int(top_k)
                            )
                        st.rerun()
                    except Exception as exc:
                        st.error(
                            t("explorer.scan_err_body", exc=exc),
                            title=t("explorer.scan_err_title"),
                        )
    else:
        existing_parquets = discover_parquet_files(st.session_state.data_dir)
        ref_options = [None, *existing_parquets]
        with st.form("synthetic_user_form"):
            m1, m2 = st.columns(2)
            with m1:
                synth_model = st.selectbox(
                    t("explorer.synth_model_label"),
                    options=list(SYNTHESIZER_CHOICES),
                    format_func=lambda k: t(f"synthesizers.{k}"),
                    help=TERMS["sdv_synthesizer"],
                )
            with m2:
                synth_ref = st.selectbox(
                    t("explorer.synth_ref_label"),
                    options=ref_options,
                    format_func=lambda p: t("explorer.synth_ref_none") if p is None else os.path.basename(p),
                    help=TERMS["sdv_reference"],
                )

            s1, s2, s3 = st.columns(3)
            with s1:
                synth_logins = st.number_input(
                    t("explorer.synth_logins_label"),
                    min_value=100,
                    max_value=2000,
                    value=400,
                    step=50,
                )
                synth_uid = st.text_input(
                    t("explorer.synth_uid_label"),
                    value="",
                    placeholder=t("explorer.synth_uid_placeholder"),
                )
                synth_epochs = st.number_input(
                    t("explorer.synth_epochs_label"),
                    min_value=10,
                    max_value=300,
                    value=40,
                    step=10,
                )
            with s2:
                synth_scenario = st.selectbox(
                    t("explorer.synth_scenario_label"),
                    options=list(SCENARIO_CHOICES),
                    format_func=lambda k: t(f"scenarios.{k}"),
                    help=TERMS["ato_scenario"],
                )
                synth_ato_pos = st.slider(
                    t("explorer.synth_ato_pos_label"),
                    min_value=0.45,
                    max_value=0.85,
                    value=0.75,
                    step=0.05,
                )
                synth_eval = st.checkbox(
                    t("explorer.synth_eval_label"),
                    value=True,
                    help=TERMS["sdv_quality_report"],
                )
            with s3:
                synth_noise = st.slider(
                    t("explorer.synth_noise_label"),
                    min_value=0.0,
                    max_value=0.25,
                    value=0.05,
                    step=0.01,
                    help=TERMS["noise_level"],
                )
                synth_seed = st.number_input(
                    t("explorer.synth_seed_label"),
                    min_value=0,
                    max_value=9999,
                    value=42,
                    help=TERMS["seed"],
                )

            synth_submitted = st.form_submit_button(
                t("explorer.synth_submit_btn"),
                type="primary",
                icon=":material/science:",
                width="stretch",
            )

        if synth_submitted:
            try:
                parsed_uid = int(synth_uid.strip()) if synth_uid.strip() else None
                with st.spinner(t("explorer.synth_spinner", model=synth_model)):
                    synth_df, out_path = generate_synthetic_user(
                        user_id=parsed_uid,
                        num_logins=int(synth_logins),
                        ato_position=float(synth_ato_pos),
                        scenario=str(synth_scenario),
                        noise_level=float(synth_noise),
                        seed=int(synth_seed),
                        output_dir=st.session_state.data_dir,
                        synthesizer=str(synth_model),
                        reference_parquet=synth_ref,
                        epochs=int(synth_epochs),
                        evaluate=bool(synth_eval),
                    )
                clear_artifact_caches()
                st.session_state.selected_parquet = out_path
                rep = load_sdv_report(out_path)
                qual_note = (
                    t(
                        "explorer.synth_qual_note",
                        quality=rep["overall_quality_pct"],
                        diagnostic=rep["diagnostic_pct"],
                    )
                    if rep and "overall_quality_pct" in rep
                    else ""
                )
                st.session_state.last_extract_notice = t(
                    "explorer.synth_success_notice",
                    count=synth_df.height,
                    model=synth_model,
                    scenario=synth_scenario,
                    qual_note=qual_note,
                    out_path=out_path,
                )
                st.rerun()
            except Exception as exc:
                st.error(
                    t("explorer.synth_err_body", exc=exc),
                    title=t("explorer.synth_err_title"),
                )

    if st.session_state.get("last_extract_notice"):
        st.success(
            st.session_state.pop("last_extract_notice"),
            title=t("explorer.data_ready_title"),
            icon=":material/check_circle:",
        )

with st.container(border=True):
    card_header(
        t("explorer.inspect_title"),
        t("explorer.inspect_caption"),
    )
    selected_parquet = render_parquet_selector(key="explorer_parquet_select")

if not selected_parquet or not os.path.isfile(selected_parquet):
    st.info(
        t("explorer.no_data_info_body"),
        title=t("explorer.no_data_info_title"),
        icon=":material/info:",
    )
    st.stop()

with st.spinner(t("spinners.loading_sessions")):
    raw_df = load_user_parquet(selected_parquet)
with st.spinner(t("spinners.computing_features")):
    feat_df = load_engineered_features(selected_parquet)

total_sessions = raw_df.height
ato_count = int(raw_df["Is Account Takeover"].cast(pl.Int64).sum())
success_rate = float(raw_df["Login Successful"].cast(pl.Float64).mean() * 100.0)
unique_countries = int(raw_df["Country"].n_unique())
unique_asns = int(raw_df["ASN"].n_unique())

with st.grid(4, gap="medium"):
    st.metric(t("explorer.metric_total_sessions"), f"{total_sessions:,}", border=True, height="stretch")
    st.metric(t("explorer.metric_ato_events"), f"{ato_count}", help=TERMS["ato"], border=True, height="stretch")
    st.metric(
        t("explorer.metric_success_rate"),
        format_pct(success_rate, decimals=1),
        border=True,
        height="stretch",
    )
    st.metric(
        t("explorer.metric_unique_country_asn"),
        f"{unique_countries} / {unique_asns}",
        help=TERMS["asn"],
        border=True,
        height="stretch",
    )

sdv_report = load_sdv_report(selected_parquet)
if sdv_report:
    with st.container(border=True):
        card_header(
            t("explorer.sdv_report_title"),
            t(
                "explorer.sdv_report_caption",
                synthesizer=sdv_report.get("synthesizer", "—"),
                reference=sdv_report.get("reference_source", "—"),
                scenario=sdv_report.get("scenario", "—"),
            ),
            badge=":green-badge[:material/verified: SDV 2.2]",
            help=TERMS["sdv_quality_report"],
        )
        if "overall_quality_pct" in sdv_report:
            with st.grid(4, gap="medium"):
                st.metric(
                    t("explorer.metric_sdv_overall"),
                    format_pct(sdv_report["overall_quality_pct"], decimals=1),
                    border=True,
                    height="stretch",
                )
                st.metric(
                    t("explorer.metric_sdv_shapes"),
                    format_pct(sdv_report["column_shapes_pct"], decimals=1),
                    border=True,
                    height="stretch",
                )
                st.metric(
                    t("explorer.metric_sdv_trends"),
                    format_pct(sdv_report["column_pair_trends_pct"], decimals=1),
                    border=True,
                    height="stretch",
                )
                st.metric(
                    t("explorer.metric_sdv_diag"),
                    format_pct(sdv_report["diagnostic_pct"], decimals=1),
                    border=True,
                    height="stretch",
                )
        if sdv_report.get("cag_constraints"):
            st.caption(
                t(
                    "explorer.cag_constraints_caption",
                    constraints=" · ".join(f"`{c}`" for c in sdv_report["cag_constraints"]),
                )
            )

with st.container(border=True):
    card_header(
        t("explorer.split_preview_title"),
        t("explorer.split_preview_caption"),
        help=TERMS["chronological_split"],
    )
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        preview_seq = st.number_input(
            t("studio.seq_len_label"),
            min_value=3,
            max_value=50,
            value=10,
            help=TERMS["seq_len"],
        )
    with sc2:
        preview_buffer = st.number_input(
            t("explorer.preview_buffer_label"),
            min_value=int(preview_seq),
            max_value=200,
            value=max(30, int(preview_seq)),
            help=TERMS["test_buffer"],
        )
    with sc3:
        preview_ratio = st.slider(
            t("studio.train_ratio_label"),
            min_value=0.5,
            max_value=0.9,
            value=0.8,
            step=0.05,
            help=TERMS["train_ratio"],
        )

    try:
        splits = compute_split_indices(
            feat_df,
            seq_len=int(preview_seq),
            train_ratio=float(preview_ratio),
            test_buffer=int(preview_buffer),
        )
        train_rows = splits["train_end_idx"]
        val_rows = splits["val_end_idx"] - splits["train_end_idx"]
        test_rows = splits["total_rows"] - splits["val_end_idx"]
        render_split_breakdown(train_rows, val_rows, test_rows, key="explorer_split_bar")
        if splits.get("adapted"):
            st.caption(t("explorer.adapted_split_note"))
    except ValueError as exc:
        st.warning(str(exc), icon=":material/warning:")

with st.container(border=True):
    controls = card_header(
        t("explorer.table_title"),
        t("explorer.table_caption", name=os.path.basename(selected_parquet)),
        help=TERMS["causal_features"],
    )
    table_mode = controls.segmented_control(
        t("explorer.table_view_label"),
        options=["raw", "causal", "ato_only"],
        default="raw",
        format_func=lambda k: t(f"explorer.table_{k}"),
        required=True,
        label_visibility="collapsed",
        key="explorer_table_mode",
    )

    if table_mode == "raw":
        st.dataframe(
            raw_df.to_pandas(),
            hide_index=True,
            height=380,
            alt=t("explorer.table_raw_alt"),
        )
    elif table_mode == "causal":
        causal_cols = [
            c
            for c in feat_df.columns
            if c
            in (
                "Login Timestamp",
                "Country",
                "ASN",
                "Device Type",
                "Is Account Takeover",
                "is_weekend",
                "causal_hour_zscore",
                "is_legacy_or_auto_ua",
            )
            or c.startswith(
                (
                    "hour_",
                    "weekday_",
                    "log_time",
                    "country_",
                    "asn_",
                    "device_",
                    "prev_",
                    "fast_",
                    "recent_",
                    "is_new_",
                    "hist_freq_",
                    "login_count_",
                    "failed_count_",
                    "distinct_",
                )
            )
        ]
        st.dataframe(
            feat_df.select(causal_cols).to_pandas(),
            hide_index=True,
            height=380,
            alt=t("explorer.table_causal_alt"),
        )
    else:
        ato_only = raw_df.filter(pl.col("Is Account Takeover").cast(pl.Int8) == 1).to_pandas()
        st.dataframe(
            ato_only,
            hide_index=True,
            alt=t("explorer.table_ato_alt"),
        )
