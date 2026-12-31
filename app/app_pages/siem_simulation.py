"""Step 6B — Real-Time SIEM Simulation: automatic live streaming, prequential online learning, and SOC feedback."""

from __future__ import annotations

import json
import logging

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

from app.utils.artifacts import get_pipeline_manager, has_processed_artifacts, load_processed_meta
from app.utils.charts import render_siem_live_timeline
from app.utils.glossary import TERMS
from app.utils.i18n import get_lang, t, translate_feature_reason, translate_rule_text
from app.utils.ui import (
    card_header,
    compute_workflow_state,
    enforce_workflow_gate,
    format_cli_command,
    render_cli_tip,
    render_step_progress_bar,
)
from core.siem import (
    ANALYST_TAGS,
    AnomalyInjectorFactory,
    alerts_to_jsonl,
)

root = st.session_state.artifacts_root
mgr = get_pipeline_manager(root)

st.caption(t("siem.page_caption"))

siem_mode = st.segmented_control(
    t("siem.mode_selector_label"),
    options=["simulated", "elasticsearch"],
    default="simulated",
    format_func=lambda m: (
        t("siem.mode_simulated") if m == "simulated" else t("siem.mode_elasticsearch")
    ),
    required=True,
    help=TERMS["siem_mode_selector"],
    key="siem_source_mode",
)

if siem_mode == "elasticsearch":
    st.session_state["_siem_streaming"] = False
    from app.components.siem_elastic import render_elastic_siem_workspace

    render_elastic_siem_workspace()
    st.stop()
else:
    if st.session_state.get("_es_siem_session") is not None:
        from app.components.siem_elastic import _close_existing_session

        _close_existing_session()
    else:
        st.session_state["_es_siem_streaming"] = False

ds_id, ent_slug, profile, ws = enforce_workflow_gate()
render_step_progress_bar(compute_workflow_state())

session_sig = f"{ds_id}:{ent_slug}:{profile.schema_hash()}"
if st.session_state.get("_siem_sig") != session_sig:
    st.session_state["_siem_sig"] = session_sig
    st.session_state.pop("_siem_engine", None)
    st.session_state.pop("_siem_sink", None)
    st.session_state.pop("_siem_meta", None)
    st.session_state.pop("_siem_init_notice", None)
    st.session_state["_siem_streaming"] = False
    if has_processed_artifacts(ws.processed_dir):
        try:
            _pmeta = load_processed_meta(ws.processed_dir)
            if _pmeta.get("profile_hash") == profile.schema_hash():
                _seq_seed = max(2, min(30, int(_pmeta.get("seq_len", 8))))
                st.session_state["siem_seq_len"] = _seq_seed
        except Exception as exc:
            logger.warning("Failed to seed siem_seq_len from processed metadata: %s", exc)

with st.container(border=True):
    ctrl = card_header(
        f"{profile.name} (`{ds_id}`) · `{ent_slug}`",
        t("siem.workspace_caption"),
        badge=f":green-badge[:material/check_circle: {profile.schema_hash()}]",
        help=TERMS["schema_hash"],
    )
    if ctrl.button(
        t("workflow.change_data_btn"),
        icon=":material/arrow_back:",
        help=TERMS["workflow_back_pipeline"],
        key="siem_back_data",
    ):
        st.session_state["_siem_streaming"] = False
        st.switch_page("app_pages/data_explorer.py")

is_initialized = "_siem_engine" in st.session_state and "_siem_sink" in st.session_state

# ------------------------------------------------------------------
# Stream & Online Detector Configuration + Auto-Stream Controls
# ------------------------------------------------------------------
with st.container(border=True):
    if is_initialized:
        eng_preview = st.session_state["_siem_engine"]
        if eng_preview.is_exhausted:
            init_badge = f":green-badge[:material/task_alt: {t('siem.stream_completed_badge')}]"
        elif st.session_state.get("_siem_streaming", False):
            init_badge = f":green-badge[:material/sensors: {t('siem.stream_live_badge')}]"
        else:
            init_badge = f":blue-badge[:material/pause_circle: {t('siem.stream_paused_badge')}]"
    else:
        init_badge = f":orange-badge[:material/radio_button_unchecked: {t('siem.stream_not_init_badge')}]"
    cfg_ctrl = card_header(
        t("siem.config_title"),
        t("siem.config_caption"),
        badge=init_badge,
        help=TERMS["siem_config"],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        seq_len = st.number_input(
            t("studio.seq_len_label"),
            min_value=2,
            max_value=30,
            value=8,
            help=TERMS["seq_len"],
            key="siem_seq_len",
        )
        warmup_events = st.number_input(
            t("siem.warmup_label"),
            min_value=5,
            max_value=200,
            value=30,
            help=TERMS["siem_warmup"],
            key="siem_warmup",
        )
    with c2:
        hidden_dim = st.selectbox(
            t("siem.hidden_dim_label"),
            options=[16, 32, 64],
            index=1,
            help=TERMS["hidden_dim"],
            key="siem_hidden",
        )
        rnn_type = st.segmented_control(
            t("siem.backbone_label"),
            options=["lstm", "gru"],
            default="lstm",
            required=True,
            help=TERMS["rnn_type"],
            key="siem_rnn",
        )
    with c3:
        sigma = st.slider(
            t("siem.sigma_label"),
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.25,
            help=TERMS["threshold_sigma"],
            key="siem_sigma",
        )
        scoring_mode = st.segmented_control(
            t("siem.scoring_label"),
            options=["mse", "mahalanobis"],
            default="mse",
            required=True,
            help=TERMS["scoring_mode"],
            key="siem_scoring",
        )
    with c4:
        events_per_tick = st.select_slider(
            t("siem.speed_events_label"),
            options=[1, 2, 3, 5, 10, 20],
            value=3,
            help=TERMS["siem_events_per_tick"],
            key="siem_events_per_tick",
        )
        tick_interval = st.select_slider(
            t("siem.speed_interval_label"),
            options=[0.25, 0.5, 1.0, 2.0],
            value=0.5,
            format_func=lambda s: f"{s}s",
            help=TERMS["siem_tick_interval"],
            key="siem_tick_interval",
        )

    opt_c1, opt_c2, opt_c3 = st.columns(3)
    with opt_c1:
        adaptive_threshold = st.toggle(
            t("siem.adaptive_threshold_label"),
            value=True,
            help=TERMS["siem_adaptive_threshold"],
            key="siem_adaptive",
        )
    with opt_c2:
        enable_rule_escalation = st.toggle(
            t("studio.rule_escalation_label"),
            value=True,
            help=TERMS["rule_escalation"],
            key="siem_rule_escalation",
        )
    with opt_c3:
        auto_soc = st.toggle(
            t("siem.auto_soc_label"),
            value=False,
            help=t("siem.auto_soc_help"),
            key="siem_auto_soc",
        )

    sim_cmd_parts = [
        "uv",
        "run",
        "python",
        "-m",
        "cli",
        "simulate",
        "--parquet",
        ws.events_path,
        "--profile",
        ds_id,
        "--seq-len",
        str(int(seq_len)),
        "--warmup-events",
        str(int(warmup_events)),
        "--hidden-dim",
        str(int(hidden_dim)),
        "--num-layers",
        "1",
        "--rnn-type",
        str(rnn_type),
        "--sigma",
        f"{float(sigma):.2f}",
        "--scoring-mode",
        str(scoring_mode),
        "--adaptive-threshold" if adaptive_threshold else "--no-adaptive-threshold",
        "--format",
        "ecs",
        "--output",
        "-",
    ]
    if not enable_rule_escalation:
        sim_cmd_parts.append("--no-rule-escalation")
    render_cli_tip(
        format_cli_command(sim_cmd_parts),
        note=t("cli_tip.siem_config_note"),
        container=cfg_ctrl,
    )

    btn_c1, btn_c2, btn_c3, btn_c4 = st.columns(4)
    with btn_c1:
        init_clicked = st.button(
            t("siem.init_start_btn"),
            type="primary",
            icon=":material/play_circle:",
            help=TERMS["siem_init_btn"],
            width="stretch",
            key="siem_btn_init",
        )

    if init_clicked:
        try:
            with st.spinner(t("siem.init_spinner")):
                engine, mem_sink, siem_meta = mgr.create_stream_session(
                    ds_id,
                    ent_slug,
                    seq_len=int(seq_len),
                    warmup_events=int(warmup_events),
                    hidden_dim=int(hidden_dim),
                    num_layers=1,
                    rnn_type=str(rnn_type),
                    sigma=float(sigma),
                    scoring_mode=str(scoring_mode),
                    enable_rule_escalation=bool(enable_rule_escalation),
                    adaptive_threshold=bool(adaptive_threshold),
                    auto_soc_analyst=bool(auto_soc),
                    max_memory_events=5000,
                    force_preprocess=True,
                    lang=get_lang(),
                )
            st.session_state["_siem_engine"] = engine
            st.session_state["_siem_sink"] = mem_sink
            st.session_state["_siem_meta"] = siem_meta
            st.session_state["_siem_streaming"] = True
            st.session_state["_siem_init_notice"] = t(
                "siem.init_success",
                entity=ent_slug,
                total=siem_meta["total_rows"],
                seq_len=siem_meta["seq_len"],
                warmup=siem_meta["warmup_events"],
                n_feats=len(siem_meta["num_cols"]),
            )
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc), title=t("siem.init_err_title"))

    if st.session_state.get("_siem_init_notice"):
        st.success(st.session_state.pop("_siem_init_notice"), icon=":material/check_circle:")

    if not is_initialized:
        with btn_c2:
            st.button(
                t("siem.pause_btn"),
                icon=":material/pause:",
                help=TERMS["siem_pause_resume_btn"],
                width="stretch",
                disabled=True,
                key="siem_pause_dis",
            )
        with btn_c3:
            st.button(
                t("siem.step_1_btn"),
                icon=":material/skip_next:",
                help=TERMS["siem_step_1_btn"],
                width="stretch",
                disabled=True,
                key="siem_step1_dis",
            )
        with btn_c4:
            st.button(
                t("siem.reset_btn"),
                icon=":material/restart_alt:",
                help=TERMS["siem_reset_btn"],
                width="stretch",
                disabled=True,
                key="siem_reset_dis",
            )
        st.info(t("siem.click_init_first"), icon=":material/info:")
        st.stop()

    engine = st.session_state["_siem_engine"]
    mem_sink = st.session_state["_siem_sink"]
    engine.detector.configure(
        sigma=float(sigma),
        scoring_mode=str(scoring_mode),
        enable_rule_escalation=bool(enable_rule_escalation),
        adaptive_threshold=bool(adaptive_threshold),
    )
    engine.auto_soc_analyst = bool(auto_soc)

    is_streaming = bool(st.session_state.get("_siem_streaming", False)) and not engine.is_exhausted

    with btn_c2:
        if is_streaming:
            if st.button(
                t("siem.pause_btn"),
                icon=":material/pause:",
                help=TERMS["siem_pause_resume_btn"],
                width="stretch",
                key="siem_btn_pause",
            ):
                st.session_state["_siem_streaming"] = False
                st.rerun()
        else:
            if st.button(
                t("siem.resume_btn"),
                icon=":material/play_arrow:",
                help=TERMS["siem_pause_resume_btn"],
                width="stretch",
                disabled=engine.is_exhausted,
                key="siem_btn_resume",
            ):
                st.session_state["_siem_streaming"] = True
                st.rerun()
    with btn_c3:
        if st.button(
            t("siem.step_1_btn"),
            icon=":material/skip_next:",
            help=TERMS["siem_step_1_btn"],
            width="stretch",
            disabled=engine.is_exhausted or is_streaming,
            key="siem_step_1",
        ):
            engine.step()
            st.rerun()
    with btn_c4:
        if st.button(
            t("siem.reset_btn"),
            icon=":material/restart_alt:",
            help=TERMS["siem_reset_btn"],
            width="stretch",
            key="siem_reset",
        ):
            engine.reset()
            mem_sink.clear()
            st.session_state["_siem_streaming"] = False
            st.rerun()

# ------------------------------------------------------------------
# Profile-Aware & Generic Live Anomaly Injector
# ------------------------------------------------------------------
with st.container(border=True):
    inj_ctrl = card_header(t("siem.inject_title"), t("siem.inject_caption"), help=TERMS["siem_injector"])
    avail_scenarios = AnomalyInjectorFactory.available_scenarios(profile)
    default_inj_scen = avail_scenarios[0] if avail_scenarios else "impossible_travel"
    inj_cli = format_cli_command(
        [
            "uv",
            "run",
            "python",
            "-m",
            "cli",
            "simulate",
            "--parquet",
            ws.events_path,
            "--profile",
            ds_id,
            "--inject",
            default_inj_scen,
            "--format",
            "ecs",
            "--output",
            "-",
        ]
    )
    render_cli_tip(inj_cli, note=t("cli_tip.siem_inject_note"), container=inj_ctrl)
    with st.container(horizontal=True):
        for scen in avail_scenarios:
            scen_help_key = f"siem_scen_{scen}"
            scen_help = TERMS[scen_help_key] if scen_help_key in TERMS else TERMS["siem_injector"]
            if st.button(
                scen.replace("_", " ").capitalize(),
                icon=":material/bolt:",
                help=scen_help,
                key=f"inj_{scen}",
            ):
                injected = AnomalyInjectorFactory.generate(
                    scen,
                    profile=profile,
                    entity_id=engine.source.entity_id,
                    last_timestamp=engine.detector.last_timestamp,
                    baseline_fields=engine.detector.last_baseline_fields,
                )
                engine.inject(injected)
                for _ in range(len(injected)):
                    engine.step()
                st.toast(t("siem.injected_scored_toast", count=len(injected), scenario=scen))
                st.rerun()

    custom_exp = st.expander(t("siem.custom_json_title"), on_change="rerun")
    if custom_exp.open:
        with custom_exp:
            sample_payload = {
                c.name: (engine.detector.last_baseline_fields or {}).get(
                    c.name, 0 if c.dtype == "numeric" else "custom_val"
                )
                for c in profile.feature_columns()[:6]
            }
            raw_json = st.text_area(
                t("siem.custom_json_label"),
                value=json.dumps(sample_payload, indent=2, default=str),
                height=140,
                help=TERMS["siem_custom_json"],
                key="siem_custom_payload",
            )
            if st.button(
                t("siem.inject_custom_btn"),
                icon=":material/send:",
                help=TERMS["siem_inject_custom_btn"],
                key="siem_inject_custom",
            ):
                try:
                    payload = json.loads(raw_json)
                    ev = AnomalyInjectorFactory.from_custom_payload(
                        payload,
                        profile=profile,
                        entity_id=engine.source.entity_id,
                        default_timestamp=engine.detector.last_timestamp,
                        baseline_fields=engine.detector.last_baseline_fields,
                    )
                    engine.inject(ev)
                    engine.step()
                    st.success(t("siem.custom_injected_ok"))
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

# ------------------------------------------------------------------
# Automatic Live Streaming Fragment (ticks without full page reload)
# ------------------------------------------------------------------
run_every = float(tick_interval) if is_streaming else None


@st.fragment(run_every=run_every)
def _live_siem_stream_fragment() -> None:
    eng = st.session_state["_siem_engine"]
    sink = st.session_state["_siem_sink"]

    if st.session_state.get("_siem_streaming", False) and not eng.is_exhausted:
        for _ in range(int(events_per_tick)):
            if eng.is_exhausted:
                break
            eng.step()
        if eng.is_exhausted:
            st.session_state["_siem_streaming"] = False
            st.rerun(scope="app")

    alerts = sink.alerts
    stats = sink.summary()
    remaining = eng.remaining_source_events or 0
    total_expected = stats["total_processed"] + remaining

    if total_expected > 0:
        st.progress(
            min(1.0, stats["total_processed"] / total_expected),
            text=t(
                "siem.stream_progress_text",
                processed=stats["total_processed"],
                total=total_expected,
                phase=eng.detector.current_phase,
            ),
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        t("siem.metric_processed"),
        f"{stats['total_processed']} / {total_expected}",
        delta=eng.detector.current_phase,
        delta_color="off",
        help=TERMS["siem_metric_processed"],
        border=True,
        height="stretch",
    )
    k2.metric(
        t("siem.metric_high_alerts"),
        str(stats["high_alerts"]),
        help=TERMS["siem_metric_high_alerts"],
        border=True,
        height="stretch",
    )
    k3.metric(
        t("siem.metric_train_steps"),
        str(eng.detector.train_steps),
        help=TERMS["siem_metric_train_steps"],
        border=True,
        height="stretch",
    )
    k4.metric(
        t("siem.metric_latency"),
        f"{stats['avg_inference_ms']:.2f} ms",
        help=TERMS["siem_metric_latency"],
        border=True,
        height="stretch",
    )

    tc = stats["tier_counts"]
    st.markdown(
        f":green-badge[ALLOW: {tc.get('ALLOW', 0)}] "
        f":blue-badge[MFA: {tc.get('MFA', 0)}] "
        f":orange-badge[ALERT: {tc.get('ALERT', 0)}] "
        f":red-badge[BLOCK: {tc.get('BLOCK', 0)}] "
        f":gray-badge[{t('studio.rba_rule_escalated_badge', count=stats['escalated_count'])}]",
        help=TERMS["rba_decision"],
    )

    if not alerts:
        st.info(t("siem.empty_stream_info"), icon=":material/info:")
        return

    display_limit = int(st.session_state.get("siem_chart_max_events", 250) or 0)
    visible_alerts = alerts[-max(200, display_limit) :] if display_limit > 0 else alerts
    rows = []
    ctx_cols = profile.effective_context_cols()
    for a in visible_alerts:
        has_label = a.event.ground_truth_anomaly is not None or a.event.source == "injected"
        if not has_label:
            outcome = ""
        else:
            is_gt = bool(a.event.ground_truth_anomaly) or a.event.source == "injected"
            if is_gt and a.tier in ("ALERT", "BLOCK", "MFA"):
                outcome = "TP"
            elif is_gt and a.tier == "ALLOW":
                outcome = "FN"
            elif (not is_gt) and a.tier in ("ALERT", "BLOCK"):
                outcome = "FP"
            else:
                outcome = "TN"
        rec = {
            "event_idx": a.event_index,
            "timestamp": a.event.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "score": round(a.score, 5),
            "threshold": round(a.threshold, 5),
            "tier": a.tier,
            "phase": a.phase,
            "source": a.event.source,
            "scenario": a.event.anomaly_scenario or "",
            "outcome": outcome,
            "analyst_tag": a.analyst_tag,
            "rules": ", ".join(translate_rule_text(r) for r in a.triggered_rules),
            "top_reason": translate_feature_reason(a.top_reasons[0]["feature"]) if a.top_reasons else "",
        }
        for c in ctx_cols:
            if c != profile.timestamp_col and c in a.event.fields:
                rec[c] = str(a.event.fields[c])
        rows.append(rec)

    stream_df = pd.DataFrame(rows)

    with st.container(border=True):
        card_header(t("siem.timeline_title"), t("siem.timeline_caption"), help=TERMS["siem_timeline"])
        ctrl_c1, ctrl_c2 = st.columns([3, 1], vertical_alignment="bottom")
        with ctrl_c1:
            max_chart_events = st.segmented_control(
                t("siem.chart_max_events_label"),
                options=[50, 100, 250, 500, 1000, 0],
                default=250,
                format_func=lambda n: t("siem.chart_max_events_all") if n == 0 else str(n),
                required=True,
                help=TERMS["siem_chart_max_events"],
                key="siem_chart_max_events",
            )
        with ctrl_c2:
            log_scale = st.toggle(
                t("siem.chart_log_mse_label") if scoring_mode == "mse" else t("siem.chart_log_scale_label"),
                value=False,
                help=TERMS["siem_chart_log_scale"],
                key="siem_chart_log_scale",
            )
        chart_stream_df = (
            stream_df.tail(int(max_chart_events))
            if max_chart_events and int(max_chart_events) > 0
            else stream_df
        )
        render_siem_live_timeline(
            chart_stream_df,
            thresholds=eng.detector.tier_thresholds,
            scoring_mode=str(scoring_mode),
            adaptive_threshold=bool(adaptive_threshold),
            log_scale=bool(log_scale),
            key="siem_live_chart",
        )

    with st.container(border=True):
        feed_ctrl = card_header(t("siem.feed_title"), t("siem.feed_caption"), help=TERMS["siem_feed"])
        export_cli = "\n".join(
            [
                format_cli_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "cli",
                        "simulate",
                        "--parquet",
                        ws.events_path,
                        "--profile",
                        ds_id,
                        "--format",
                        "ecs",
                        "--output",
                        f"{ds_id}_{ent_slug}_ecs.jsonl",
                    ]
                ),
                format_cli_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "cli",
                        "simulate",
                        "--parquet",
                        ws.events_path,
                        "--profile",
                        ds_id,
                        "--format",
                        "splunk",
                        "--output",
                        f"{ds_id}_{ent_slug}_splunk_hec.jsonl",
                    ]
                ),
            ]
        )
        render_cli_tip(export_cli, note=t("cli_tip.siem_export_note"), container=feed_ctrl)
        st.dataframe(
            stream_df.iloc[::-1].head(200),
            hide_index=True,
            height=340,
            column_config={
                "event_idx": st.column_config.NumberColumn("event_idx", help=TERMS["siem_col_event_idx"]),
                "timestamp": st.column_config.TextColumn("timestamp", help=TERMS["siem_col_timestamp"]),
                "score": st.column_config.NumberColumn("score", help=TERMS["col_score"]),
                "threshold": st.column_config.NumberColumn("threshold", help=TERMS["threshold_sigma"]),
                "tier": st.column_config.TextColumn("tier", help=TERMS["rba_decision"]),
                "phase": st.column_config.TextColumn("phase", help=TERMS["siem_col_phase"]),
                "source": st.column_config.TextColumn("source", help=TERMS["siem_col_source"]),
                "scenario": st.column_config.TextColumn("scenario", help=TERMS["siem_injector"]),
                "outcome": st.column_config.TextColumn("outcome", help=TERMS["siem_col_outcome"]),
                "analyst_tag": st.column_config.TextColumn("analyst_tag", help=TERMS["siem_col_analyst_tag"]),
                "rules": st.column_config.TextColumn("rules", help=TERMS["rule_escalation"]),
                "top_reason": st.column_config.TextColumn("top_reason", help=TERMS["explainability"]),
            },
            alt="Live auto-streaming scored SIEM alerts with dynamic entity context and reasons",
        )

        fb_result: dict | None = None
        if alerts:
            fb_c1, fb_c2, fb_c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
            with fb_c1:
                fb_idx = st.selectbox(
                    t("siem.feedback_event_label"),
                    options=[a.event_index for a in reversed(alerts[-100:])],
                    help=TERMS["siem_feedback_event"],
                    key="siem_fb_idx",
                )
            with fb_c2:
                fb_tag = st.segmented_control(
                    t("siem.feedback_tag_label"),
                    options=list(ANALYST_TAGS),
                    default="false_positive",
                    required=True,
                    help=TERMS["siem_feedback_tag"],
                    key="siem_fb_tag",
                )
            with fb_c3:
                if st.button(
                    t("siem.feedback_apply_btn"),
                    type="primary",
                    help=TERMS["siem_feedback_apply"],
                    width="stretch",
                    key="siem_fb_apply",
                ):
                    fb_result = eng.tag_event(int(fb_idx), str(fb_tag))

        if fb_result is not None:
            tag_applied = fb_result["tag"]
            if tag_applied == "false_positive":
                st.success(
                    t(
                        "siem.feedback_fp_ok",
                        idx=fb_result["event_index"],
                        before=fb_result["score_before"],
                        after=fb_result["score_after"],
                        thr_before=fb_result["threshold_before"],
                        thr_after=fb_result["threshold_after"],
                    ),
                    icon=":material/check_circle:",
                )
            elif tag_applied == "false_negative":
                st.success(
                    t(
                        "siem.feedback_fn_ok",
                        idx=fb_result["event_index"],
                        before=fb_result["score_before"],
                        after=fb_result["score_after"],
                        thr_before=fb_result["threshold_before"],
                        thr_after=fb_result["threshold_after"],
                    ),
                    icon=":material/check_circle:",
                )
            else:
                st.success(
                    t(
                        "siem.feedback_default_ok",
                        idx=fb_result["event_index"],
                        after=fb_result["score_after"],
                    ),
                    icon=":material/check_circle:",
                )

        ex_c1, ex_c2 = st.columns(2)
        with ex_c1:
            st.download_button(
                t("siem.export_ecs_btn"),
                data=lambda: alerts_to_jsonl(sink.alerts, "ecs", profile=profile).encode("utf-8"),
                file_name=f"{ds_id}_{ent_slug}_ecs.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
                help=TERMS["siem_export_ecs"],
                width="stretch",
            )
        with ex_c2:
            st.download_button(
                t("siem.export_splunk_btn"),
                data=lambda: alerts_to_jsonl(sink.alerts, "splunk", profile=profile).encode("utf-8"),
                file_name=f"{ds_id}_{ent_slug}_splunk_hec.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
                help=TERMS["siem_export_splunk"],
                width="stretch",
            )


_live_siem_stream_fragment()
