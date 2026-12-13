"""SIEM Data Stream Simulation page — standalone online-learning single-user SOC console."""

from __future__ import annotations

import json
import os
from datetime import timedelta

import pandas as pd
import streamlit as st

from app.utils.artifacts import has_siem_artifacts, siem_dir_for_parquet
from app.utils.charts import render_siem_live_timeline
from app.utils.i18n import (
    format_explanation_summary_localized,
    t,
    translate_rule_text,
    translate_tier_label,
)
from app.utils.ui import card_header, render_parquet_selector
from core.siem import (
    InMemorySink,
    ParquetReplaySource,
    SIEMAlert,
    SIEMSimulationEngine,
    SyntheticAttackFactory,
    alerts_to_jsonl,
    create_siem_session,
    load_siem_meta,
    preprocess_siem_stream,
    summarize_siem_alerts,
)

# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------


def _clear_tag_keys() -> None:
    for key in [k for k in st.session_state if k.startswith("siem_analyst_tag_")]:
        st.session_state.pop(key, None)


def _clear_siem_state() -> None:
    for key in (
        "siem_engine",
        "siem_sink",
        "siem_context_key",
        "siem_running",
        "siem_selected_idx",
        "siem_last_feedback",
    ):
        st.session_state.pop(key, None)
    _clear_tag_keys()


def _ensure_engine(
    parquet_path: str,
    siem_dir: str,
    *,
    hidden_dim: int,
    lr: float,
    sigma: float,
    scoring_mode: str,
    decision_mode: str,
    enable_rule_escalation: bool,
    adaptive_threshold: bool,
    adaptive_window: int,
    threshold_clamp_min: float,
    threshold_clamp_max: float,
    fn_ttl: int,
    feedback_lr_scale: float,
    auto_soc_analyst: bool,
) -> tuple[SIEMSimulationEngine, InMemorySink]:
    meta_path = os.path.join(siem_dir, "siem_meta.json")
    meta_mtime = os.path.getmtime(meta_path) if os.path.isfile(meta_path) else 0.0
    ctx_key = (parquet_path, siem_dir, meta_mtime, hidden_dim, round(lr, 6))
    if (
        st.session_state.get("siem_context_key") != ctx_key
        or "siem_engine" not in st.session_state
        or "siem_sink" not in st.session_state
    ):
        siem_meta = load_siem_meta(siem_dir)
        engine, sink = create_siem_session(
            parquet_path,
            siem_meta,
            max_memory_events=2000,
            auto_soc_analyst=auto_soc_analyst,
            hidden_dim=hidden_dim,
            lr=lr,
            sigma=sigma,
            scoring_mode=scoring_mode,
            decision_mode=decision_mode,
            enable_rule_escalation=enable_rule_escalation,
            adaptive_threshold=adaptive_threshold,
            adaptive_window=adaptive_window,
            threshold_clamp_min=threshold_clamp_min,
            threshold_clamp_max=threshold_clamp_max,
            fn_ttl=fn_ttl,
            feedback_lr_scale=feedback_lr_scale,
        )

        st.session_state.siem_engine = engine
        st.session_state.siem_sink = sink
        st.session_state.siem_context_key = ctx_key
        st.session_state.siem_running = False
        st.session_state.siem_selected_idx = None
    else:
        engine = st.session_state.siem_engine
        sink = st.session_state.siem_sink
        engine.detector.configure(
            sigma=sigma,
            scoring_mode=scoring_mode,
            decision_mode=decision_mode,
            enable_rule_escalation=enable_rule_escalation,
            adaptive_threshold=adaptive_threshold,
            adaptive_window=adaptive_window,
            threshold_clamp_min=threshold_clamp_min,
            threshold_clamp_max=threshold_clamp_max,
            fn_ttl=fn_ttl,
            feedback_lr_scale=feedback_lr_scale,
        )
        engine.auto_soc_analyst = bool(auto_soc_analyst)
    return engine, sink


def _format_tag_short(tag: str) -> str:
    if tag == "false_positive":
        return t("siem.tag_short_fp")
    if tag == "false_negative":
        return t("siem.tag_short_fn")
    return t("siem.tag_short_default")


def _outcome_for_alert(a: SIEMAlert) -> str:
    if a.analyst_tag == "false_positive":
        return "FP"
    if a.analyst_tag == "false_negative":
        return "FN"
    ev = a.event
    has_gt = ev.ground_truth_ato is not None or ev.is_attack_ip is not None or ev.source == "injected"
    is_attack = bool(ev.ground_truth_ato) or bool(ev.is_attack_ip) or ev.source == "injected"
    if a.tier in ("ALERT", "BLOCK"):
        return "FP" if (has_gt and not is_attack) else "TP"
    if has_gt and is_attack and a.tier == "ALLOW":
        return "FN"
    return ""


def _alerts_to_dataframe(alerts: list[SIEMAlert]) -> pd.DataFrame:
    rows = []
    for a in alerts:
        ev = a.event
        summary = format_explanation_summary_localized(a.top_reasons, max_items=2)
        if a.triggered_rules:
            loc_rules = [translate_rule_text(r) for r in a.triggered_rules]
            summary = f"{summary} | {'; '.join(loc_rules)}"
        rows.append(
            {
                "event_idx": a.event_index,
                "timestamp": ev.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "phase": a.phase,
                "tier": a.tier,
                "tier_label": translate_tier_label(a.tier),
                "source": ev.source,
                "scenario": ev.attack_scenario or "-",
                "country": ev.country,
                "asn": ev.asn,
                "ip_address": ev.ip_address,
                "device": ev.device_type,
                "login_ok": ev.login_successful,
                "score": round(a.score, 6),
                "threshold": round(a.threshold, 6),
                "percentile_pct": round(a.percentile * 100.0, 1),
                "model_updated": a.model_updated,
                "analyst_tag": _format_tag_short(a.analyst_tag),
                "outcome": _outcome_for_alert(a),
                "escalated": a.escalated,
                "latency_ms": round(a.inference_ms, 2),
                "reasons": summary,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Page body — Step 1: Standalone SIEM Preprocessing & Online Model Config
# ---------------------------------------------------------------------------

st.caption(t("siem.page_caption"))

with st.container(border=True):
    sel_col, prep_col = st.columns([1.15, 2.05], vertical_alignment="bottom")
    with sel_col:
        selected_parquet = render_parquet_selector(key="siem_parquet_selector")

    siem_dir = siem_dir_for_parquet(selected_parquet)
    has_parquet = bool(selected_parquet and os.path.isfile(selected_parquet))

    with prep_col:
        p1, p2, p3, p4, p5 = st.columns([0.85, 0.95, 0.9, 0.9, 1.15], vertical_alignment="bottom")
        with p1:
            seq_len = int(
                st.number_input(
                    t("siem.seq_len_label"),
                    min_value=2,
                    max_value=50,
                    value=10,
                    step=1,
                    key="siem_seq_len",
                )
            )
        with p2:
            warmup_events = int(
                st.number_input(
                    t("siem.warmup_events_label"),
                    min_value=5,
                    max_value=500,
                    value=30,
                    step=5,
                    key="siem_warmup_events",
                )
            )
        with p3:
            hidden_dim = int(
                st.selectbox(
                    t("siem.hidden_dim_label"),
                    options=[16, 32, 64],
                    index=1,
                    key="siem_hidden_dim",
                )
            )
        with p4:
            lr = float(
                st.number_input(
                    t("siem.lr_label"),
                    min_value=0.0001,
                    max_value=0.05,
                    value=0.005,
                    step=0.001,
                    format="%.4f",
                    key="siem_lr",
                )
            )
        with p5:
            if st.button(
                t("siem.preprocess_btn"),
                icon=":material/tune:",
                type="primary",
                width="stretch",
                disabled=not has_parquet,
                key="siem_preprocess_btn",
            ):
                assert selected_parquet is not None and siem_dir is not None
                try:
                    with st.spinner(t("siem.preprocess_spinner")):
                        preprocess_siem_stream(
                            selected_parquet,
                            output_dir=siem_dir,
                            seq_len=seq_len,
                            warmup_events=warmup_events,
                        )
                    _clear_siem_state()
                    st.toast(t("siem.preprocess_ok"), icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:
                    st.error(t("siem.preprocess_err", error=str(exc)))

    ready = bool(has_parquet and has_siem_artifacts(siem_dir))
    if not ready:
        st.info(t("siem.not_ready_notice"), icon=":material/info:")
        _clear_siem_state()
        st.stop()

    assert selected_parquet is not None and siem_dir is not None

    c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.0, 0.9], vertical_alignment="bottom")
    with c1:
        scoring_mode = st.segmented_control(
            t("siem.scoring_mode_label"),
            options=["mse", "mahalanobis"],
            default="mse",
            format_func=lambda m: "MSE" if m == "mse" else "Mahalanobis",
            key="siem_scoring_mode",
            width="stretch",
        ) or "mse"
    with c2:
        decision_mode = st.segmented_control(
            t("siem.decision_mode_label"),
            options=["sigma", "percentile"],
            default="sigma",
            format_func=lambda m: "Sigma" if m == "sigma" else t("siem.percentile_opt"),
            key="siem_decision_mode",
            width="stretch",
        ) or "sigma"
    with c3:
        sigma = st.number_input(
            t("siem.sigma_label"),
            min_value=0.5,
            max_value=20.0,
            value=3.0,
            step=0.25,
            key="siem_sigma_input",
        )
    with c4:
        speed_eps = int(
            st.number_input(
                t("siem.speed_label"),
                min_value=1,
                value=2,
                step=1,
                key="siem_speed_eps",
            )
        )

    rule_col, adapt_col, soc_col, win_col = st.columns([1.05, 1.0, 1.05, 0.75], vertical_alignment="bottom")
    with rule_col:
        enable_rules = st.toggle(
            t("siem.rule_escalation_label"),
            value=True,
            key="siem_rule_escalation",
        )
    with adapt_col:
        adaptive_threshold = st.toggle(
            t("siem.adaptive_threshold_label"),
            value=True,
            key="siem_adaptive_threshold",
        )
    with soc_col:
        auto_soc_analyst = st.toggle(
            t("siem.auto_soc_label"),
            value=True,
            help=t("siem.auto_soc_help"),
            key="siem_auto_soc_analyst",
        )
    with win_col:
        adaptive_window = int(
            st.number_input(
                t("siem.adaptive_window_label"),
                min_value=10,
                max_value=2000,
                value=100,
                step=10,
                disabled=not adaptive_threshold,
                key="siem_adaptive_window",
            )
        )

    with st.expander(t("siem.guardrails_title"), expanded=False):
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            threshold_clamp_min = float(
                st.number_input(
                    t("siem.clamp_min_label"),
                    min_value=0.1,
                    max_value=1.0,
                    value=0.5,
                    step=0.1,
                    disabled=not adaptive_threshold,
                    key="siem_clamp_min",
                )
            )
        with g2:
            threshold_clamp_max = float(
                st.number_input(
                    t("siem.clamp_max_label"),
                    min_value=max(1.0, threshold_clamp_min),
                    max_value=10.0,
                    value=3.0,
                    step=0.25,
                    disabled=not adaptive_threshold,
                    key="siem_clamp_max",
                )
            )
        with g3:
            fn_ttl = int(
                st.number_input(
                    t("siem.fn_ttl_label"),
                    min_value=0,
                    max_value=200,
                    value=20,
                    step=5,
                    key="siem_fn_ttl",
                )
            )
        with g4:
            feedback_lr_scale = float(
                st.number_input(
                    t("siem.feedback_lr_scale_label"),
                    min_value=0.1,
                    max_value=2.0,
                    value=0.5,
                    step=0.1,
                    key="siem_feedback_lr_scale",
                )
            )

    engine, sink = _ensure_engine(
        selected_parquet,
        siem_dir,
        hidden_dim=hidden_dim,
        lr=lr,
        sigma=sigma,
        scoring_mode=scoring_mode,
        decision_mode=decision_mode,
        enable_rule_escalation=enable_rules,
        adaptive_threshold=adaptive_threshold,
        adaptive_window=adaptive_window,
        threshold_clamp_min=threshold_clamp_min,
        threshold_clamp_max=threshold_clamp_max,
        fn_ttl=fn_ttl,
        feedback_lr_scale=feedback_lr_scale,
        auto_soc_analyst=auto_soc_analyst,
    )

    total_replay = engine.source.total_replay_events if isinstance(engine.source, ParquetReplaySource) else 0
    st.caption(
        t(
            "siem.baseline_caption",
            user_id=getattr(engine.source, "user_id", "-"),
            warmup=engine.detector.warmup_events,
            replay=total_replay,
            seq_len=engine.detector.seq_len,
        )
    )

# ---------------------------------------------------------------------------
# Stream playback & live attack injection controls
# ---------------------------------------------------------------------------

with st.container(border=True):
    ctrl_col, inject_col = st.columns([1.15, 1.85], vertical_alignment="center")

    with ctrl_col:
        st.markdown(f"**{t('siem.playback_heading')}**")
        b1, b2, b3 = st.columns(3)
        is_running = bool(st.session_state.get("siem_running", False))
        with b1:
            if is_running:
                if st.button(
                    t("siem.pause_btn"),
                    icon=":material/pause:",
                    type="primary",
                    width="stretch",
                    key="siem_pause_btn",
                ):
                    st.session_state.siem_running = False
                    st.rerun()
            else:
                if st.button(
                    t("siem.play_btn"),
                    icon=":material/play_arrow:",
                    type="primary",
                    width="stretch",
                    disabled=engine.is_exhausted,
                    key="siem_play_btn",
                ):
                    st.session_state.siem_running = True
                    st.rerun()
        with b2:
            if st.button(
                t("siem.step_btn"),
                icon=":material/skip_next:",
                width="stretch",
                disabled=engine.is_exhausted,
                key="siem_step_btn",
            ):
                st.session_state.siem_running = False
                engine.step()
        with b3:
            if st.button(
                t("siem.reset_btn"),
                icon=":material/replay:",
                width="stretch",
                key="siem_reset_btn",
            ):
                st.session_state.siem_running = False
                sink.clear()
                engine.reset()
                st.session_state.siem_selected_idx = None
                st.session_state.pop("siem_last_feedback", None)
                _clear_tag_keys()
                st.rerun()

    with inject_col:
        st.markdown(f"**{t('siem.inject_heading')}**")
        i1, i2, i3 = st.columns(3)
        uid = getattr(engine.source, "user_id", "unknown")
        with i1:
            if st.button(
                t("siem.inject_impossible_travel"),
                icon=":material/flight_takeoff:",
                width="stretch",
                key="siem_inj_travel",
            ):
                evs = SyntheticAttackFactory.impossible_travel(
                    user_id=uid,
                    last_timestamp=engine.detector.last_timestamp,
                    home_country=engine.detector.home_country,
                )
                engine.inject(evs)
                if not st.session_state.get("siem_running", False):
                    engine.step()
        with i2:
            if st.button(
                t("siem.inject_brute_force"),
                icon=":material/gpp_maybe:",
                width="stretch",
                key="siem_inj_bf",
            ):
                evs = SyntheticAttackFactory.brute_force_burst(
                    user_id=uid,
                    last_timestamp=engine.detector.last_timestamp,
                    home_country=engine.detector.home_country,
                )
                engine.inject(evs)
                if not st.session_state.get("siem_running", False):
                    engine.step()
        with i3:
            if st.button(
                t("siem.inject_bot_ua"),
                icon=":material/smart_toy:",
                width="stretch",
                key="siem_inj_bot",
            ):
                evs = SyntheticAttackFactory.bot_legacy_ua(
                    user_id=uid,
                    last_timestamp=engine.detector.last_timestamp,
                    home_country=engine.detector.home_country,
                )
                engine.inject(evs)
                if not st.session_state.get("siem_running", False):
                    engine.step()

    custom_exp = st.expander(t("siem.custom_injector_title"), expanded=False, on_change="rerun")
    if custom_exp.open:
        with custom_exp:
            default_json = json.dumps(
                {
                    "@timestamp": (engine.detector.last_timestamp + timedelta(minutes=2)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "source": {
                        "ip": "198.51.100.77",
                        "as": {"number": 64512},
                        "geo": {"country_iso_code": "BR", "city_name": "Sao Paulo"},
                    },
                    "user_agent": {
                        "original": "curl/8.4.0",
                        "name": "curl",
                        "os": {"full": "Linux"},
                        "device": {"name": "bot"},
                    },
                    "event": {"outcome": "success"},
                },
                indent=2,
            )
            with st.form("siem_custom_event_form"):
                raw_payload = st.text_area(
                    t("siem.custom_json_label"),
                    value=default_json,
                    height=180,
                )
                submitted = st.form_submit_button(
                    t("siem.custom_inject_btn"),
                    icon=":material/send:",
                )
            if submitted:
                try:
                    parsed = json.loads(raw_payload)
                    custom_ev = SyntheticAttackFactory.from_custom_payload(
                        parsed,
                        user_id=uid,
                        default_timestamp=engine.detector.last_timestamp + timedelta(minutes=2),
                    )
                    engine.inject(custom_ev)
                    if not st.session_state.get("siem_running", False):
                        engine.step()
                    st.success(t("siem.custom_inject_ok"))
                except Exception as exc:
                    st.error(t("siem.custom_inject_err", error=str(exc)))

# ---------------------------------------------------------------------------
# Live auto-refreshing SOC Dashboard fragment
# ---------------------------------------------------------------------------

# Batch multiple events per 200ms UI tick when speed_eps > 5 so unbounded ev/s stays smooth
tick_sec = max(0.2, 1.0 / float(speed_eps))
events_per_tick = max(1, round(float(speed_eps) * tick_sec))
run_interval = tick_sec if st.session_state.get("siem_running", False) else None


@st.fragment(run_every=run_interval)
def _render_live_soc_dashboard() -> None:
    if st.session_state.get("siem_running", False):
        for _ in range(events_per_tick):
            alert = engine.step()
            if alert is None:
                st.session_state.siem_running = False
                st.rerun(scope="app")
                break

    alerts = sink.alerts
    total_replay_n = (
        engine.source.total_replay_events if isinstance(engine.source, ParquetReplaySource) else 0
    )
    remaining_n = engine.remaining_source_events or 0
    replayed_n = max(0, total_replay_n - remaining_n)

    # Progress & status bar
    if total_replay_n > 0:
        st.progress(
            min(1.0, replayed_n / total_replay_n),
            text=t(
                "siem.progress_text",
                replayed=replayed_n,
                total=total_replay_n,
                queued=engine.pending_injections,
            ),
        )

    # KPI Row
    stats = summarize_siem_alerts(alerts)
    total_proc = stats["total_processed"]
    n_high = stats["high_alerts"]
    n_mfa = stats["mfa_count"]
    avg_ms = stats["avg_inference_ms"]
    cur_phase = engine.detector.current_phase
    train_steps = engine.detector.train_steps
    last_loss = engine.detector.last_train_loss
    loss_delta = f"loss {last_loss:.4f}" if last_loss is not None else None
    cur_thr = engine.detector.tier_thresholds["ALERT"]
    thr_delta: str | None = None
    if engine.detector.adaptive_threshold and cur_phase == "MONITORING":
        delta_val = cur_thr - engine.detector.static_alert_threshold
        thr_delta = f"{delta_val:+.4f}"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(t("siem.kpi_processed"), f"{total_proc}", delta=cur_phase, delta_color="off")
    k2.metric(t("siem.kpi_train_steps"), f"{train_steps}", delta=loss_delta, delta_color="off")
    k3.metric(t("siem.kpi_alerts"), f"{n_high}")
    k4.metric(t("siem.kpi_mfa"), f"{n_mfa}")
    k5.metric(t("siem.kpi_threshold"), f"{cur_thr:.4f}", delta=thr_delta, delta_color="off")
    k6.metric(t("siem.kpi_latency"), f"{avg_ms:.2f} ms")

    if not alerts:
        st.info(t("siem.empty_stream_hint"), icon=":material/sensors:")
        return

    stream_df = _alerts_to_dataframe(alerts)

    # Live Anomaly Timeline Chart
    with st.container(border=True):
        hdr_col, win_ctrl_col, unlim_col, log_col = st.columns(
            [2.2, 0.85, 0.65, 0.65], vertical_alignment="bottom"
        )
        with hdr_col:
            card_header(
                t("siem.chart_title"),
                caption=t("siem.chart_caption", mode=engine.detector.scoring_mode.upper()),
            )
        with unlim_col:
            chart_unlimited = st.toggle(
                t("siem.chart_unlimited_label"),
                value=False,
                key="siem_chart_unlimited",
            )
        with win_ctrl_col:
            chart_window = int(
                st.number_input(
                    t("siem.chart_window_label"),
                    min_value=10,
                    value=50,
                    step=10,
                    disabled=chart_unlimited,
                    key="siem_chart_window",
                )
            )
        with log_col:
            chart_log_scale = st.toggle(
                t("siem.chart_log_scale_label"),
                value=False,
                key="siem_chart_log_scale",
            )

        plot_df = stream_df if chart_unlimited else stream_df.tail(chart_window)
        render_siem_live_timeline(
            plot_df,
            thresholds=engine.detector.tier_thresholds,
            scoring_mode=engine.detector.scoring_mode,
            adaptive_threshold=engine.detector.adaptive_threshold,
            log_scale=chart_log_scale,
            key="siem_live_timeline_chart",
        )

    # SOC Alert Feed + SIEM Payload Inspector
    feed_col, payload_col = st.columns([1.45, 1.0], vertical_alignment="top")

    with feed_col:
        with st.container(border=True):
            card_header(
                t("siem.feed_title"),
                caption=t("siem.feed_caption"),
            )
            tier_filter = st.pills(
                t("siem.tier_filter_label"),
                options=["ALLOW", "MFA", "ALERT", "BLOCK"],
                default=["ALLOW", "MFA", "ALERT", "BLOCK"],
                selection_mode="multi",
                key="siem_tier_filter",
            )
            filtered_df = stream_df[stream_df["tier"].isin(tier_filter)] if tier_filter else stream_df.iloc[0:0]
            display_df = filtered_df.iloc[::-1][
                [
                    "event_idx",
                    "timestamp",
                    "phase",
                    "tier_label",
                    "analyst_tag",
                    "source",
                    "country",
                    "asn",
                    "ip_address",
                    "score",
                    "percentile_pct",
                    "reasons",
                ]
            ]
            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch",
                height=380,
                column_config={
                    "event_idx": st.column_config.NumberColumn("#", width="small"),
                    "timestamp": st.column_config.TextColumn(t("siem.col_time")),
                    "phase": st.column_config.TextColumn(t("siem.col_phase"), width="small"),
                    "tier_label": st.column_config.TextColumn(t("siem.col_tier")),
                    "analyst_tag": st.column_config.TextColumn(t("siem.col_tag"), width="small"),
                    "source": st.column_config.TextColumn(t("siem.col_source"), width="small"),
                    "country": st.column_config.TextColumn(t("siem.col_country"), width="small"),
                    "asn": st.column_config.TextColumn("ASN", width="small"),
                    "ip_address": st.column_config.TextColumn("IP"),
                    "score": st.column_config.NumberColumn(t("siem.col_score"), format="%.5f"),
                    "percentile_pct": st.column_config.NumberColumn(t("siem.col_pct"), format="%.1f%%"),
                    "reasons": st.column_config.TextColumn(t("siem.col_reasons"), width="large"),
                },
            )

    with payload_col:
        with st.container(border=True):
            card_header(
                t("siem.payload_title"),
                caption=t("siem.payload_caption"),
            )
            siem_fmt = st.segmented_control(
                t("siem.format_label"),
                options=["ecs", "splunk"],
                default="ecs",
                format_func=lambda f: "Elasticsearch ECS" if f == "ecs" else "Splunk HEC",
                key="siem_payload_format",
                width="stretch",
            ) or "ecs"

            alerts_by_idx = {a.event_index: a for a in alerts}
            alert_indices = list(alerts_by_idx.keys())
            chosen_idx = st.selectbox(
                t("siem.inspect_event_label"),
                options=list(reversed(alert_indices)),
                index=0,
                format_func=lambda idx: (
                    f"#{idx} · {alerts_by_idx[idx].tier} · {_format_tag_short(alerts_by_idx[idx].analyst_tag)} · "
                    f"{alerts_by_idx[idx].event.country} ({alerts_by_idx[idx].event.ip_address})"
                ),
                key="siem_inspect_event_select",
            )
            inspected = alerts_by_idx[int(chosen_idx)]

            # SOC Analyst Feedback Tagging (TP/TN Default, False Positive, False Negative)
            tag_labels = {
                "default": t("siem.tag_default"),
                "false_positive": t("siem.tag_fp"),
                "false_negative": t("siem.tag_fn"),
            }
            selected_tag = st.segmented_control(
                t("siem.analyst_tag_label"),
                options=["default", "false_positive", "false_negative"],
                default=inspected.analyst_tag,
                format_func=lambda v: tag_labels[v],
                key=f"siem_analyst_tag_{int(chosen_idx)}",
                width="stretch",
            ) or "default"

            if st.button(
                t("siem.apply_tag_btn"),
                icon=":material/fact_check:",
                width="stretch",
                key=f"siem_apply_tag_{int(chosen_idx)}",
            ):
                fb_res = engine.tag_event(int(chosen_idx), selected_tag)
                st.session_state.siem_last_feedback = fb_res
                st.rerun(scope="fragment")

            last_fb = st.session_state.get("siem_last_feedback")
            if last_fb and last_fb.get("event_index") == int(chosen_idx):
                fb_tag = last_fb["tag"]
                if fb_tag == "false_positive":
                    st.success(
                        t(
                            "siem.feedback_fp_ok",
                            idx=last_fb["event_index"],
                            before=last_fb["score_before"],
                            after=last_fb["score_after"],
                            thr_before=last_fb["threshold_before"],
                            thr_after=last_fb["threshold_after"],
                        ),
                        icon=":material/check_circle:",
                    )
                elif fb_tag == "false_negative":
                    st.warning(
                        t(
                            "siem.feedback_fn_ok",
                            idx=last_fb["event_index"],
                            before=last_fb["score_before"],
                            after=last_fb["score_after"],
                            thr_before=last_fb["threshold_before"],
                            thr_after=last_fb["threshold_after"],
                        ),
                        icon=":material/gpp_bad:",
                    )
                else:
                    st.info(
                        t(
                            "siem.feedback_default_ok",
                            idx=last_fb["event_index"],
                            after=last_fb["score_after"],
                        ),
                        icon=":material/verified:",
                    )

            payload_dict = (
                inspected.to_ecs_dict() if siem_fmt == "ecs" else inspected.to_splunk_hec_dict()
            )
            st.json(payload_dict, expanded=2)

            st.download_button(
                t("siem.download_jsonl_btn", fmt="ECS" if siem_fmt == "ecs" else "Splunk HEC"),
                data=lambda: alerts_to_jsonl(alerts, siem_fmt),
                file_name=f"siem_alerts_{siem_fmt}.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
                width="stretch",
                key="siem_download_jsonl",
            )


_render_live_soc_dashboard()
