"""Real-Time SIEM Simulation: profile-driven prequential online learning, live injection, and SOC feedback."""

from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from app.utils.artifacts import get_pipeline_manager
from app.utils.charts import render_siem_live_timeline
from app.utils.i18n import get_lang, t, translate_feature_reason, translate_rule_text
from app.utils.ui import card_header, render_workspace_selector
from core.siem import (
    ANALYST_TAGS,
    AnomalyInjectorFactory,
    alerts_to_jsonl,
    summarize_siem_alerts,
)

root = st.session_state.artifacts_root
mgr = get_pipeline_manager(root)

st.caption(t("siem.page_caption"))

with st.container(border=True):
    card_header(t("siem.workspace_title"), t("siem.workspace_caption"))
    ds_id, ent_slug, profile, ws = render_workspace_selector("siem")

if not ds_id or not ent_slug or profile is None or ws is None or not os.path.isfile(ws.events_path):
    st.info(t("siem.no_entity_info"), icon=":material/info:")
    st.stop()

session_sig = f"{ds_id}:{ent_slug}:{profile.schema_hash()}"
if st.session_state.get("_siem_sig") != session_sig:
    st.session_state["_siem_sig"] = session_sig
    st.session_state.pop("_siem_engine", None)
    st.session_state.pop("_siem_sink", None)
    st.session_state.pop("_siem_running", None)

# ------------------------------------------------------------------
# Stream & Online Detector Configuration
# ------------------------------------------------------------------
with st.container(border=True):
    card_header(t("siem.config_title"), t("siem.config_caption"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        seq_len = st.number_input("seq_len", min_value=3, max_value=30, value=8, key="siem_seq_len")
        warmup_events = st.number_input("Warmup events", min_value=10, max_value=150, value=30, key="siem_warmup")
    with c2:
        hidden_dim = st.selectbox("Hidden dim", options=[16, 32, 64], index=1, key="siem_hidden")
        rnn_type = st.segmented_control("Backbone", options=["lstm", "gru"], default="lstm", required=True, key="siem_rnn")
    with c3:
        sigma = st.slider("Sigma", min_value=1.0, max_value=10.0, value=3.0, step=0.25, key="siem_sigma")
        scoring_mode = st.segmented_control(
            "Scoring",
            options=["mse", "mahalanobis"],
            default="mse",
            required=True,
            key="siem_scoring",
        )
    with c4:
        adaptive_threshold = st.toggle("Adaptive threshold", value=True, key="siem_adaptive")
        auto_soc = st.toggle("Auto SOC feedback", value=False, key="siem_auto_soc")

    btn_c1, btn_c2, btn_c3, btn_c4 = st.columns(4)
    with btn_c1:
        init_clicked = st.button(
            t("siem.init_btn"),
            type="primary",
            icon=":material/play_circle:",
            width="stretch",
            key="siem_btn_init",
        )
    if init_clicked or "_siem_engine" not in st.session_state:
        engine, mem_sink, _ = mgr.create_stream_session(
            ds_id,
            ent_slug,
            seq_len=int(seq_len),
            warmup_events=int(warmup_events),
            hidden_dim=int(hidden_dim),
            num_layers=1,
            rnn_type=str(rnn_type),
            sigma=float(sigma),
            scoring_mode=str(scoring_mode),
            adaptive_threshold=bool(adaptive_threshold),
            auto_soc_analyst=bool(auto_soc),
            lang=get_lang(),
        )
        st.session_state["_siem_engine"] = engine
        st.session_state["_siem_sink"] = mem_sink
        st.session_state["_siem_running"] = False

    engine = st.session_state["_siem_engine"]
    mem_sink = st.session_state["_siem_sink"]
    engine.detector.configure(
        sigma=float(sigma),
        scoring_mode=str(scoring_mode),
        adaptive_threshold=bool(adaptive_threshold),
    )
    engine.auto_soc_analyst = bool(auto_soc)

    with btn_c2:
        if st.button(t("siem.step_1_btn"), icon=":material/skip_next:", width="stretch", key="siem_step_1"):
            engine.step()
    with btn_c3:
        if st.button(t("siem.step_25_btn"), icon=":material/fast_forward:", width="stretch", key="siem_step_25"):
            for _ in range(25):
                if engine.is_exhausted:
                    break
                engine.step()
    with btn_c4:
        if st.button(t("siem.reset_btn"), icon=":material/restart_alt:", width="stretch", key="siem_reset"):
            engine.reset()
            mem_sink.clear()

# ------------------------------------------------------------------
# Profile-Aware & Generic Live Anomaly Injector
# ------------------------------------------------------------------
with st.container(border=True):
    card_header(t("siem.inject_title"), t("siem.inject_caption"))
    avail_scenarios = AnomalyInjectorFactory.available_scenarios(profile)
    with st.container(horizontal=True):
        for scen in avail_scenarios:
            if st.button(
                scen.replace("_", " ").capitalize(),
                icon=":material/bolt:",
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
                st.toast(f"Injected & scored {len(injected)} event(s) ({scen})")

    with st.expander(t("siem.custom_json_title"), on_change="rerun"):
        sample_payload = {
            c.name: (engine.detector.last_baseline_fields or {}).get(c.name, 0 if c.dtype == "numeric" else "custom_val")
            for c in profile.feature_columns()[:6]
        }
        raw_json = st.text_area(
            t("siem.custom_json_label"),
            value=json.dumps(sample_payload, indent=2, default=str),
            height=140,
            key="siem_custom_payload",
        )
        if st.button(t("siem.inject_custom_btn"), icon=":material/send:", key="siem_inject_custom"):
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
            except Exception as exc:
                st.error(str(exc))

# ------------------------------------------------------------------
# Live Metrics, ECharts Timeline, SOC Feedback & SIEM Export
# ------------------------------------------------------------------
alerts = mem_sink.alerts
stats = summarize_siem_alerts(alerts)

k1, k2, k3, k4 = st.columns(4)
k1.metric(t("siem.metric_processed"), str(stats["total_processed"]), delta=engine.detector.current_phase, delta_color="off", border=True, height="stretch")
k2.metric(t("siem.metric_high_alerts"), str(stats["high_alerts"]), border=True, height="stretch")
k3.metric(t("siem.metric_train_steps"), str(engine.detector.train_steps), border=True, height="stretch")
k4.metric(t("siem.metric_latency"), f"{stats['avg_inference_ms']:.2f} ms", border=True, height="stretch")

if alerts:
    rows = []
    ctx_cols = profile.effective_context_cols()
    for a in alerts:
        is_gt = bool(a.event.ground_truth_anomaly) or a.event.source == "injected"
        outcome = "TN"
        if is_gt and a.tier in ("ALERT", "BLOCK", "MFA"):
            outcome = "TP"
        elif is_gt and a.tier == "ALLOW":
            outcome = "FN"
        elif (not is_gt) and a.tier in ("ALERT", "BLOCK"):
            outcome = "FP"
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
        card_header(t("siem.timeline_title"), t("siem.timeline_caption"))
        render_siem_live_timeline(
            stream_df,
            thresholds=engine.detector.tier_thresholds,
            scoring_mode=str(scoring_mode),
            adaptive_threshold=bool(adaptive_threshold),
            key="siem_live_chart",
        )

    with st.container(border=True):
        card_header(t("siem.feed_title"), t("siem.feed_caption"))
        st.dataframe(
            stream_df.iloc[::-1].head(200),
            hide_index=True,
            height=340,
            alt="Scored real-time stream alerts with dynamic entity context and reasons",
        )

        # SOC feedback controls
        fb_c1, fb_c2, fb_c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        with fb_c1:
            fb_idx = st.selectbox(
                t("siem.feedback_event_label"),
                options=[a.event_index for a in reversed(alerts[-100:])],
                key="siem_fb_idx",
            )
        with fb_c2:
            fb_tag = st.segmented_control(
                t("siem.feedback_tag_label"),
                options=list(ANALYST_TAGS),
                default="false_positive",
                required=True,
                key="siem_fb_tag",
            )
        with fb_c3:
            if st.button(t("siem.feedback_apply_btn"), type="primary", width="stretch", key="siem_fb_apply"):
                res = engine.tag_event(int(fb_idx), str(fb_tag))
                st.success(f"Event #{res['event_index']} -> {res['action']}")
                st.rerun()

        # SIEM JSONL Exports
        ex_c1, ex_c2 = st.columns(2)
        with ex_c1:
            st.download_button(
                t("siem.export_ecs_btn"),
                data=alerts_to_jsonl(alerts, "ecs", profile=profile).encode("utf-8"),
                file_name=f"{ds_id}_{ent_slug}_ecs.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
                width="stretch",
            )
        with ex_c2:
            st.download_button(
                t("siem.export_splunk_btn"),
                data=alerts_to_jsonl(alerts, "splunk", profile=profile).encode("utf-8"),
                file_name=f"{ds_id}_{ent_slug}_splunk_hec.jsonl",
                mime="application/x-ndjson",
                icon=":material/download:",
                width="stretch",
            )
else:
    st.info(t("siem.empty_stream_info"), icon=":material/info:")
