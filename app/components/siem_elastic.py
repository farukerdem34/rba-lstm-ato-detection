"""Streamlit workspace component for connecting to an existing Elasticsearch SIEM."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.utils.charts import render_siem_live_timeline
from app.utils.glossary import TERMS
from app.utils.i18n import t, translate_feature_reason, translate_rule_text
from app.utils.ui import card_header, format_cli_command, render_cli_tip
from core.presets import ecs_auth_profile
from core.sdv_engine import SYNTHESIZER_CHOICES
from core.siem import (
    ANALYST_TAGS,
    AnomalyInjectorFactory,
    LiveElasticSession,
    alerts_to_jsonl,
    load_elastic_env_file,
    provision_elasticsearch_assets,
    summarize_siem_alerts,
    test_elasticsearch_connection,
)
from core.siem.config import ApiConfig, DetectorConfig, ElasticConfig, StateConfig, WorkerConfig
from core.siem.live_session import derive_write_index, format_elasticsearch_error
from core.synthetic import available_synthetic_scenarios

_DEFAULT_ENV_CANDIDATE = "elastic/elastic-start-local/.env"
_DEFAULT_STATE_DB = "artifacts/rba_lstm_streamlit_es_state.db"


def init_elastic_state() -> None:
    """Initialize shared Elasticsearch connection session-state keys if absent."""
    default_env = _DEFAULT_ENV_CANDIDATE if Path(_DEFAULT_ENV_CANDIDATE).is_file() else ""
    defaults: dict[str, Any] = {
        "es_env_file": default_env,
        "es_url": "http://localhost:9200",
        "es_kibana_url": "http://localhost:5601",
        "es_auth_mode": "none",
        "es_username": "elastic",
        "es_password": "",
        "es_api_key": "",
        "_es_saved_username": "elastic",
        "_es_saved_password": "",
        "_es_saved_api_key": "",
        "es_verify_certs": True,
        "es_source_index": "rba-lstm-demo-auth",
        "es_alert_index": "rba-lstm-alerts",
        "es_min_tier": "ALLOW",
        "es_filter_auth_cat": True,
        "es_bucket_rollup": False,
        "es_state_db": _DEFAULT_STATE_DB,
        "es_reset_state": False,
        "es_seq_len": 10,
        "es_warmup": 30,
        "es_hidden": 32,
        "es_rnn": "lstm",
        "es_sigma": 3.0,
        "es_scoring": "mse",
        "es_adaptive": True,
        "es_rule_escalation": True,
        "es_batch_size": 200,
        "es_poll_interval": 2.0,
        "_es_siem_streaming": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _init_es_state() -> None:
    init_elastic_state()


def build_elastic_config() -> ElasticConfig:
    """Build an ``ElasticConfig`` from the shared Streamlit session state."""
    auth_mode = st.session_state.get("es_auth_mode", "none")
    raw_api_key = (
        st.session_state.get("es_api_key")
        if "es_api_key" in st.session_state
        else st.session_state.get("_es_saved_api_key", "")
    )
    raw_username = (
        st.session_state.get("es_username")
        if "es_username" in st.session_state
        else st.session_state.get("_es_saved_username", "elastic")
    )
    raw_password = (
        st.session_state.get("es_password")
        if "es_password" in st.session_state
        else st.session_state.get("_es_saved_password", "")
    )
    api_key = (raw_api_key or "").strip() or None if auth_mode == "api_key" else None
    username = ((raw_username or "elastic").strip() or "elastic") if auth_mode == "basic" else None
    password = (raw_password or None) if auth_mode == "basic" else None
    return ElasticConfig(
        url=(st.session_state.get("es_url") or "http://localhost:9200").strip().rstrip("/"),
        api_key=api_key,
        username=username,
        password=password,
        verify_certs=bool(st.session_state.get("es_verify_certs", True)),
        source_index=(st.session_state.get("es_source_index") or "rba-lstm-demo-auth").strip(),
        alert_index=(st.session_state.get("es_alert_index") or "rba-lstm-alerts").strip(),
        batch_size=int(st.session_state.get("es_batch_size", 200)),
        poll_interval_sec=float(st.session_state.get("es_poll_interval", 2.0)),
        min_alert_tier=str(st.session_state.get("es_min_tier", "ALLOW")),
    )


def _build_elastic_config() -> ElasticConfig:
    return build_elastic_config()


def _build_worker_config() -> WorkerConfig:
    elastic_cfg = _build_elastic_config()
    det_cfg = DetectorConfig(
        seq_len=int(st.session_state.get("es_seq_len", 10)),
        warmup_events=int(st.session_state.get("es_warmup", 30)),
        hidden_dim=int(st.session_state.get("es_hidden", 32)),
        num_layers=1,
        rnn_type=str(st.session_state.get("es_rnn", "lstm")),
        sigma=float(st.session_state.get("es_sigma", 3.0)),
        scoring_mode=str(st.session_state.get("es_scoring", "mse")),
        enable_rule_escalation=bool(st.session_state.get("es_rule_escalation", True)),
        adaptive_threshold=bool(st.session_state.get("es_adaptive", True)),
    )
    state_cfg = StateConfig(
        db_path=(st.session_state.get("es_state_db") or _DEFAULT_STATE_DB).strip(),
    )
    return WorkerConfig(
        elastic=elastic_cfg,
        state=state_cfg,
        detector=det_cfg,
        api=ApiConfig(enabled=False),
    )


def _close_existing_session() -> None:
    existing = st.session_state.pop("_es_siem_session", None)
    if existing is not None and hasattr(existing, "close"):
        existing.close()
    st.session_state["_es_siem_streaming"] = False


def _kibana_quick_links(kibana_url: str) -> dict[str, str]:
    base = kibana_url.strip().rstrip("/")
    return {
        "dashboard": f"{base}/app/dashboards#/view/rba-lstm-soc-overview",
        "discover": f"{base}/app/discover#/?_g=(filters:!(),refreshInterval:(pause:!t,value:0))&_a=(dataSource:(dataViewId:rba-lstm-alerts-dataview,type:dataView))",
        "rules": f"{base}/app/security/rules",
    }


def _build_worker_cli_tip(elastic_cfg: ElasticConfig) -> str:
    parts = [
        "uv",
        "run",
        "python",
        "deploy/scripts/run_demo_detection.py",
        "--es-url",
        elastic_cfg.url,
        "--source-index",
        elastic_cfg.source_index,
        "--alert-index",
        elastic_cfg.alert_index,
        "--state-db",
        (st.session_state.get("es_state_db") or _DEFAULT_STATE_DB).strip(),
        "--min-tier",
        elastic_cfg.min_alert_tier,
        "--seq-len",
        str(int(st.session_state.get("es_seq_len", 10))),
        "--warmup-events",
        str(int(st.session_state.get("es_warmup", 30))),
        "--rnn-type",
        str(st.session_state.get("es_rnn", "lstm")),
        "--scoring-mode",
        str(st.session_state.get("es_scoring", "mse")),
        "--continuous",
    ]
    if elastic_cfg.api_key:
        parts.extend(["--api-key", "<API_KEY>"])
    elif elastic_cfg.password:
        parts.extend(["--username", elastic_cfg.username or "elastic", "--password", "<PASSWORD>"])
    if not elastic_cfg.verify_certs:
        parts.append("--insecure")
    if not st.session_state.get("es_rule_escalation", True):
        parts.append("--no-rule-escalation")
    if not st.session_state.get("es_adaptive", True):
        parts.append("--no-adaptive-threshold")
    return format_cli_command(parts)


def render_elastic_siem_workspace() -> None:
    """Render the live Elasticsearch SIEM connection, polling, injection, and SOC feed UI."""
    _init_es_state()
    profile = ecs_auth_profile()

    session: LiveElasticSession | None = st.session_state.get("_es_siem_session")
    is_connected = session is not None

    # ------------------------------------------------------------------
    # 1. Connection & Cluster Setup Card
    # ------------------------------------------------------------------
    with st.container(border=True):
        if is_connected:
            if st.session_state.get("_es_siem_streaming", False):
                conn_badge = f":green-badge[:material/sensors: {t('siem.stream_live_badge')}]"
            else:
                conn_badge = f":blue-badge[:material/link: {t('siem.es_connected_badge')}]"
        else:
            conn_badge = f":orange-badge[:material/link_off: {t('siem.es_disconnected_badge')}]"

        conn_ctrl = card_header(
            t("siem.es_conn_title"),
            t("siem.es_conn_caption"),
            badge=conn_badge,
            help=TERMS["siem_es_conn"],
        )

        env_c1, env_c2 = st.columns([4, 1], vertical_alignment="bottom")
        with env_c1:
            st.text_input(
                t("siem.es_env_file_label"),
                placeholder=_DEFAULT_ENV_CANDIDATE,
                help=TERMS["siem_es_env_file"],
                key="es_env_file",
            )
        with env_c2:
            if st.button(
                t("siem.es_load_env_btn"),
                icon=":material/upload_file:",
                width="stretch",
                key="es_btn_load_env",
            ):
                env_path = (st.session_state.get("es_env_file") or "").strip()
                if not env_path:
                    st.warning(t("siem.es_env_path_missing"))
                else:
                    try:
                        loaded = load_elastic_env_file(env_path)
                        st.session_state["es_url"] = loaded["url"]
                        st.session_state["es_kibana_url"] = loaded["kibana_url"]
                        st.session_state["es_verify_certs"] = bool(loaded["verify_certs"])
                        st.session_state["es_source_index"] = loaded["source_index"]
                        st.session_state["es_alert_index"] = loaded["alert_index"]
                        if loaded.get("api_key"):
                            st.session_state["es_api_key"] = loaded["api_key"]
                            st.session_state["_es_saved_api_key"] = loaded["api_key"]
                        if loaded.get("password"):
                            uname = loaded.get("username") or "elastic"
                            st.session_state["es_username"] = uname
                            st.session_state["es_password"] = loaded["password"]
                            st.session_state["_es_saved_username"] = uname
                            st.session_state["_es_saved_password"] = loaded["password"]
                        if loaded.get("api_key"):
                            st.session_state["es_auth_mode"] = "api_key"
                        elif loaded.get("password"):
                            st.session_state["es_auth_mode"] = "basic"
                        else:
                            st.session_state["es_auth_mode"] = "none"
                        st.success(t("siem.es_env_loaded_ok", path=env_path), icon=":material/check_circle:")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc), title=t("siem.es_env_err_title"))

        u1, u2, u3 = st.columns([2, 2, 1.4])
        with u1:
            st.text_input("Elasticsearch URL", key="es_url", help=TERMS["siem_es_url"])
        with u2:
            st.text_input("Kibana URL", key="es_kibana_url", help=TERMS["siem_es_kibana_url"])
        with u3:
            st.segmented_control(
                t("siem.es_auth_mode_label"),
                options=["none", "basic", "api_key"],
                format_func=lambda m: {
                    "none": t("siem.es_auth_none"),
                    "basic": "Basic Auth",
                    "api_key": "API Key",
                }[m],
                required=True,
                key="es_auth_mode",
            )

        auth_mode = st.session_state.get("es_auth_mode", "none")
        if auth_mode == "basic":
            if "es_username" not in st.session_state:
                st.session_state["es_username"] = st.session_state.get("_es_saved_username", "elastic")
            if "es_password" not in st.session_state:
                st.session_state["es_password"] = st.session_state.get("_es_saved_password", "")
            ac1, ac2 = st.columns(2)
            with ac1:
                st.text_input("Username", key="es_username")
            with ac2:
                st.text_input("Password", type="password", key="es_password")
            st.session_state["_es_saved_username"] = st.session_state.get("es_username", "elastic")
            st.session_state["_es_saved_password"] = st.session_state.get("es_password", "")
        elif auth_mode == "api_key":
            if "es_api_key" not in st.session_state:
                st.session_state["es_api_key"] = st.session_state.get("_es_saved_api_key", "")
            st.text_input("API Key", type="password", key="es_api_key")
            st.session_state["_es_saved_api_key"] = st.session_state.get("es_api_key", "")

        idx1, idx2, idx3 = st.columns([2, 2, 1])
        with idx1:
            st.text_input(t("siem.es_source_index_label"), key="es_source_index", help=TERMS["siem_es_source_index"])
        with idx2:
            st.text_input(t("siem.es_alert_index_label"), key="es_alert_index", help=TERMS["siem_es_alert_index"])
        with idx3:
            st.selectbox(
                t("siem.es_min_tier_label"),
                options=["ALLOW", "MFA", "ALERT", "BLOCK"],
                key="es_min_tier",
            )

        opt1, opt2, opt3, opt4 = st.columns(4)
        with opt1:
            st.toggle(t("siem.es_verify_certs_label"), key="es_verify_certs")
        with opt2:
            st.toggle(t("siem.es_filter_auth_label"), key="es_filter_auth_cat")
        with opt3:
            st.toggle(t("siem.es_bucket_rollup_label"), key="es_bucket_rollup")
        with opt4:
            st.toggle(t("siem.es_reset_state_label"), key="es_reset_state")

        st.text_input(t("siem.es_state_db_label"), key="es_state_db", help=TERMS["siem_es_state_db"])

        elastic_cfg = _build_elastic_config()
        render_cli_tip(
            _build_worker_cli_tip(elastic_cfg),
            note=t("cli_tip.siem_es_worker_note"),
            container=conn_ctrl,
        )

        act1, act2 = st.columns(2)
        with act1:
            if st.button(
                t("siem.es_test_conn_btn"),
                icon=":material/network_check:",
                width="stretch",
                key="es_btn_test_conn",
            ):
                try:
                    with st.spinner(t("siem.es_testing_spinner")):
                        info = test_elasticsearch_connection(elastic_cfg)
                    src_label = (
                        f"{info['source_doc_count']}"
                        if info["source_index_exists"]
                        else t("siem.es_index_missing")
                    )
                    alert_label = (
                        f"{info['alert_doc_count']}"
                        if info["alert_index_exists"]
                        else t("siem.es_index_missing")
                    )
                    st.success(
                        t(
                            "siem.es_test_conn_ok",
                            cluster=info["cluster_name"],
                            version=info["version"],
                            status=info["status"],
                            nodes=info["number_of_nodes"],
                            source_index=elastic_cfg.source_index,
                            source_count=src_label,
                            alert_index=elastic_cfg.alert_index,
                            alert_count=alert_label,
                        ),
                        icon=":material/check_circle:",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(format_elasticsearch_error(exc), title=t("siem.es_test_conn_err"))
        with act2:
            if st.button(
                t("siem.es_provision_btn"),
                icon=":material/settings_suggest:",
                width="stretch",
                key="es_btn_provision",
            ):
                try:
                    with st.spinner(t("siem.es_provisioning_spinner")):
                        prov = provision_elasticsearch_assets(elastic_cfg)
                    st.success(
                        t(
                            "siem.es_provision_ok",
                            policy=prov["ilm_policy"],
                            template=prov["index_template"],
                        ),
                        icon=":material/check_circle:",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(format_elasticsearch_error(exc), title=t("siem.es_provision_err"))

    # ------------------------------------------------------------------
    # 2. Online Detector & Live Polling Controls
    # ------------------------------------------------------------------
    with st.container(border=True):
        card_header(
            t("siem.config_title"),
            t("siem.es_detector_caption"),
            help=TERMS["siem_config"],
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            seq_len = st.number_input("seq_len", min_value=2, max_value=30, key="es_seq_len", help=TERMS["seq_len"])
            warmup_events = st.number_input(
                "Warmup events", min_value=5, max_value=200, key="es_warmup", help=TERMS["siem_warmup"]
            )
        with c2:
            hidden_dim = st.selectbox("Hidden dim", options=[16, 32, 64], key="es_hidden", help=TERMS["hidden_dim"])
            rnn_type = st.segmented_control(
                "Backbone", options=["lstm", "gru"], required=True, key="es_rnn", help=TERMS["rnn_type"]
            )
        with c3:
            sigma = st.slider(
                "Sigma", min_value=1.0, max_value=10.0, step=0.25, key="es_sigma", help=TERMS["threshold_sigma"]
            )
            scoring_mode = st.segmented_control(
                "Scoring",
                options=["mse", "mahalanobis"],
                required=True,
                key="es_scoring",
                help=TERMS["scoring_mode"],
            )
        with c4:
            batch_size = st.select_slider(
                t("siem.es_batch_size_label"),
                options=[50, 100, 200, 500, 1000],
                key="es_batch_size",
            )
            poll_interval = st.select_slider(
                t("siem.speed_interval_label"),
                options=[0.5, 1.0, 2.0, 5.0, 10.0],
                format_func=lambda s: f"{s}s",
                key="es_poll_interval",
                help=TERMS["siem_tick_interval"],
            )

        t1, t2 = st.columns(2)
        with t1:
            adaptive_threshold = st.toggle(
                "Adaptive threshold", key="es_adaptive", help=TERMS["siem_adaptive_threshold"]
            )
        with t2:
            enable_rule_escalation = st.toggle(
                t("studio.rule_escalation_label"), key="es_rule_escalation", help=TERMS["rule_escalation"]
            )

        _ = (seq_len, warmup_events, hidden_dim, rnn_type, batch_size)

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            connect_clicked = st.button(
                t("siem.es_connect_start_btn"),
                type="primary",
                icon=":material/play_circle:",
                width="stretch",
                key="es_btn_connect",
            )
        if connect_clicked:
            try:
                _close_existing_session()
                worker_cfg = _build_worker_config()
                with st.spinner(t("siem.es_connecting_spinner")):
                    new_session = LiveElasticSession(
                        worker_cfg,
                        max_memory_events=5000,
                        reset_state=bool(st.session_state.get("es_reset_state", False)),
                        ensure_template=True,
                        filter_auth_category=bool(st.session_state.get("es_filter_auth_cat", True)),
                        enable_bucket_rollup=bool(st.session_state.get("es_bucket_rollup", False)),
                        profile=profile,
                    )
                st.session_state["_es_siem_session"] = new_session
                st.session_state["_es_siem_streaming"] = True
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(format_elasticsearch_error(exc), title=t("siem.es_connect_err_title"))

        session = st.session_state.get("_es_siem_session")
        is_connected = session is not None
        is_streaming = is_connected and bool(st.session_state.get("_es_siem_streaming", False))

        with b2:
            if is_streaming:
                if st.button(t("siem.pause_btn"), icon=":material/pause:", width="stretch", key="es_btn_pause"):
                    st.session_state["_es_siem_streaming"] = False
                    st.rerun()
            else:
                if st.button(
                    t("siem.resume_btn"),
                    icon=":material/play_arrow:",
                    width="stretch",
                    disabled=not is_connected,
                    key="es_btn_resume",
                ):
                    st.session_state["_es_siem_streaming"] = True
                    st.rerun()
        with b3:
            if st.button(
                t("siem.es_poll_once_btn"),
                icon=":material/sync:",
                width="stretch",
                disabled=(not is_connected) or is_streaming,
                key="es_btn_poll_once",
            ):
                assert session is not None
                res = session.poll_once()
                if "error" in res:
                    st.warning(res["error"])
                else:
                    st.toast(
                        t(
                            "siem.es_poll_toast",
                            processed=res["processed"],
                            emitted=res["emitted"],
                            dups=res["duplicates_skipped"],
                        )
                    )
                st.rerun()
        with b4:
            if st.button(
                t("siem.es_disconnect_btn"),
                icon=":material/link_off:",
                width="stretch",
                disabled=not is_connected,
                key="es_btn_disconnect",
            ):
                _close_existing_session()
                st.rerun()

    if not is_connected or session is None:
        st.info(t("siem.es_connect_first_info"), icon=":material/info:")
        return

    session.update_detector_config(
        sigma=float(sigma),
        scoring_mode=str(scoring_mode),
        enable_rule_escalation=bool(enable_rule_escalation),
        adaptive_threshold=bool(adaptive_threshold),
    )

    # ------------------------------------------------------------------
    # 3. Live Event / Attack Injection into Elasticsearch Source Index
    # ------------------------------------------------------------------
    with st.container(border=True):
        card_header(
            t("siem.es_inject_title"),
            t("siem.es_inject_caption"),
            help=TERMS["siem_es_inject"],
        )
        default_target = derive_write_index(session.config.elastic.source_index)
        active_uids = session.active_users()
        default_uid = active_uids[0] if active_uids else "demo_user_00"

        avail_synth_scens = available_synthetic_scenarios(profile)
        ic1, ic2 = st.columns(2)
        with ic1:
            target_index = st.text_input(
                t("siem.es_target_index_label"),
                value=default_target,
                key="es_inject_target_index",
            )
        with ic2:
            inject_user_id = st.text_input(
                t("siem.es_target_user_label"),
                value=default_uid,
                key="es_inject_user_id",
            )

        sc1, sc2, sc3, sc4 = st.columns([1.1, 1.4, 1.2, 0.9])
        with sc1:
            synth_num = st.number_input(
                t("explorer.synth_num_events_label"),
                min_value=30,
                max_value=5000,
                value=60,
                key="es_synth_num_events",
                help=TERMS["synth_num_events"],
            )
        with sc2:
            synth_scen = st.selectbox(
                t("explorer.synth_scenario_label"),
                options=avail_synth_scens,
                key="es_synth_scenario",
                help=TERMS["ato_scenario"],
            )
        with sc3:
            synth_model = st.selectbox(
                t("explorer.synth_model_label"),
                options=list(SYNTHESIZER_CHOICES),
                key="es_synth_model",
                help=TERMS["sdv_synthesizer"],
            )
        with sc4:
            synth_seed = st.number_input(
                "Seed",
                min_value=0,
                max_value=99999,
                value=42,
                key="es_synth_seed",
                help=TERMS["seed"],
            )

        opt_c1, opt_c2, opt_c3 = st.columns([1, 1.2, 1.8], vertical_alignment="bottom")
        with opt_c1:
            synth_epochs = st.number_input(
                "SDV epochs",
                min_value=10,
                max_value=200,
                value=30,
                disabled=(str(synth_model) == "heuristic"),
                key="es_synth_epochs",
                help=TERMS["sdv_epochs"],
            )
        with opt_c2:
            synth_align = st.toggle(
                t("siem.es_align_now_label"),
                value=True,
                key="es_synth_align_now",
            )
        with opt_c3:
            if st.button(
                t("siem.es_seed_synth_btn"),
                type="primary",
                icon=":material/science:",
                width="stretch",
                key="es_btn_seed_synth",
            ):
                try:
                    resolved_target = target_index.strip() or default_target
                    uid = (inject_user_id or "demo_user_00").strip()
                    with st.spinner(t("siem.es_seeding_synth_spinner", model=synth_model)):
                        res = session.seed_synthetic_entity_to_source(
                            user_id=uid,
                            num_events=int(synth_num),
                            scenario=str(synth_scen),
                            synthesizer=str(synth_model),
                            seed=int(synth_seed),
                            sdv_epochs=int(synth_epochs),
                            evaluate_sdv=(str(synth_model) != "heuristic"),
                            align_to_now=bool(synth_align),
                            target_index=resolved_target,
                        )
                    st.toast(
                        t(
                            "siem.es_seeded_synth_toast",
                            count=res["indexed"],
                            user_id=res["user_id"],
                            model=res["synthesizer"],
                            scenario=res["scenario"],
                            index=res["index"],
                        )
                    )
                    sdv_rep = res.get("sdv_report")
                    if sdv_rep and "overall_quality_pct" in sdv_rep:
                        st.caption(
                            f"SDV Quality: {sdv_rep['overall_quality_pct']:.1f}% · "
                            f"Diagnostic: {sdv_rep['diagnostic_pct']:.1f}%"
                        )
                    if not is_streaming:
                        session.poll_once()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(format_elasticsearch_error(exc))

        avail_scenarios = AnomalyInjectorFactory.available_scenarios(profile)
        with st.container(horizontal=True):
            for scen in avail_scenarios:
                scen_help_key = f"siem_scen_{scen}"
                scen_help = TERMS[scen_help_key] if scen_help_key in TERMS else TERMS["siem_es_inject"]
                if st.button(
                    scen.replace("_", " ").capitalize(),
                    icon=":material/bolt:",
                    help=scen_help,
                    key=f"es_inj_{scen}",
                ):
                    try:
                        uid = (inject_user_id or "demo_user_00").strip()
                        det = session.worker.manager.get_detector(uid)
                        last_ts = det.last_timestamp if det is not None else datetime.now(UTC)
                        if last_ts is None:
                            last_ts = datetime.now(UTC)
                        baseline = det.last_baseline_fields if det is not None else None
                        injected = AnomalyInjectorFactory.generate(
                            scen,
                            profile=profile,
                            entity_id=uid,
                            last_timestamp=last_ts,
                            baseline_fields=baseline,
                        )
                        n = session.inject_events_to_source(
                            injected,
                            target_index=target_index.strip() or None,
                        )
                        st.toast(
                            t(
                                "siem.es_injected_toast",
                                count=n,
                                scenario=scen,
                                index=target_index.strip() or default_target,
                            )
                        )
                        if not is_streaming:
                            session.poll_once()
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

    # ------------------------------------------------------------------
    # 4. Live Polling Fragment
    # ------------------------------------------------------------------
    run_every = float(poll_interval) if is_streaming else None

    @st.fragment(run_every=run_every)
    def _live_elastic_fragment() -> None:
        sess: LiveElasticSession | None = st.session_state.get("_es_siem_session")
        if sess is None:
            return

        if st.session_state.get("_es_siem_streaming", False):
            sess.poll_once()

        snap = sess.status_snapshot()
        if snap.get("last_error"):
            st.warning(t("siem.es_poll_error_banner", error=snap["last_error"]), icon=":material/warning:")

        all_alerts = sess.mem_sink.alerts
        stats = summarize_siem_alerts(all_alerts)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            t("siem.es_metric_active_users"),
            str(snap["active_users"]),
            help=TERMS["siem_es_metric_active_users"],
            border=True,
            height="stretch",
        )
        k2.metric(
            t("siem.metric_processed"),
            str(snap["events_processed"]),
            delta=f"{snap['duplicates_skipped']} dup" if snap["duplicates_skipped"] else None,
            delta_color="off",
            help=TERMS["siem_metric_processed"],
            border=True,
            height="stretch",
        )
        failed = snap["failed_docs"]
        k3.metric(
            t("siem.es_metric_indexed"),
            str(snap["indexed_docs"]),
            delta=f"{failed} failed" if failed else None,
            delta_color="inverse" if failed else "off",
            help=TERMS["siem_es_metric_indexed"],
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
        last_poll_str = snap["last_poll_at"] or "-"
        st.markdown(
            f":green-badge[ALLOW: {tc.get('ALLOW', 0)}] "
            f":blue-badge[MFA: {tc.get('MFA', 0)}] "
            f":orange-badge[ALERT: {tc.get('ALERT', 0)}] "
            f":red-badge[BLOCK: {tc.get('BLOCK', 0)}] "
            f":gray-badge[{t('studio.rba_rule_escalated_badge', count=stats['escalated_count'])}] "
            f"· `{t('siem.es_last_poll_label')}: {last_poll_str}`"
        )

        kibana_url = (st.session_state.get("es_kibana_url") or "").strip()
        if kibana_url:
            links = _kibana_quick_links(kibana_url)
            lc1, lc2, lc3 = st.columns(3)
            lc1.link_button("Kibana Dashboard", links["dashboard"], icon=":material/dashboard:", width="stretch")
            lc2.link_button("Kibana Discover", links["discover"], icon=":material/search:", width="stretch")
            lc3.link_button("Detection Rules", links["rules"], icon=":material/security:", width="stretch")

        if not all_alerts:
            st.info(t("siem.es_waiting_events_info"), icon=":material/hourglass_empty:")
            return

        users = sorted({str(a.event.entity_id) for a in all_alerts})
        all_label = t("siem.es_all_users_option")
        user_filter = st.selectbox(
            t("siem.es_user_filter_label"),
            options=[all_label, *users],
            key="es_user_filter",
        )
        filtered_alerts = (
            all_alerts if user_filter == all_label else [a for a in all_alerts if str(a.event.entity_id) == user_filter]
        )

        display_limit = int(st.session_state.get("es_chart_max_events", 250) or 0)
        visible_alerts = filtered_alerts[-max(200, display_limit) :] if display_limit > 0 else filtered_alerts

        rows: list[dict[str, Any]] = []
        for seq_idx, a in enumerate(visible_alerts):
            rows.append(
                {
                    "seq_idx": seq_idx,
                    "user_id": str(a.event.entity_id),
                    "event_idx": a.event_index,
                    "timestamp": a.event.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "score": round(a.score, 5),
                    "threshold": round(a.threshold, 5),
                    "tier": a.tier,
                    "phase": a.phase,
                    "source": a.event.source,
                    "analyst_tag": a.analyst_tag,
                    "rules": ", ".join(translate_rule_text(r) for r in a.triggered_rules),
                    "top_reason": translate_feature_reason(a.top_reasons[0]["feature"]) if a.top_reasons else "",
                    "source.ip": str(a.event.fields.get("source.ip", "")),
                    "source.geo.country_iso_code": str(a.event.fields.get("source.geo.country_iso_code", "")),
                }
            )
        stream_df = pd.DataFrame(rows)

        # Pick detector thresholds for chart reference lines
        thr_user = user_filter if user_filter != all_label else str(filtered_alerts[-1].event.entity_id)
        thr_det = sess.worker.manager.get_detector(thr_user)
        thresholds = thr_det.tier_thresholds if thr_det is not None else {}

        with st.container(border=True):
            card_header(t("siem.timeline_title"), t("siem.es_timeline_caption"), help=TERMS["siem_timeline"])
            ctrl_c1, ctrl_c2 = st.columns([3, 1], vertical_alignment="bottom")
            with ctrl_c1:
                max_chart_events = st.segmented_control(
                    t("siem.chart_max_events_label"),
                    options=[50, 100, 250, 500, 1000, 0],
                    default=250,
                    format_func=lambda n: t("siem.chart_max_events_all") if n == 0 else str(n),
                    required=True,
                    help=TERMS["siem_chart_max_events"],
                    key="es_chart_max_events",
                )
            with ctrl_c2:
                log_scale = st.toggle(
                    t("siem.chart_log_mse_label") if scoring_mode == "mse" else t("siem.chart_log_scale_label"),
                    value=False,
                    help=TERMS["siem_chart_log_scale"],
                    key="es_chart_log_scale",
                )
            chart_df = (
                stream_df.tail(int(max_chart_events)).copy()
                if max_chart_events and int(max_chart_events) > 0
                else stream_df.copy()
            )
            if user_filter == all_label:
                # Use monotonic stream index so multi-user event_idx values never collide on the X axis
                chart_df["event_idx"] = chart_df["seq_idx"]
            render_siem_live_timeline(
                chart_df,
                thresholds=thresholds,
                scoring_mode=str(scoring_mode),
                adaptive_threshold=bool(adaptive_threshold),
                log_scale=bool(log_scale),
                key="es_siem_live_chart",
            )

        with st.container(border=True):
            card_header(t("siem.feed_title"), t("siem.es_feed_caption"), help=TERMS["siem_feed"])
            display_cols = [
                "user_id",
                "event_idx",
                "timestamp",
                "score",
                "threshold",
                "tier",
                "phase",
                "source.ip",
                "source.geo.country_iso_code",
                "analyst_tag",
                "rules",
                "top_reason",
            ]
            st.dataframe(
                stream_df[display_cols].iloc[::-1].head(200),
                hide_index=True,
                height=340,
                alt="Live Elasticsearch scored SIEM alerts with per-user context and reasons",
            )

            recent_alerts = list(reversed(filtered_alerts[-100:]))
            fb_options = [(str(a.event.entity_id), int(a.event_index)) for a in recent_alerts]
            fb_result: dict[str, Any] | None = None
            fb_c1, fb_c2, fb_c3 = st.columns([2.2, 2, 1], vertical_alignment="bottom")
            with fb_c1:
                fb_choice = st.selectbox(
                    t("siem.es_feedback_target_label"),
                    options=fb_options,
                    format_func=lambda pair: f"{pair[0]} · #{pair[1]}",
                    help=TERMS["siem_feedback_event"],
                    key="es_fb_target",
                )
            with fb_c2:
                fb_tag = st.segmented_control(
                    t("siem.feedback_tag_label"),
                    options=list(ANALYST_TAGS),
                    default="false_positive",
                    required=True,
                    help=TERMS["siem_feedback_tag"],
                    key="es_fb_tag",
                )
            with fb_c3:
                if st.button(
                    t("siem.feedback_apply_btn"),
                    type="primary",
                    help=TERMS["siem_feedback_apply"],
                    width="stretch",
                    key="es_fb_apply",
                ):
                    try:
                        fb_result = sess.submit_feedback(fb_choice[0], fb_choice[1], str(fb_tag))
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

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
                    data=lambda: alerts_to_jsonl(filtered_alerts, "ecs", profile=profile).encode("utf-8"),
                    file_name="elasticsearch_rba_lstm_ecs.jsonl",
                    mime="application/x-ndjson",
                    icon=":material/download:",
                    help=TERMS["siem_export_ecs"],
                    width="stretch",
                )
            with ex_c2:
                st.download_button(
                    t("siem.export_splunk_btn"),
                    data=lambda: alerts_to_jsonl(filtered_alerts, "splunk", profile=profile).encode("utf-8"),
                    file_name="elasticsearch_rba_lstm_splunk_hec.jsonl",
                    mime="application/x-ndjson",
                    icon=":material/download:",
                    help=TERMS["siem_export_splunk"],
                    width="stretch",
                )

    _live_elastic_fragment()
