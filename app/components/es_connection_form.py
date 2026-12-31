"""Shared Elasticsearch connection & `.env` loader form component for Streamlit pages."""

from __future__ import annotations

import streamlit as st

from app.utils.glossary import TERMS
from app.utils.i18n import t
from core.siem import load_elastic_env_file, test_elasticsearch_connection
from core.siem.config import ElasticConfig
from core.siem.live_session import format_elasticsearch_error

DEFAULT_ENV_CANDIDATE = "elastic/elastic-start-local/.env"


def render_es_env_loader(*, key_prefix: str) -> None:
    """Render the `.env` file path input and Load button updating shared ES session state."""
    env_c1, env_c2 = st.columns([4, 1], vertical_alignment="bottom")
    with env_c1:
        st.text_input(
            t("siem.es_env_file_label"),
            placeholder=DEFAULT_ENV_CANDIDATE,
            help=TERMS["siem_es_env_file"],
            key="es_env_file",
        )
    with env_c2:
        if st.button(
            t("siem.es_load_env_btn"),
            icon=":material/upload_file:",
            width="stretch",
            key=f"{key_prefix}_btn_load_env",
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
                        st.session_state["es_auth_mode"] = "api_key"
                    elif loaded.get("password"):
                        uname = loaded.get("username") or "elastic"
                        st.session_state["es_username"] = uname
                        st.session_state["es_password"] = loaded["password"]
                        st.session_state["_es_saved_username"] = uname
                        st.session_state["_es_saved_password"] = loaded["password"]
                        st.session_state["es_auth_mode"] = "basic"
                    else:
                        st.session_state["es_auth_mode"] = "none"
                    st.success(t("siem.es_env_loaded_ok", path=env_path), icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc), title=t("siem.es_env_err_title"))


def render_es_auth_fields() -> None:
    """Render Basic Auth or API Key inputs synchronized with shared ES session state."""
    auth_mode = st.session_state.get("es_auth_mode", "none")
    if auth_mode == "basic":
        if "es_username" not in st.session_state:
            st.session_state["es_username"] = st.session_state.get("_es_saved_username", "elastic")
        if "es_password" not in st.session_state:
            st.session_state["es_password"] = st.session_state.get("_es_saved_password", "")
        ac1, ac2 = st.columns(2)
        with ac1:
            st.text_input(t("siem.es_username_label"), key="es_username")
        with ac2:
            st.text_input(t("siem.es_password_label"), type="password", key="es_password")
        st.session_state["_es_saved_username"] = st.session_state.get("es_username", "elastic")
        st.session_state["_es_saved_password"] = st.session_state.get("es_password", "")
    elif auth_mode == "api_key":
        if "es_api_key" not in st.session_state:
            st.session_state["es_api_key"] = st.session_state.get("_es_saved_api_key", "")
        st.text_input(t("siem.es_api_key_label"), type="password", key="es_api_key")
        st.session_state["_es_saved_api_key"] = st.session_state.get("es_api_key", "")


def render_es_test_connection_button(elastic_cfg: ElasticConfig, *, key: str) -> None:
    """Render a button that tests Elasticsearch connectivity and displays cluster summary."""
    if st.button(
        t("siem.es_test_conn_btn"),
        icon=":material/network_check:",
        width="stretch",
        key=key,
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


def render_es_connection_form(
    *,
    key_prefix: str,
    full_mode: bool = False,
) -> bool:
    """Render shared ES connection fields. Returns align_to_now toggle value in compact mode."""
    render_es_env_loader(key_prefix=key_prefix)

    auth_format = lambda m: {  # noqa: E731
        "none": t("siem.es_auth_none"),
        "basic": t("siem.es_auth_basic"),
        "api_key": t("siem.es_auth_api_key"),
    }[m]

    if full_mode:
        u1, u2, u3 = st.columns([2, 2, 1.4])
        with u1:
            st.text_input(t("siem.es_url_label"), key="es_url", help=TERMS["siem_es_url"])
        with u2:
            st.text_input(t("siem.es_kibana_url_label"), key="es_kibana_url", help=TERMS["siem_es_kibana_url"])
        with u3:
            st.segmented_control(
                t("siem.es_auth_mode_label"),
                options=["none", "basic", "api_key"],
                format_func=auth_format,
                required=True,
                key="es_auth_mode",
            )
        render_es_auth_fields()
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
        return False

    de_u1, de_u2, de_u3 = st.columns([2, 1.6, 1.4])
    with de_u1:
        st.text_input(t("siem.es_url_label"), key="es_url", help=TERMS["siem_es_url"])
    with de_u2:
        st.text_input(
            t("siem.es_source_index_label"),
            key="es_source_index",
            help=TERMS["siem_es_source_index"],
        )
    with de_u3:
        st.segmented_control(
            t("siem.es_auth_mode_label"),
            options=["none", "basic", "api_key"],
            format_func=auth_format,
            required=True,
            key="es_auth_mode",
        )
    render_es_auth_fields()
    de_opt1, de_opt2 = st.columns(2)
    with de_opt1:
        st.toggle(t("siem.es_verify_certs_label"), key="es_verify_certs")
    with de_opt2:
        align_to_now = st.toggle(
            t("siem.es_align_now_label"),
            value=True,
            key=f"{key_prefix}_es_align_now",
        )
    return bool(align_to_now)
