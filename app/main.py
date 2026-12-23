"""Main entry point for the Adaptive Sequential Anomaly Detection Pipeline Manager."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import html

import streamlit as st

from app.utils.i18n import t
from app.utils.styles import inject_global_css
from app.utils.ui import init_shared_state, render_workspace_sidebar

st.set_page_config(layout="wide")

inject_global_css()

init_shared_state()

page = st.navigation(
    [
        st.Page(
            "app_pages/data_explorer.py",
            title=t("nav.data_explorer_title"),
            icon=":material/account_tree:",
            help=t("nav.data_explorer_help"),
            default=True,
        ),
        st.Page(
            "app_pages/siem_simulation.py",
            title=t("nav.siem_simulation_title"),
            icon=":material/stream:",
            help=t("nav.siem_simulation_help"),
        ),
        st.Page(
            "app_pages/model_studio.py",
            title=t("nav.model_studio_title"),
            icon=":material/shield:",
            help=t("nav.model_studio_help"),
        ),
    ],
    position="top",
)

page_help_by_title = {
    t("nav.data_explorer_title"): t("nav.data_explorer_help"),
    t("nav.model_studio_title"): t("nav.model_studio_help"),
    t("nav.siem_simulation_title"): t("nav.siem_simulation_help"),
}

render_workspace_sidebar()

with st.container(horizontal=True, vertical_alignment="center"):
    st.title(page.title, icon=page.icon, help=page_help_by_title.get(page.title))
    if st.session_state.get("_siem_streaming") or st.session_state.get("_es_siem_streaming"):
        st.markdown(
            f'<span class="rba-live-pill" style="color:#10B981;font-weight:600;">{html.escape(t("workflow.live_badge"))}</span>',
            unsafe_allow_html=True,
        )
page.run()
