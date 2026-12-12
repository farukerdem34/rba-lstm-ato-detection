"""Reusable Streamlit UI components and layout helpers."""

from __future__ import annotations

import os

import streamlit as st

from app.utils.artifacts import (
    DEFAULT_DATA_DIR,
    artifact_dirs_for_parquet,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
)
from app.utils.glossary import TERMS
from app.utils.i18n import (
    DEFAULT_LANG,
    SUPPORTED_LANGUAGES,
    format_pct,
    language_display_name,
    normalize_lang,
    t,
)


def init_shared_state() -> None:
    """Initialize global session state keys once per session (never auto-selects a user)."""
    query_lang = st.query_params.get("lang")
    initial_lang = normalize_lang(query_lang) if query_lang else DEFAULT_LANG

    defaults = {
        "data_dir": DEFAULT_DATA_DIR,
        "selected_parquet": None,
        "sigma": 3.0,
        "lang": initial_lang,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.session_state.lang = normalize_lang(st.session_state.get("lang"))

    parquets = discover_parquet_files(st.session_state.data_dir)
    if st.session_state.selected_parquet not in parquets:
        st.session_state.selected_parquet = None


def card_header(
    title: str,
    caption: str | None = None,
    badge: str | None = None,
    help: str | None = None,
):
    """Render a consistent dashboard card header and return a right-aligned control slot."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            badge_md = f" {badge}" if badge else ""
            st.markdown(f"**{title}**{badge_md}", help=help)
            if caption:
                st.caption(caption)
        return st.container(
            horizontal=True,
            horizontal_alignment="right",
            width="content",
        )


def render_parquet_selector(
    key: str,
    label: str | None = None,
) -> str | None:
    """Render a single-source-of-truth Parquet selector bound to session_state.selected_parquet."""
    parquets = discover_parquet_files(st.session_state.data_dir)
    if not parquets:
        st.session_state.selected_parquet = None
        return None

    labels = {p: os.path.basename(p) for p in parquets}
    current = st.session_state.selected_parquet
    idx = parquets.index(current) if current in parquets else None

    chosen = st.selectbox(
        label if label is not None else t("common.parquet_selector_label"),
        options=parquets,
        index=idx,
        placeholder=t("common.parquet_selector_placeholder"),
        format_func=lambda p: labels[p],
        key=key,
    )
    st.session_state.selected_parquet = chosen
    return chosen


def render_workspace_sidebar() -> None:
    """Render language selector and read-only workspace status scoped to the selected Parquet."""
    with st.sidebar:
        st.segmented_control(
            t("sidebar.language_label"),
            options=list(SUPPORTED_LANGUAGES),
            format_func=language_display_name,
            required=True,
            key="lang",
            width="stretch",
        )
        st.divider()
        st.subheader(t("sidebar.title"), anchor=False)

        selected = st.session_state.selected_parquet
        parquets = discover_parquet_files(st.session_state.data_dir)

        if selected and os.path.isfile(selected):
            st.markdown(t("sidebar.active_data", name=os.path.basename(selected)))
        else:
            st.caption(
                t("sidebar.no_active_data_some", count=len(parquets))
                if parquets
                else t("sidebar.no_active_data_none")
            )

        st.divider()
        st.markdown(t("sidebar.pipeline_heading"))

        processed_dir, model_dir = artifact_dirs_for_parquet(selected)
        data_ok = bool(selected and os.path.isfile(selected))
        proc_ok = has_processed_artifacts(processed_dir)
        model_ok = has_model_artifacts(model_dir)

        _status_row(
            t("sidebar.step_parquet"),
            data_ok,
            t("sidebar.status_selected") if data_ok else t("sidebar.status_waiting"),
        )
        _status_row(
            t("sidebar.step_preprocess"),
            proc_ok,
            t("sidebar.status_ready") if proc_ok else t("sidebar.status_missing"),
        )
        _status_row(
            t("sidebar.step_model"),
            model_ok,
            t("sidebar.status_ready") if model_ok else t("sidebar.status_missing"),
        )

        st.divider()
        st.caption(
            t("sidebar.leakage_guard"),
            help=TERMS["data_leakage"],
        )


def _status_row(label: str, ready: bool, status_text: str) -> None:
    icon = ":material/check_circle:" if ready else ":material/radio_button_unchecked:"
    badge = f":green-badge[{icon} {status_text}]" if ready else f":gray-badge[{icon} {status_text}]"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(label)
        st.markdown(badge)


def render_kpi_metrics(metrics: dict) -> None:
    """Render the primary imbalance-aware ATO detection KPIs (no standalone accuracy)."""
    rank_str = (
        f"{metrics['rank']} / {metrics['total_windows']}"
        if metrics["rank"] is not None
        else "—"
    )
    pr_auc_str = f"{metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "—"
    roc_auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "—"
    far_str = format_pct(metrics["far"] * 100.0, decimals=2)
    has_ato = metrics["ato_idx"] is not None
    status_str = (
        t("common.detected")
        if metrics["detected"]
        else (t("common.missed") if has_ato else t("common.no_ato"))
    )
    status_delta = (
        t("kpi.ato_status_detected_delta", score=metrics["ato_score"], threshold=metrics["threshold"])
        if metrics["ato_score"] is not None and metrics["detected"]
        else (
            t("kpi.ato_status_missed_delta", score=metrics["ato_score"], threshold=metrics["threshold"])
            if metrics["ato_score"] is not None
            else t("kpi.ato_status_no_label")
        )
    )
    status_delta_color = (
        "normal" if metrics["detected"] else ("inverse" if has_ato else "off")
    )

    ato_pct = metrics.get("ato_percentile")
    pct_delta = (
        t("kpi.ato_rank_pct_delta", pct=ato_pct * 100.0, threshold=metrics["threshold"])
        if ato_pct is not None
        else t("kpi.ato_rank_threshold_delta", threshold=metrics["threshold"])
    )
    f2_val = metrics.get("f2_score", 0.0)
    f05_val = metrics.get("f05_score", 0.0)

    with st.grid(3, gap="medium"):
        st.metric(
            t("kpi.ato_status"),
            status_str,
            status_delta,
            delta_color=status_delta_color,
            help=TERMS["ato_status"],
            border=True,
            height="stretch",
        )
        st.metric(
            t("kpi.ato_rank"),
            rank_str,
            pct_delta,
            delta_color="off",
            help=TERMS["ato_rank"],
            border=True,
            height="stretch",
        )
        st.metric(
            t("kpi.pr_auc"),
            pr_auc_str,
            t("kpi.pr_auc_delta"),
            delta_color="off",
            help=TERMS["pr_auc"],
            border=True,
            height="stretch",
        )
        st.metric(
            t("kpi.roc_auc"),
            roc_auc_str,
            t("kpi.roc_auc_delta"),
            delta_color="off",
            help=TERMS["roc_auc"],
            border=True,
            height="stretch",
        )
        st.metric(
            t("kpi.far"),
            far_str,
            t("kpi.far_delta", false_alarms=metrics["false_alarms"], normal_count=metrics["normal_count"]),
            delta_color="off",
            help=TERMS["far"],
            border=True,
            height="stretch",
        )
        st.metric(
            t("kpi.f_beta"),
            f"{f2_val:.3f} / {f05_val:.3f}",
            t("kpi.f_beta_delta"),
            delta_color="off",
            help=TERMS["f_beta"],
            border=True,
            height="stretch",
        )
