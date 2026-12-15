"""Reusable Streamlit UI components, dataset/entity workspace selectors, and KPI cards."""

from __future__ import annotations

import streamlit as st

from app.utils.artifacts import (
    DEFAULT_ARTIFACTS_ROOT,
    discover_dataset_ids,
    discover_entity_slugs,
    get_pipeline_manager,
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
from core.artifacts import EntityWorkspace
from core.schema import DatasetProfile


def init_shared_state() -> None:
    """Initialize global session state keys once per session."""
    query_lang = st.query_params.get("lang")
    initial_lang = normalize_lang(query_lang) if query_lang else DEFAULT_LANG

    defaults = {
        "artifacts_root": DEFAULT_ARTIFACTS_ROOT,
        "selected_dataset_id": None,
        "selected_entity_slug": None,
        "sigma": 3.0,
        "lang": initial_lang,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.session_state.lang = normalize_lang(st.session_state.get("lang"))

    root = st.session_state.artifacts_root
    datasets = discover_dataset_ids(root)
    if st.session_state.selected_dataset_id not in datasets:
        st.session_state.selected_dataset_id = datasets[0] if datasets else None

    ds_id = st.session_state.selected_dataset_id
    entities = discover_entity_slugs(ds_id, root) if ds_id else []
    if st.session_state.selected_entity_slug not in entities:
        st.session_state.selected_entity_slug = entities[0] if entities else None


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


def render_workspace_selector(
    key_prefix: str,
) -> tuple[str | None, str | None, DatasetProfile | None, EntityWorkspace | None]:
    """Render Dataset + Entity selectors bound to session_state and return resolved workspace."""
    root = st.session_state.artifacts_root
    datasets = discover_dataset_ids(root)
    if not datasets:
        st.session_state.selected_dataset_id = None
        st.session_state.selected_entity_slug = None
        return None, None, None, None

    mgr = get_pipeline_manager(root)
    ds_idx = (
        datasets.index(st.session_state.selected_dataset_id)
        if st.session_state.selected_dataset_id in datasets
        else 0
    )

    c1, c2 = st.columns(2)
    with c1:
        chosen_ds = st.selectbox(
            t("workspace.dataset_select_label"),
            options=datasets,
            index=ds_idx,
            key=f"{key_prefix}_dataset",
        )
    st.session_state.selected_dataset_id = chosen_ds
    profile = mgr.load_profile(chosen_ds)

    entities = discover_entity_slugs(chosen_ds, root)
    with c2:
        if not entities:
            st.selectbox(
                t("workspace.entity_select_label"),
                options=[],
                index=None,
                placeholder=t("workspace.no_entity_placeholder"),
                disabled=True,
                key=f"{key_prefix}_entity_empty",
            )
            st.session_state.selected_entity_slug = None
            return chosen_ds, None, profile, None

        ent_idx = (
            entities.index(st.session_state.selected_entity_slug)
            if st.session_state.selected_entity_slug in entities
            else 0
        )
        chosen_ent = st.selectbox(
            t("workspace.entity_select_label"),
            options=entities,
            index=ent_idx,
            key=f"{key_prefix}_entity",
        )
    st.session_state.selected_entity_slug = chosen_ent
    ws = mgr.workspace(chosen_ds, chosen_ent)
    return chosen_ds, chosen_ent, profile, ws


def _status_row(label: str, ready: bool, fresh: bool, status_text: str) -> None:
    if ready and fresh:
        badge = f":green-badge[:material/check_circle: {status_text}]"
    elif ready and not fresh:
        badge = f":orange-badge[:material/update: {t('sidebar.status_stale')}]"
    else:
        badge = f":gray-badge[:material/radio_button_unchecked: {status_text}]"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(label)
        st.markdown(badge)


def render_workspace_sidebar() -> None:
    """Render language selector and live PipelineManager workspace status in the sidebar."""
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

        root = st.session_state.artifacts_root
        datasets = discover_dataset_ids(root)
        ds_id = st.session_state.selected_dataset_id
        ent_slug = st.session_state.selected_entity_slug

        if ds_id and ds_id in datasets:
            mgr = get_pipeline_manager(root)
            prof = mgr.load_profile(ds_id)
            st.markdown(f"**{prof.name}** (`{prof.profile_id}`)")
            packs = ", ".join(prof.active_semantic_packs()) or "generic"
            st.caption(f"hash: `{prof.schema_hash()}` · packs: `{packs}`")

            if ent_slug:
                st.markdown(t("sidebar.active_data", name=ent_slug))
                status = mgr.stage_status(ds_id, ent_slug)
                st.divider()
                st.markdown(t("sidebar.pipeline_heading"))
                _status_row(
                    t("sidebar.step_parquet"),
                    status["extracted"]["ready"],
                    status["extracted"]["fresh"],
                    t("sidebar.status_selected") if status["extracted"]["ready"] else t("sidebar.status_waiting"),
                )
                _status_row(
                    t("sidebar.step_preprocess"),
                    status["processed"]["ready"],
                    status["processed"]["fresh"],
                    t("sidebar.status_ready") if status["processed"]["ready"] else t("sidebar.status_missing"),
                )
                _status_row(
                    t("sidebar.step_model"),
                    status["model"]["ready"],
                    status["model"]["fresh"],
                    t("sidebar.status_ready") if status["model"]["ready"] else t("sidebar.status_missing"),
                )
                _status_row(
                    "SIEM",
                    status["siem"]["ready"],
                    status["siem"]["fresh"],
                    t("sidebar.status_ready") if status["siem"]["ready"] else t("sidebar.status_missing"),
                )
            else:
                st.caption(t("workspace.no_entity_placeholder"))
        else:
            st.caption(t("sidebar.no_active_data_none"))

        st.divider()
        st.caption(
            t("sidebar.leakage_guard"),
            help=TERMS["data_leakage"],
        )


def render_kpi_metrics(metrics: dict) -> None:
    """Render adaptive supervised or unsupervised anomaly KPIs (never standalone accuracy)."""
    if not metrics.get("has_labels", False):
        c1, c2, c3, c4 = st.columns(4)
        score_sum = metrics.get("score_summary", {})
        with c1:
            st.metric(
                t("kpi.total_windows_label"),
                f"{metrics['total_windows']}",
                border=True,
                height="stretch",
            )
        with c2:
            st.metric(
                t("kpi.flagged_rate_label"),
                format_pct(metrics.get("flagged_rate", 0.0) * 100.0, decimals=2),
                delta=f"{metrics['flagged_count']} / {metrics['total_windows']}",
                delta_color="off",
                border=True,
                height="stretch",
            )
        with c3:
            st.metric(
                t("kpi.p95_score_label"),
                f"{score_sum.get('p95', 0.0):.4f}",
                delta=f"med: {score_sum.get('median', 0.0):.4f}",
                delta_color="off",
                border=True,
                height="stretch",
            )
        with c4:
            st.metric(
                t("kpi.max_score_label"),
                f"{score_sum.get('max', 0.0):.4f}",
                delta=f"thr: {metrics['threshold']:.4f}",
                delta_color="off",
                border=True,
                height="stretch",
            )
        return

    rank_str = (
        f"{metrics['rank']} / {metrics['total_windows']}"
        if metrics["rank"] is not None
        else "—"
    )
    pr_auc_str = f"{metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "—"
    roc_auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "—"
    far_str = format_pct((metrics["far"] or 0.0) * 100.0, decimals=2)
    has_anom = metrics["anomaly_idx"] is not None
    status_str = (
        t("common.detected")
        if metrics["detected"]
        else (t("common.missed") if has_anom else t("common.no_ato"))
    )
    status_delta = (
        t("kpi.ato_status_detected_delta", score=metrics["anomaly_score"], threshold=metrics["threshold"])
        if metrics["anomaly_score"] is not None and metrics["detected"]
        else (
            t("kpi.ato_status_missed_delta", score=metrics["anomaly_score"], threshold=metrics["threshold"])
            if metrics["anomaly_score"] is not None
            else t("kpi.ato_status_none_delta")
        )
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(
            t("kpi.ato_rank_label"),
            rank_str,
            delta=t("kpi.ato_rank_delta") if metrics["rank"] == 1 else t("kpi.ato_rank_delta_other"),
            delta_color="normal" if metrics["rank"] == 1 else "off",
            help=TERMS["ato_rank"],
            border=True,
            height="stretch",
        )
    with c2:
        st.metric(
            t("kpi.pr_auc_label"),
            pr_auc_str,
            delta=t("kpi.pr_auc_delta"),
            delta_color="off",
            help=TERMS["pr_auc"],
            border=True,
            height="stretch",
        )
    with c3:
        st.metric(
            t("kpi.roc_auc_label"),
            roc_auc_str,
            delta=t("kpi.roc_auc_delta"),
            delta_color="off",
            help=TERMS["roc_auc"],
            border=True,
            height="stretch",
        )
    with c4:
        st.metric(
            t("kpi.far_label"),
            far_str,
            delta=t(
                "kpi.far_delta",
                false_alarms=metrics["false_alarms"],
                normal_count=metrics["normal_count"],
            ),
            delta_color="off",
            help=TERMS["far"],
            border=True,
            height="stretch",
        )
    with c5:
        st.metric(
            t("kpi.ato_status_label"),
            status_str,
            delta=status_delta,
            delta_color="normal" if metrics["detected"] else ("inverse" if has_anom else "off"),
            help=TERMS["threshold_sigma"],
            border=True,
            height="stretch",
        )
