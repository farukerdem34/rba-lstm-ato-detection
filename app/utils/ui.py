"""Reusable Streamlit UI components, strict 6-step linear workflow gate, and KPI cards."""

from __future__ import annotations

import os
import shlex
from collections.abc import Sequence
from typing import Any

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


def compute_workflow_state(
    root_dir: str | None = None,
    dataset_id: str | None = None,
    entity_slug: str | None = None,
) -> dict[str, Any]:
    """Compute live completion state for the 6-step linear pipeline workflow."""
    root = root_dir or st.session_state.get("artifacts_root", DEFAULT_ARTIFACTS_ROOT)
    ds_id = dataset_id if dataset_id is not None else st.session_state.get("selected_dataset_id")
    ent_slug = entity_slug if entity_slug is not None else st.session_state.get("selected_entity_slug")

    datasets = discover_dataset_ids(root)
    step1_done = bool(ds_id and ds_id in datasets)
    profile: DatasetProfile | None = None
    step2_done = False
    ws: EntityWorkspace | None = None
    step3_done = False

    if step1_done:
        mgr = get_pipeline_manager(root)
        profile = mgr.load_profile(str(ds_id))
        step2_done = bool(profile.metadata.get("profile_confirmed", False))
        entities = discover_entity_slugs(str(ds_id), root)
        if ent_slug not in entities:
            ent_slug = entities[0] if entities else None
        if step2_done and ent_slug:
            ws = mgr.workspace(str(ds_id), str(ent_slug))
            step3_done = os.path.isfile(ws.events_path)

    step5_done = step1_done and step2_done and step3_done
    step6_ready = step5_done

    if not step1_done:
        next_step = 1
    elif not step2_done:
        next_step = 2
    elif not step3_done:
        next_step = 3
    else:
        next_step = 6

    return {
        "root": root,
        "dataset_id": ds_id if step1_done else None,
        "entity_slug": ent_slug if step3_done else None,
        "profile": profile,
        "workspace": ws if step3_done else None,
        "step1_done": step1_done,
        "step2_done": step2_done,
        "step3_done": step3_done,
        "step5_done": step5_done,
        "step6_ready": step6_ready,
        "next_step": next_step,
    }


def render_step_progress_bar(state: dict[str, Any]) -> None:
    """Render a compact horizontal 6-step linear workflow progress header with per-step tooltips."""
    steps = [
        (1, t("workflow.step1_short"), state["step1_done"], TERMS["workflow_step1"]),
        (2, t("workflow.step2_short"), state["step2_done"], TERMS["workflow_step2"]),
        (3, t("workflow.step3_short"), state["step3_done"], TERMS["workflow_step3"]),
        (4, t("workflow.step4_short"), state["step3_done"], TERMS["workflow_step4"]),
        (5, t("workflow.step5_short"), state["step5_done"], TERMS["workflow_step5"]),
        (6, t("workflow.step6_short"), state["step6_ready"], TERMS["workflow_step6"]),
    ]
    next_step = state["next_step"]
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        for idx, (num, label, done, help_text) in enumerate(steps):
            if done:
                icon, color = ":material/check_circle:", "green"
            elif num == next_step:
                icon, color = ":material/arrow_forward:", "blue"
            elif num == 4 and state["step2_done"]:
                icon, color = ":material/science:", "blue"
            else:
                icon, color = ":material/lock:", "gray"
            st.badge(f"{num}. {label}", icon=icon, color=color, help=help_text)
            if idx < len(steps) - 1:
                st.caption("→", width="content")


def enforce_workflow_gate() -> tuple[str, str, DatasetProfile, EntityWorkspace]:
    """Block Model Studio or SIEM Simulation until linear Steps 1-5 are complete."""
    state = compute_workflow_state()
    if state["step6_ready"]:
        return (
            state["dataset_id"],
            state["entity_slug"],
            state["profile"],
            state["workspace"],
        )

    render_step_progress_bar(state)
    with st.container(border=True):
        st.warning(
            t("workflow.gate_body", next_step=state["next_step"]),
            title=t("workflow.gate_title"),
            icon=":material/lock:",
        )
        _status_row(
            t("workflow.step1_full"),
            state["step1_done"],
            state["step1_done"],
            t("sidebar.status_ready") if state["step1_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step1"],
        )
        _status_row(
            t("workflow.step2_full"),
            state["step2_done"],
            state["step2_done"],
            t("sidebar.status_ready") if state["step2_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step2"],
        )
        _status_row(
            t("workflow.step3_full"),
            state["step3_done"],
            state["step3_done"],
            t("sidebar.status_ready") if state["step3_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step3"],
        )
        if st.button(
            t("workflow.go_to_pipeline_btn", next_step=state["next_step"]),
            type="primary",
            icon=":material/arrow_back:",
            help=TERMS["workflow_go_pipeline"],
            key="gate_go_pipeline",
        ):
            st.switch_page("app_pages/data_explorer.py")
    st.stop()


def format_cli_command(parts: Sequence[str]) -> str:
    """Format a CLI argv sequence into a clean, shell-safe single-line command."""
    return " ".join(shlex.quote(str(p)) for p in parts if str(p))


def render_cli_tip(
    command: str,
    *,
    note: str | None = None,
    container: Any = None,
    label: str | None = None,
) -> None:
    """Render a compact popover bubble displaying the live CLI equivalent with one-click copy."""
    target = container if container is not None else st
    with target.popover(
        label or t("cli_tip.btn_label"),
        icon=":material/terminal:",
        help=t("cli_tip.btn_help"),
    ):
        st.caption(note or t("cli_tip.default_note"))
        st.code(command, language="bash")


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
            help=TERMS["workspace_dataset"],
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
                help=TERMS["workspace_entity"],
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
            help=TERMS["workspace_entity"],
            key=f"{key_prefix}_entity",
        )
    st.session_state.selected_entity_slug = chosen_ent
    ws = mgr.workspace(chosen_ds, chosen_ent)
    return chosen_ds, chosen_ent, profile, ws


def _status_row(
    label: str,
    ready: bool,
    fresh: bool,
    status_text: str,
    *,
    help: str | None = None,
) -> None:
    if ready and fresh:
        badge = f":green-badge[:material/check_circle: {status_text}]"
    elif ready and not fresh:
        badge = f":orange-badge[:material/update: {t('sidebar.status_stale')}]"
    else:
        badge = f":gray-badge[:material/radio_button_unchecked: {status_text}]"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(label, help=help)
        st.markdown(badge)


def render_workspace_sidebar() -> None:
    """Render language selector and live 6-step linear workflow checklist in the sidebar."""
    with st.sidebar:
        st.segmented_control(
            t("sidebar.language_label"),
            options=list(SUPPORTED_LANGUAGES),
            format_func=language_display_name,
            required=True,
            help=TERMS["sidebar_language"],
            key="lang",
            width="stretch",
        )
        st.divider()
        st.subheader(t("sidebar.title"), anchor=False, help=TERMS["sidebar_workspace"])

        state = compute_workflow_state()
        prof: DatasetProfile | None = state["profile"]
        if prof is not None:
            st.markdown(f"**{prof.name}** (`{prof.profile_id}`)")
            packs = ", ".join(prof.active_semantic_packs()) or "generic"
            st.caption(f"hash: `{prof.schema_hash()}` · packs: `{packs}`", help=TERMS["schema_hash"])
            if state["entity_slug"]:
                st.markdown(t("sidebar.active_data", name=state["entity_slug"]), help=TERMS["workspace_entity"])
        else:
            st.caption(t("sidebar.no_active_data_none"))

        st.divider()
        st.markdown(t("sidebar.pipeline_heading"), help=TERMS["workflow_overview"])
        _status_row(
            f"1. {t('workflow.step1_short')}",
            state["step1_done"],
            state["step1_done"],
            t("sidebar.status_ready") if state["step1_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step1"],
        )
        _status_row(
            f"2. {t('workflow.step2_short')}",
            state["step2_done"],
            state["step2_done"],
            t("sidebar.status_ready") if state["step2_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step2"],
        )
        _status_row(
            f"3. {t('workflow.step3_short')}",
            state["step3_done"],
            state["step3_done"],
            t("sidebar.status_ready") if state["step3_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step3"],
        )
        _status_row(
            f"5. {t('workflow.step5_short')}",
            state["step5_done"],
            state["step5_done"],
            t("sidebar.status_ready") if state["step5_done"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step5"],
        )
        _status_row(
            f"6. {t('workflow.step6_short')}",
            state["step6_ready"],
            state["step6_ready"],
            t("sidebar.status_ready") if state["step6_ready"] else t("sidebar.status_waiting"),
            help=TERMS["workflow_step6"],
        )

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
                help=TERMS["kpi_total_windows"],
                border=True,
                height="stretch",
            )
        with c2:
            st.metric(
                t("kpi.flagged_rate_label"),
                format_pct(metrics.get("flagged_rate", 0.0) * 100.0, decimals=2),
                delta=f"{metrics['flagged_count']} / {metrics['total_windows']}",
                delta_color="off",
                help=TERMS["kpi_flagged_rate"],
                border=True,
                height="stretch",
            )
        with c3:
            st.metric(
                t("kpi.p95_score_label"),
                f"{score_sum.get('p95', 0.0):.4f}",
                delta=f"med: {score_sum.get('median', 0.0):.4f}",
                delta_color="off",
                help=TERMS["kpi_p95_score"],
                border=True,
                height="stretch",
            )
        with c4:
            st.metric(
                t("kpi.max_score_label"),
                f"{score_sum.get('max', 0.0):.4f}",
                delta=f"thr: {metrics['threshold']:.4f}",
                delta_color="off",
                help=TERMS["kpi_max_score"],
                border=True,
                height="stretch",
            )
        return

    rank_str = f"{metrics['rank']} / {metrics['total_windows']}" if metrics["rank"] is not None else "—"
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
            delta=t("kpi.far_delta", false_alarms=metrics["false_alarms"], normal_count=metrics["normal_count"]),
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
            help=TERMS["ato_status"],
            border=True,
            height="stretch",
        )
