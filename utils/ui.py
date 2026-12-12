"""Reusable Streamlit UI components and layout helpers."""

from __future__ import annotations

import os

import streamlit as st

from utils.artifacts import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROCESSED_DIR,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
)
from utils.glossary import TERMS


def init_shared_state() -> None:
    """Initialize global session state keys once per session."""
    defaults = {
        "data_dir": DEFAULT_DATA_DIR,
        "processed_dir": DEFAULT_PROCESSED_DIR,
        "model_dir": DEFAULT_MODEL_DIR,
        "selected_parquet": None,
        "sigma": 3.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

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


def render_workspace_sidebar() -> None:
    """Render shared workspace controls and artifact readiness status in the sidebar."""
    with st.sidebar:
        st.subheader("Çalışma alanı", anchor=False)

        parquets = discover_parquet_files(st.session_state.data_dir)
        if parquets:
            labels = {p: os.path.basename(p) for p in parquets}
            current = st.session_state.selected_parquet
            idx = parquets.index(current) if current in parquets else None
            chosen = st.selectbox(
                "Aktif kullanıcı verisi",
                options=parquets,
                index=idx,
                placeholder="Bir kullanıcı verisi seçin...",
                format_func=lambda p: labels[p],
                key="sidebar_parquet_select",
            )
            st.session_state.selected_parquet = chosen
        else:
            st.caption("Henüz çıkarılmış kullanıcı Parquet dosyası yok.")

        st.divider()
        st.markdown("**Boru hattı durumu**")

        data_ok = bool(parquets)
        proc_ok = has_processed_artifacts(st.session_state.processed_dir)
        model_ok = has_model_artifacts(st.session_state.model_dir)

        _status_row("1. Kullanıcı verisi", data_ok, f"{len(parquets)} dosya" if data_ok else "Eksik")
        _status_row("2. Ön işleme tensörleri", proc_ok, "Hazır" if proc_ok else "Eksik")
        _status_row("3. LSTM modeli", model_ok, "Hazır" if model_ok else "Eksik")

        st.divider()
        st.caption(
            "Veri sızıntısı önleme aktif",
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
    far_str = f"%{metrics['far'] * 100:.2f}"
    status_str = "Tespit edildi" if metrics["detected"] else "Kaçırıldı"
    status_delta = (
        f"Skor {metrics['ato_score']:.4f} > Eşik {metrics['threshold']:.4f}"
        if metrics["ato_score"] is not None and metrics["detected"]
        else (
            f"Skor {metrics['ato_score']:.4f} ≤ Eşik {metrics['threshold']:.4f}"
            if metrics["ato_score"] is not None
            else "ATO etiketi yok"
        )
    )

    with st.grid(5, gap="medium"):
        st.metric(
            "ATO durumu",
            status_str,
            status_delta,
            delta_color="normal" if metrics["detected"] else "inverse",
            help=TERMS["ato_status"],
            border=True,
            height="stretch",
        )
        st.metric(
            "ATO sıralaması (Rank)",
            rank_str,
            f"Eşik: {metrics['threshold']:.4f}",
            delta_color="off",
            help=TERMS["ato_rank"],
            border=True,
            height="stretch",
        )
        st.metric(
            "PR-AUC",
            pr_auc_str,
            "Dengesiz sınıf metriği",
            delta_color="off",
            help=TERMS["pr_auc"],
            border=True,
            height="stretch",
        )
        st.metric(
            "ROC-AUC",
            roc_auc_str,
            "Sıralama ayrımı",
            delta_color="off",
            help=TERMS["roc_auc"],
            border=True,
            height="stretch",
        )
        st.metric(
            "Yanlış alarm (FAR)",
            far_str,
            f"{metrics['false_alarms']} / {metrics['normal_count']} normal pencere",
            delta_color="off",
            help=TERMS["far"],
            border=True,
            height="stretch",
        )


def require_artifacts(*, need_processed: bool = False, need_model: bool = False) -> bool:
    """Display an actionable empty-state notice if required artifacts are missing."""
    missing: list[str] = []
    if need_processed and not has_processed_artifacts(st.session_state.processed_dir):
        missing.append("ön işleme tensörleri (`artifacts/processed/`)")
    if need_model and not has_model_artifacts(st.session_state.model_dir):
        missing.append("eğitilmiş LSTM modeli (`artifacts/model/`)")

    if not missing:
        return True

    st.info(
        "Bu görünüm için "
        + " ve ".join(missing)
        + " gerekiyor. **Veri keşfi** sayfasından bir kullanıcı çıkarın, ardından **Eğitim laboratuvarı** sayfasında ön işleme ve model eğitimini çalıştırın.",
        title="Model çıktıları henüz hazır değil",
        icon=":material/info:",
    )
    return False
