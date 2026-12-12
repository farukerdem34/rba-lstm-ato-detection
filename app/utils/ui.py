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


def init_shared_state() -> None:
    """Initialize global session state keys once per session (never auto-selects a user)."""
    defaults = {
        "data_dir": DEFAULT_DATA_DIR,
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


def render_parquet_selector(
    key: str,
    label: str = "Kullanıcı Parquet dosyası",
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
        label,
        options=parquets,
        index=idx,
        placeholder="data/ klasöründen bir Parquet dosyası seçin...",
        format_func=lambda p: labels[p],
        key=key,
    )
    st.session_state.selected_parquet = chosen
    return chosen


def render_workspace_sidebar() -> None:
    """Render read-only workspace status scoped to the currently selected Parquet file."""
    with st.sidebar:
        st.subheader("Çalışma alanı", anchor=False)

        selected = st.session_state.selected_parquet
        parquets = discover_parquet_files(st.session_state.data_dir)

        if selected and os.path.isfile(selected):
            st.markdown(f"**Aktif veri:** `{os.path.basename(selected)}`")
        else:
            st.caption(
                f"Aktif veri seçilmedi (`data/` içinde {len(parquets)} dosya mevcut)."
                if parquets
                else "Henüz `data/` içinde `.parquet` dosyası yok."
            )

        st.divider()
        st.markdown("**Seçili kullanıcı boru hattı**")

        processed_dir, model_dir = artifact_dirs_for_parquet(selected)
        data_ok = bool(selected and os.path.isfile(selected))
        proc_ok = has_processed_artifacts(processed_dir)
        model_ok = has_model_artifacts(model_dir)

        _status_row("1. Parquet seçimi", data_ok, "Seçildi" if data_ok else "Bekliyor")
        _status_row("2. Ön işleme", proc_ok, "Hazır" if proc_ok else "Eksik")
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
    has_ato = metrics["ato_idx"] is not None
    status_str = (
        "Tespit edildi"
        if metrics["detected"]
        else ("Kaçırıldı" if has_ato else "ATO yok")
    )
    status_delta = (
        f"Skor {metrics['ato_score']:.4f} > Eşik {metrics['threshold']:.4f}"
        if metrics["ato_score"] is not None and metrics["detected"]
        else (
            f"Skor {metrics['ato_score']:.4f} ≤ Eşik {metrics['threshold']:.4f}"
            if metrics["ato_score"] is not None
            else "ATO etiketi yok"
        )
    )
    status_delta_color = (
        "normal" if metrics["detected"] else ("inverse" if has_ato else "off")
    )

    ato_pct = metrics.get("ato_percentile")
    pct_delta = (
        f"Yüzdelik: %{ato_pct * 100:.1f} · Eşik: {metrics['threshold']:.4f}"
        if ato_pct is not None
        else f"Eşik: {metrics['threshold']:.4f}"
    )
    f2_val = metrics.get("f2_score", 0.0)
    f05_val = metrics.get("f05_score", 0.0)

    with st.grid(3, gap="medium"):
        st.metric(
            "ATO durumu",
            status_str,
            status_delta,
            delta_color=status_delta_color,
            help=TERMS["ato_status"],
            border=True,
            height="stretch",
        )
        st.metric(
            "ATO sıralaması (Rank)",
            rank_str,
            pct_delta,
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
        st.metric(
            "F2 / F0.5 skoru",
            f"{f2_val:.3f} / {f05_val:.3f}",
            "Hatırlama (F2) · Kesinlik (F0.5)",
            delta_color="off",
            help=TERMS["f_beta"],
            border=True,
            height="stretch",
        )
