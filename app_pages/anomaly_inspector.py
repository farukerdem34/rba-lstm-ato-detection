"""Deep-dive anomaly inspection: threshold sensitivity, distributions, and flagged windows."""

import streamlit as st

from utils.artifacts import (
    build_test_window_table,
    compute_sigma_sweep,
    load_evaluation_bundle,
)
from utils.charts import render_error_distribution, render_sigma_sensitivity
from utils.glossary import TERMS
from utils.ui import card_header, render_kpi_metrics, require_artifacts

st.caption(
    "Doğrulama ve test hata dağılımlarını karşılaştırın, sigma eşiği duyarlılığını analiz edin "
    "ve alarm üretilen pencereleri oturum bağlamıyla birlikte inceleyin."
)

if not require_artifacts(need_processed=True, need_model=True):
    st.stop()

eval_bundle = load_evaluation_bundle(
    st.session_state.processed_dir,
    st.session_state.model_dir,
)

with st.container(border=True):
    card_header(
        "Filtreler ve eşik ayarı",
        "Sigma değeri değiştikçe tüm grafikler ve işaretlenen pencereler anlık güncellenir.",
        help=TERMS["threshold_sigma"],
    )
    c1, c2 = st.columns([2, 2], vertical_alignment="bottom")
    with c1:
        sigma = st.slider(
            "Anomali eşiği katsayısı (σ)",
            min_value=0.5,
            max_value=6.0,
            value=float(st.session_state.sigma),
            step=0.1,
            help=TERMS["threshold_sigma"],
            key="inspector_sigma_slider",
        )
        st.session_state.sigma = sigma
    with c2:
        selected_statuses = st.pills(
            "Pencere durumu filtresi",
            options=["ATO", "False alarm", "Normal"],
            default=["ATO", "False alarm"],
            selection_mode="multi",
            help=TERMS["ato"],
            key="inspector_status_pills",
        )

window_df, metrics = build_test_window_table(eval_bundle, sigma=sigma)
sweep_df = compute_sigma_sweep(
    eval_bundle["test_errors"],
    eval_bundle["val_errors"],
    eval_bundle["y_test"],
)

render_kpi_metrics(metrics)

left_col, right_col = st.columns(2)

with left_col:
    with st.container(border=True):
        card_header(
            "Doğrulama vs. Test hata dağılımı",
            "Normal doğrulama pencereleri ile test pencerelerinin MSE histogramı.",
            help=TERMS["error_distribution"],
        )
        render_error_distribution(
            eval_bundle["val_errors"],
            eval_bundle["test_errors"],
            threshold=metrics["threshold"],
            key="inspector_error_dist",
        )

with right_col:
    with st.container(border=True):
        card_header(
            "Sigma (σ) eşiği duyarlılık analizi",
            "Yanlış alarm oranı (FAR) ile ATO tespit başarısı arasındaki denge.",
            help=TERMS["sigma_sensitivity"],
        )
        render_sigma_sensitivity(
            sweep_df,
            current_sigma=sigma,
            key="inspector_sigma_sweep",
        )

with st.container(border=True):
    controls = card_header(
        "Test pencereleri tablosu",
        "Seçili durumlara göre filtrelenmiş test pencereleri ve oturum bağlamı.",
        help=TERMS["reconstruction_mse"],
    )
    sort_mode = controls.segmented_control(
        "Sıralama",
        options=["En yüksek MSE", "Kronolojik"],
        default="En yüksek MSE",
        required=True,
        label_visibility="collapsed",
        key="inspector_sort_mode",
    )

    filtered_df = window_df.copy()
    if selected_statuses:
        filtered_df = filtered_df[filtered_df["status"].isin(selected_statuses)]

    if sort_mode == "En yüksek MSE":
        filtered_df = filtered_df.sort_values("mse", ascending=False)
    else:
        filtered_df = filtered_df.sort_values("window_idx", ascending=True)

    st.dataframe(
        filtered_df,
        hide_index=True,
        height=380,
        alt="Filtrelenmiş test pencereleri, MSE skorları ve oturum detayları",
    )

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Filtrelenmiş tabloyu CSV olarak indir",
        data=csv_bytes,
        file_name=f"rba_lstm_test_windows_sigma_{sigma:.1f}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
