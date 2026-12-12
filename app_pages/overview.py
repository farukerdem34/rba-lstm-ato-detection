"""Executive overview page: KPI summary, anomaly timeline, and ATO spotlight."""

import os

import pandas as pd
import streamlit as st

from utils.artifacts import (
    build_test_window_table,
    load_evaluation_bundle,
    load_model_config,
)
from utils.charts import render_anomaly_timeline, render_loss_curve
from utils.glossary import TERMS
from utils.ui import card_header, render_kpi_metrics, require_artifacts

st.caption(
    "Normal oturumlarla eğitilmiş LSTM-Autoencoder modelinin test setindeki "
    "yeniden yapılandırma hataları ve Account Takeover (ATO) tespiti."
)

if not require_artifacts(need_processed=True, need_model=True):
    st.stop()

eval_bundle = load_evaluation_bundle(
    st.session_state.processed_dir,
    st.session_state.model_dir,
)
model_cfg = load_model_config(st.session_state.model_dir)

with st.container(border=True):
    controls = card_header(
        "Eşik kalibrasyonu",
        "Doğrulama hatalarından türetilen μ + σ·s eşiği anlık olarak yeniden hesaplanır.",
        help=TERMS["threshold_sigma"],
    )
    sigma = st.slider(
        "Anomali eşiği katsayısı (σ)",
        min_value=0.5,
        max_value=6.0,
        value=float(st.session_state.sigma),
        step=0.1,
        help=TERMS["threshold_sigma"],
        key="overview_sigma_slider",
    )
    st.session_state.sigma = sigma

window_df, metrics = build_test_window_table(eval_bundle, sigma=sigma)

render_kpi_metrics(metrics)

with st.container(border=True):
    card_header(
        "Test seti anomali skorları",
        "Yakınlaştırmak için fare tekerleğini veya alttaki kaydırıcıyı kullanın.",
        badge=":blue-badge[:material/timeline: ECharts]",
        help=TERMS["anomaly_timeline"],
    )
    render_anomaly_timeline(
        window_df,
        threshold=metrics["threshold"],
        sigma=sigma,
        ato_idx=metrics["ato_idx"],
        key="overview_anomaly_timeline",
    )

left_col, right_col = st.columns(2)

with left_col:
    with st.container(border=True):
        card_header(
            "ATO olayı özeti",
            "Test setindeki ilk gerçek hesap ele geçirme penceresi.",
            help=TERMS["ato"],
        )
        if metrics["ato_idx"] is not None:
            ato_row = window_df.loc[window_df["window_idx"] == metrics["ato_idx"]].iloc[0]
            ratio = metrics["ato_score"] / max(metrics["val_mean"], 1e-9)
            summary_rows = [
                ("ATO pencere indeksi", str(metrics["ato_idx"])),
                ("Yeniden yapılandırma MSE", f"{metrics['ato_score']:.5f}"),
                ("Doğrulama ortalamasına oranı", f"{ratio:.2f}×"),
                ("Sıralama (Rank)", f"{metrics['rank']} / {metrics['total_windows']}"),
                ("Karar", "Alarm üretildi (Eşik aşıldı)" if metrics["detected"] else "Kaçırıldı (Eşik altında)"),
            ]
            for col_name, label in (
                ("Login Timestamp", "Oturum zamanı"),
                ("Country", "Ülke"),
                ("City", "Şehir"),
                ("ASN", "ASN"),
                ("Device Type", "Cihaz türü"),
                ("Is Attack IP", "Saldırı IP etiketi (yalnızca analiz)"),
            ):
                if col_name in ato_row.index:
                    summary_rows.append((label, str(ato_row[col_name])))

            summary_df = pd.DataFrame(summary_rows, columns=["Alan", "Değer"])
            st.table(summary_df, alt="ATO olay penceresinin özet metrikleri ve oturum bağlamı")
        else:
            st.warning("Test setinde ATO etiketi bulunamadı.", icon=":material/warning:")

with right_col:
    with st.container(border=True):
        meta = eval_bundle["meta"]
        source_name = os.path.basename(meta.get("input_parquet", "Bilinmiyor"))
        card_header(
            "Model ve eğitim özeti",
            f"Kaynak: {source_name} · Pencere uzunluğu: {meta['seq_len']}",
            help=TERMS["loss_curve"],
        )
        history = model_cfg.get("history")
        if history:
            render_loss_curve(
                history,
                best_epoch=model_cfg.get("best_epoch"),
                height=260,
                key="overview_loss_curve",
            )
        config_rows = [
            ("Gizli katman (hidden_dim)", str(model_cfg.get("hidden_dim", "—"))),
            ("LSTM katman sayısı", str(model_cfg.get("num_layers", "—"))),
            ("Dropout", str(model_cfg.get("dropout", "—"))),
            ("Sayısal / Kategorik öznitelik", f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}"),
            ("En iyi doğrulama MSE", f"{model_cfg.get('best_val_loss', 0.0):.5f}"),
        ]
        st.table(
            pd.DataFrame(config_rows, columns=["Parametre", "Değer"]),
            alt="LSTM-Autoencoder mimari ve eğitim parametreleri",
        )
