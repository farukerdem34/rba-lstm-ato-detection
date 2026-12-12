"""Unified workspace: Parquet selection, preprocessing, LSTM training, and anomaly analysis."""

import os

import pandas as pd
import streamlit as st

from src.preprocess import run_preprocessing
from src.train import available_devices, train_model
from utils.artifacts import (
    build_test_window_table,
    clear_artifact_caches,
    compute_sigma_sweep,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
    load_evaluation_bundle,
    load_model_config,
    load_processed_meta,
)
from utils.charts import (
    render_anomaly_timeline,
    render_error_distribution,
    render_loss_curve,
    render_sigma_sensitivity,
)
from utils.glossary import TERMS
from utils.ui import card_header, render_kpi_metrics

st.caption(
    "`data/` klasöründen bir kullanıcı Parquet dosyası seçin, sızıntısız ön işleme ve "
    "LSTM-Autoencoder eğitimini çalıştırın, ardından ATO tespit sonuçlarını aynı ekranda inceleyin."
)

# --- 1. Parquet Selection ---
parquets = discover_parquet_files(st.session_state.data_dir)

with st.container(border=True):
    card_header(
        "1. Kullanıcı verisi seçimi (`data/`)",
        "Ön işleme ve eğitim için `data/` klasöründeki bir `.parquet` dosyasını seçin.",
    )
    if not parquets:
        st.info(
            "`data/` klasöründe henüz `.parquet` dosyası bulunamadı. "
            "Üst menüden **Veri keşfi** sayfasına giderek RBA CSV'den kullanıcı çıkarabilir "
            "veya sentetik veri üretebilirsiniz.",
            title="Parquet dosyası bulunamadı",
            icon=":material/info:",
        )
    else:
        labels = {p: os.path.basename(p) for p in parquets}
        current = st.session_state.selected_parquet
        idx = parquets.index(current) if current in parquets else None
        chosen = st.selectbox(
            "Kullanıcı Parquet dosyası",
            options=parquets,
            index=idx,
            placeholder="data/ klasöründen bir Parquet dosyası seçin...",
            format_func=lambda p: labels[p],
            key="studio_parquet_select",
        )
        if chosen != st.session_state.selected_parquet:
            st.session_state.selected_parquet = chosen
            st.rerun()

selected_parquet = st.session_state.selected_parquet

# --- 2. Preprocessing & Training ---
prep_col, train_col = st.columns(2)

with prep_col:
    with st.container(border=True):
        card_header(
            "2. Ön işleme ve pencereleme",
            "StandardScaler ve kategorik sözlük yalnızca Train setinde fit edilir.",
            help=TERMS["data_leakage"],
        )
        if not selected_parquet or not os.path.isfile(selected_parquet):
            st.info(
                "Ön işleme çalıştırmak için yukarıdan bir `.parquet` dosyası seçin.",
                title="Kullanıcı seçimi bekleniyor",
                icon=":material/info:",
            )
        else:
            st.caption(f"Seçili girdi: `{selected_parquet}`")
            with st.form("preprocess_form"):
                c1, c2 = st.columns(2)
                with c1:
                    seq_len = st.number_input(
                        "Pencere uzunluğu (seq_len)",
                        min_value=3,
                        max_value=50,
                        value=10,
                        help=TERMS["seq_len"],
                    )
                    train_ratio = st.slider(
                        "Train oranı",
                        min_value=0.5,
                        max_value=0.9,
                        value=0.8,
                        step=0.05,
                        help=TERMS["train_ratio"],
                    )
                    fail_window = st.number_input(
                        "Başarısız giriş penceresi",
                        min_value=2,
                        max_value=20,
                        value=5,
                        help=TERMS["fail_window"],
                    )
                with c2:
                    test_buffer = st.number_input(
                        "Test tamponu (test_buffer)",
                        min_value=10,
                        max_value=200,
                        value=30,
                        help=TERMS["test_buffer"],
                    )
                    fast_switch_sec = st.number_input(
                        "Hızlı ülke değişimi (sn)",
                        min_value=300,
                        max_value=86400,
                        value=7200,
                        step=300,
                        help=TERMS["fast_switch_sec"],
                    )

                run_prep = st.form_submit_button(
                    "Ön işlemeyi çalıştır",
                    type="primary",
                    icon=":material/tune:",
                    width="stretch",
                )

            if run_prep:
                if test_buffer < seq_len:
                    st.error(
                        f"`test_buffer` ({test_buffer}) en az `seq_len` ({seq_len}) kadar olmalıdır.",
                        title="Geçersiz tampon boyutu",
                    )
                else:
                    try:
                        with st.spinner("Özellik mühendisliği ve 3B tensörler oluşturuluyor..."):
                            meta = run_preprocessing(
                                input_parquet=selected_parquet,
                                output_dir=st.session_state.processed_dir,
                                seq_len=int(seq_len),
                                train_ratio=float(train_ratio),
                                test_buffer=int(test_buffer),
                                fail_window=int(fail_window),
                                fast_switch_sec=int(fast_switch_sec),
                            )
                        clear_artifact_caches()
                        wc = meta["window_counts"]
                        st.success(
                            f"Train: **{wc['train']}** · Val: **{wc['val']}** · Test: **{wc['test']}** pencere kaydedildi.",
                            title="Ön işleme tamamlandı",
                            icon=":material/check_circle:",
                        )
                    except Exception as exc:
                        st.error(f"Ön işleme başarısız oldu: {exc}", title="Ön işleme hatası")

        if has_processed_artifacts(st.session_state.processed_dir):
            meta = load_processed_meta(st.session_state.processed_dir)
            wc = meta.get("window_counts", {})
            src_name = os.path.basename(meta.get("input_parquet", "Bilinmiyor"))
            st.markdown("**Mevcut işlenmiş tensörler**")
            st.table(
                pd.DataFrame(
                    [
                        ("Kaynak Parquet", src_name),
                        ("Pencere uzunluğu", str(meta.get("seq_len", "—"))),
                        ("Sayısal / Kategorik öznitelik", f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}"),
                        ("Train / Val / Test pencere", f"{wc.get('train', '—')} / {wc.get('val', '—')} / {wc.get('test', '—')}"),
                    ],
                    columns=["Özellik", "Değer"],
                ),
                alt="Mevcut işlenmiş tensörlerin boyut ve öznitelik özeti",
            )

with train_col:
    with st.container(border=True):
        card_header(
            "3. LSTM-Autoencoder eğitimi",
            "Yalnızca normal oturum pencereleri üzerinde Early Stopping ile eğitilir.",
            help=TERMS["reconstruction_mse"],
        )
        if not has_processed_artifacts(st.session_state.processed_dir):
            st.info(
                "Eğitim başlatmak için önce sol panelden ön işleme adımını tamamlayın.",
                title="İşlenmiş tensörler bekleniyor",
                icon=":material/info:",
            )
        else:
            with st.form("train_form"):
                t1, t2 = st.columns(2)
                with t1:
                    hidden_dim = st.number_input("Gizli boyut (hidden_dim)", min_value=8, max_value=256, value=32, step=8, help=TERMS["hidden_dim"])
                    num_layers = st.number_input("LSTM katman sayısı", min_value=1, max_value=4, value=2, help=TERMS["num_layers"])
                    dropout = st.slider("Dropout", min_value=0.0, max_value=0.5, value=0.2, step=0.05, help=TERMS["dropout"])
                    batch_size = st.number_input("Batch boyutu", min_value=8, max_value=256, value=32, step=8, help=TERMS["batch_size"])
                with t2:
                    epochs = st.number_input("Maksimum epoch", min_value=5, max_value=200, value=50, step=5, help=TERMS["epochs"])
                    lr = st.number_input("Öğrenme oranı (lr)", min_value=1e-5, max_value=1e-1, value=1e-3, format="%.5f", help=TERMS["lr"])
                    patience = st.number_input("Early stopping sabrı", min_value=2, max_value=25, value=5, help=TERMS["patience"])
                    seed = st.number_input("Rastgelelik tohumu (seed)", min_value=0, max_value=9999, value=42, help=TERMS["seed"])

                device_choice = st.segmented_control(
                    "Çalıştırma cihazı",
                    options=["auto", "cpu", "mps", "cuda"],
                    default="auto",
                    required=True,
                    help=TERMS["device"],
                )
                st.caption(
                    "Bu sistemde kullanılabilir donanım: "
                    + ", ".join(f"`{d}`" for d in available_devices())
                )

                run_train = st.form_submit_button(
                    "Modeli eğit",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                )

            if run_train:
                progress_bar = st.progress(0.0, text="Eğitim başlatılıyor...")
                status_slot = st.empty()

                def on_epoch(ep: int, total: int, tr_loss: float, va_loss: float, is_best: bool) -> None:
                    best_tag = " · en iyi ağırlık kaydedildi" if is_best else ""
                    progress_bar.progress(
                        ep / total,
                        text=f"Epoch {ep}/{total} | Train MSE: {tr_loss:.5f} | Val MSE: {va_loss:.5f}{best_tag}",
                    )

                try:
                    config = train_model(
                        data_dir=st.session_state.processed_dir,
                        output_dir=st.session_state.model_dir,
                        hidden_dim=int(hidden_dim),
                        num_layers=int(num_layers),
                        dropout=float(dropout),
                        batch_size=int(batch_size),
                        epochs=int(epochs),
                        lr=float(lr),
                        patience=int(patience),
                        seed=int(seed),
                        device_arg=str(device_choice),
                        on_epoch_end=on_epoch,
                    )
                    clear_artifact_caches()
                    progress_bar.progress(1.0, text="Eğitim tamamlandı.")
                    early_note = " (Early stopping tetiklendi)" if config["stopped_early"] else ""
                    status_slot.success(
                        f"En iyi doğrulama MSE: **{config['best_val_loss']:.5f}** "
                        f"(Epoch {config['best_epoch']}/{config['epochs_run']}){early_note}.",
                        title="Model kaydedildi",
                        icon=":material/check_circle:",
                    )
                except RuntimeError as exc:
                    progress_bar.empty()
                    status_slot.warning(
                        str(exc),
                        title="Seçilen cihaz kullanılamıyor",
                        icon=":material/memory:",
                    )
                except Exception as exc:
                    progress_bar.empty()
                    status_slot.error(f"Eğitim sırasında hata oluştu: {exc}", title="Eğitim hatası")

# --- 3. Evaluation, Overview & Anomaly Inspection ---
st.divider()

if not (has_processed_artifacts(st.session_state.processed_dir) and has_model_artifacts(st.session_state.model_dir)):
    st.info(
        "Sonuçları ve anomali analizini görmek için yukarıdan bir `.parquet` dosyası seçip "
        "**Ön işlemeyi çalıştır** ve **Modeli eğit** adımlarını tamamlayın.",
        title="Değerlendirme sonuçları henüz hazır değil",
        icon=":material/info:",
    )
    st.stop()

eval_bundle = load_evaluation_bundle(
    st.session_state.processed_dir,
    st.session_state.model_dir,
)
model_cfg = load_model_config(st.session_state.model_dir)
meta = eval_bundle["meta"]
evaluated_source = os.path.basename(meta.get("input_parquet", "Bilinmiyor"))

with st.container(border=True):
    controls = card_header(
        "4. Değerlendirme ve anomali analizi",
        f"Değerlendirilen veri: `{evaluated_source}` · Doğrulama hatalarından türetilen μ + σ·s eşiği anlık güncellenir.",
        help=TERMS["threshold_sigma"],
    )
    analysis_view = controls.segmented_control(
        "Analiz görünümü",
        options=["Genel bakış", "Anomali inceleme"],
        default="Genel bakış",
        required=True,
        label_visibility="collapsed",
        key="studio_analysis_view",
    )
    sigma = st.slider(
        "Anomali eşiği katsayısı (σ)",
        min_value=0.5,
        max_value=6.0,
        value=float(st.session_state.sigma),
        step=0.1,
        help=TERMS["threshold_sigma"],
        key="studio_sigma_slider",
    )
    st.session_state.sigma = sigma

window_df, metrics = build_test_window_table(eval_bundle, sigma=sigma)
render_kpi_metrics(metrics)

if analysis_view == "Genel bakış":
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
            key="studio_anomaly_timeline",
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

                st.table(
                    pd.DataFrame(summary_rows, columns=["Alan", "Değer"]),
                    alt="ATO olay penceresinin özet metrikleri ve oturum bağlamı",
                )
            else:
                st.warning("Test setinde ATO etiketi bulunamadı.", icon=":material/warning:")

    with right_col:
        with st.container(border=True):
            card_header(
                "Model ve eğitim kayıp eğrisi",
                f"Cihaz: `{model_cfg.get('device', 'cpu')}` · En iyi epoch: {model_cfg.get('best_epoch', '—')} · "
                f"En iyi Val MSE: {model_cfg.get('best_val_loss', 0.0):.5f}",
                help=TERMS["loss_curve"],
            )
            history = model_cfg.get("history")
            if history:
                render_loss_curve(
                    history,
                    best_epoch=model_cfg.get("best_epoch"),
                    height=260,
                    key="studio_loss_curve",
                )
            config_rows = [
                ("Gizli katman (hidden_dim)", str(model_cfg.get("hidden_dim", "—"))),
                ("LSTM katman sayısı", str(model_cfg.get("num_layers", "—"))),
                ("Dropout", str(model_cfg.get("dropout", "—"))),
                ("Sayısal / Kategorik öznitelik", f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}"),
            ]
            st.table(
                pd.DataFrame(config_rows, columns=["Parametre", "Değer"]),
                alt="LSTM-Autoencoder mimari ve eğitim parametreleri",
            )
else:
    sweep_df = compute_sigma_sweep(
        eval_bundle["test_errors"],
        eval_bundle["val_errors"],
        eval_bundle["y_test"],
    )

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
                key="studio_error_dist",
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
                key="studio_sigma_sweep",
            )

    with st.container(border=True):
        table_controls = card_header(
            "Test pencereleri tablosu",
            "Seçili durumlara göre filtrelenmiş test pencereleri ve oturum bağlamı.",
            help=TERMS["reconstruction_mse"],
        )
        sort_mode = table_controls.segmented_control(
            "Sıralama",
            options=["En yüksek MSE", "Kronolojik"],
            default="En yüksek MSE",
            required=True,
            label_visibility="collapsed",
            key="studio_sort_mode",
        )
        selected_statuses = st.pills(
            "Pencere durumu filtresi",
            options=["ATO", "False alarm", "Normal"],
            default=["ATO", "False alarm"],
            selection_mode="multi",
            help=TERMS["ato"],
            key="studio_status_pills",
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
