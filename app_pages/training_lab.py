"""Interactive preprocessing and LSTM-Autoencoder training lab."""

import os

import pandas as pd
import streamlit as st

from src.preprocess import run_preprocessing
from src.train import available_devices, train_model
from utils.artifacts import (
    clear_artifact_caches,
    has_model_artifacts,
    has_processed_artifacts,
    load_model_config,
    load_processed_meta,
)
from utils.charts import render_loss_curve
from utils.glossary import TERMS
from utils.ui import card_header

st.caption(
    "Sızıntısız kayan pencere tensörlerini üretin ve normal oturumlar üzerinde "
    "LSTM-Autoencoder modelini canlı kayıp takibiyle eğitin."
)

selected_parquet = st.session_state.selected_parquet

prep_col, train_col = st.columns(2)

with prep_col:
    with st.container(border=True):
        card_header(
            "1. Ön işleme ve pencereleme",
            "StandardScaler ve kategorik sözlük yalnızca Train setinde fit edilir.",
            help=TERMS["data_leakage"],
        )
        if not selected_parquet or not os.path.isfile(selected_parquet):
            st.info(
                "Ön işleme çalıştırmak için önce **Veri keşfi** sayfasından bir kullanıcı çıkarın.",
                title="Kullanıcı Parquet dosyası gerekli",
                icon=":material/info:",
            )
        else:
            st.caption(f"Girdi dosyası: `{selected_parquet}`")
            with st.form("preprocess_form"):
                c1, c2 = st.columns(2)
                with c1:
                    seq_len = st.number_input("Pencere uzunluğu (seq_len)", min_value=3, max_value=50, value=10, help=TERMS["seq_len"])
                    train_ratio = st.slider("Train oranı", min_value=0.5, max_value=0.9, value=0.8, step=0.05, help=TERMS["train_ratio"])
                    fail_window = st.number_input("Başarısız giriş penceresi", min_value=2, max_value=20, value=5, help=TERMS["fail_window"])
                with c2:
                    test_buffer = st.number_input("Test tamponu (test_buffer)", min_value=10, max_value=200, value=30, help=TERMS["test_buffer"])
                    fast_switch_sec = st.number_input("Hızlı ülke değişimi (sn)", min_value=300, max_value=86400, value=7200, step=300, help=TERMS["fast_switch_sec"])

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
            st.markdown("**Mevcut işlenmiş tensörler**")
            st.table(
                pd.DataFrame(
                    [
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
            "2. LSTM-Autoencoder eğitimi",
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

if has_model_artifacts(st.session_state.model_dir):
    mcfg = load_model_config(st.session_state.model_dir)
    history = mcfg.get("history")
    if history:
        with st.container(border=True):
            card_header(
                "Eğitim ve doğrulama kayıp eğrisi",
                f"Cihaz: `{mcfg.get('device', 'cpu')}` · En iyi epoch: {mcfg.get('best_epoch', '—')} · "
                f"En iyi Val MSE: {mcfg.get('best_val_loss', 0.0):.5f}",
                help=TERMS["loss_curve"],
            )
            render_loss_curve(
                history,
                best_epoch=mcfg.get("best_epoch"),
                key="training_lab_loss_curve",
            )
