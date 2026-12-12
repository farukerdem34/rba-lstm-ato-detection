"""Unified workspace: Parquet selection, preprocessing, LSTM training, and anomaly analysis."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    artifact_dirs_for_parquet,
    build_test_window_table,
    clear_artifact_caches,
    clear_model_artifacts,
    compute_sigma_sweep,
    discover_parquet_files,
    has_model_artifacts,
    has_processed_artifacts,
    load_evaluation_bundle,
    load_model_config,
    load_processed_meta,
)
from app.utils.charts import (
    render_anomaly_timeline,
    render_error_distribution,
    render_loss_curve,
    render_sigma_sensitivity,
)
from app.utils.glossary import TERMS
from app.utils.ui import card_header, render_kpi_metrics, render_parquet_selector
from core.autotune import (
    find_optimal_sigma,
    suggest_preprocess_params,
    tune_model_hyperparams,
)
from core.evaluate import ModelCompatibilityError
from core.preprocess import run_preprocessing
from core.train import available_devices, train_model

_FORM_DEFAULTS = {
    "prep_seq_len": 10,
    "prep_train_ratio": 0.80,
    "prep_fail_window": 5,
    "prep_test_buffer": 30,
    "prep_fast_switch_sec": 7200,
    "train_hidden_dim": 32,
    "train_num_layers": 2,
    "train_dropout": 0.20,
    "train_batch_size": 32,
    "train_epochs": 50,
    "train_lr": 1e-3,
    "train_patience": 5,
    "train_seed": 42,
    "train_device": "auto",
    "train_rnn_type": "lstm",
    "train_grad_clip": 1.0,
    "train_noise_std": 0.0,
    "train_use_lr_scheduler": True,
}

_SCORING_LABELS = {
    "mse": "MSE (Skaler)",
    "mahalanobis": "Mahalanobis (Çok değişkenli)",
}

_DECISION_LABELS = {
    "sigma": "Sigma (2σ / σ / 4.5σ)",
    "percentile": "Yüzdelik (%90 / %98 / %99.5)",
}

_SIGMA_METHOD_LABELS = {
    "validation_quantile": "Doğrulama yüzdeliği (sızıntısız)",
    "test_far_constrained": "Test duyarlılık (FAR kısıtlı analiz)",
}


def _init_studio_state() -> None:
    """Apply queued auto-tune updates and seed default form values before widget creation."""
    pending_updates = st.session_state.pop("_pending_studio_updates", None)
    if isinstance(pending_updates, dict):
        for k, v in pending_updates.items():
            st.session_state[k] = v

    for k, v in _FORM_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_preprocess_card(
    selected_parquet: str,
    processed_dir: str,
    model_dir: str,
) -> None:
    """Render leakage-free preprocessing auto-suggest, form, and processed tensor summary."""
    with st.container(border=True):
        card_header(
            "2. Ön işleme ve pencereleme",
            "StandardScaler ve kategorik sözlük yalnızca Train setinde fit edilir.",
            help=TERMS["data_leakage"],
        )
        st.caption(f"Seçili girdi: `{selected_parquet}`")

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover("Otomatik sınırlar", icon=":material/tune:"):
                b_seq = st.slider("seq_len aralığı", 3, 40, (5, 20), key="bound_seq_len")
                b_buf = st.slider("test_buffer aralığı", 10, 150, (15, 60), key="bound_test_buffer")
                b_ratio = st.slider("train_ratio aralığı", 0.50, 0.90, (0.65, 0.85), step=0.05, key="bound_train_ratio")
                b_fail = st.slider("fail_window aralığı", 2, 20, (3, 10), key="bound_fail_window")
                b_fast = st.slider("fast_switch_sec aralığı (sn)", 600, 28800, (1800, 14400), step=300, key="bound_fast_switch")
                b_min_val = st.number_input("Minimum doğrulama penceresi", min_value=5, max_value=100, value=15, key="bound_min_val")

            auto_prep_clicked = st.button(
                "Parametreleri otomatik bul",
                icon=":material/auto_fix_high:",
                help=TERMS["auto_preprocess"],
                key="btn_auto_preprocess",
            )

        if auto_prep_clicked:
            try:
                suggested, summary = suggest_preprocess_params(
                    selected_parquet,
                    seq_len_min=int(b_seq[0]),
                    seq_len_max=int(b_seq[1]),
                    buffer_min=int(b_buf[0]),
                    buffer_max=int(b_buf[1]),
                    train_ratio_min=float(b_ratio[0]),
                    train_ratio_max=float(b_ratio[1]),
                    fail_window_min=int(b_fail[0]),
                    fail_window_max=int(b_fail[1]),
                    fast_switch_min=int(b_fast[0]),
                    fast_switch_max=int(b_fast[1]),
                    min_val_windows=int(b_min_val),
                )
                st.session_state._pending_studio_updates = {
                    "prep_seq_len": suggested["seq_len"],
                    "prep_test_buffer": suggested["test_buffer"],
                    "prep_train_ratio": suggested["train_ratio"],
                    "prep_fail_window": suggested["fail_window"],
                    "prep_fast_switch_sec": suggested["fast_switch_sec"],
                }
                st.session_state.auto_prep_notice = summary
                st.rerun()
            except Exception as exc:
                st.error(f"Otomatik ön işleme önerisi başarısız oldu: {exc}", title="Otomasyon hatası")

        if st.session_state.get("auto_prep_notice"):
            st.info(
                st.session_state.pop("auto_prep_notice"),
                title="Ön işleme parametreleri güncellendi",
                icon=":material/auto_fix_high:",
            )

        with st.form("preprocess_form"):
            c1, c2 = st.columns(2)
            with c1:
                seq_len = st.number_input(
                    "Pencere uzunluğu (seq_len)",
                    min_value=3,
                    max_value=50,
                    key="prep_seq_len",
                    help=TERMS["seq_len"],
                )
                train_ratio = st.slider(
                    "Train oranı",
                    min_value=0.5,
                    max_value=0.9,
                    step=0.05,
                    key="prep_train_ratio",
                    help=TERMS["train_ratio"],
                )
                fail_window = st.number_input(
                    "Başarısız giriş penceresi",
                    min_value=2,
                    max_value=20,
                    key="prep_fail_window",
                    help=TERMS["fail_window"],
                )
            with c2:
                test_buffer = st.number_input(
                    "Test tamponu (test_buffer)",
                    min_value=10,
                    max_value=200,
                    key="prep_test_buffer",
                    help=TERMS["test_buffer"],
                )
                fast_switch_sec = st.number_input(
                    "Hızlı ülke değişimi (sn)",
                    min_value=300,
                    max_value=86400,
                    step=300,
                    key="prep_fast_switch_sec",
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
                            output_dir=processed_dir,
                            seq_len=int(seq_len),
                            train_ratio=float(train_ratio),
                            test_buffer=int(test_buffer),
                            fail_window=int(fail_window),
                            fast_switch_sec=int(fast_switch_sec),
                        )
                    cleared_stale = clear_model_artifacts(model_dir)
                    clear_artifact_caches()
                    wc = meta["window_counts"]
                    adapted_note = (
                        " Kısa oturum geçmişi nedeniyle uyarlamalı bölünme ve pencere dolgusu (padding) uygulandı."
                        if meta.get("splits", {}).get("adapted")
                        else ""
                    )
                    stale_note = (
                        " Önceki model yeni tensörlerle uyumsuz olmaması için temizlendi; lütfen modeli yeniden eğitin."
                        if cleared_stale
                        else ""
                    )
                    st.success(
                        f"Train: **{wc['train']}** · Val: **{wc['val']}** · Test: **{wc['test']}** pencere kaydedildi.{adapted_note}{stale_note}",
                        title="Ön işleme tamamlandı",
                        icon=":material/check_circle:",
                    )
                except Exception as exc:
                    st.error(f"Ön işleme başarısız oldu: {exc}", title="Ön işleme hatası")

        if has_processed_artifacts(processed_dir):
            meta = load_processed_meta(processed_dir)
            wc = meta.get("window_counts", {})
            src_name = os.path.basename(meta.get("input_parquet", "Bilinmiyor"))
            st.markdown("**Bu kullanıcı için işlenmiş tensörler**")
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
                alt="Seçili kullanıcıya ait işlenmiş tensörlerin boyut ve öznitelik özeti",
            )


def _render_training_card(processed_dir: str, model_dir: str) -> None:
    """Render hyperparameter search and LSTM/GRU-Autoencoder training controls."""
    with st.container(border=True):
        card_header(
            "3. LSTM-Autoencoder eğitimi",
            "Yalnızca normal oturum pencereleri üzerinde Early Stopping ile eğitilir.",
            help=TERMS["reconstruction_mse"],
        )
        if not has_processed_artifacts(processed_dir):
            st.info(
                "Eğitim başlatmak için önce sol panelden **Ön işlemeyi çalıştır** adımını tamamlayın.",
                title="İşlenmiş tensörler bekleniyor",
                icon=":material/info:",
            )
            return

        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover("Arama sınırları", icon=":material/tune:"):
                t_hidden = st.pills(
                    "Gizli boyut adayları (hidden_dim)",
                    options=[16, 32, 64, 128],
                    default=[16, 32, 64],
                    selection_mode="multi",
                    key="tune_hidden_dims",
                )
                t_layers = st.pills(
                    "LSTM katman adayları",
                    options=[1, 2, 3],
                    default=[1, 2],
                    selection_mode="multi",
                    key="tune_num_layers",
                )
                t_drop = st.slider(
                    "Dropout aralığı",
                    min_value=0.0,
                    max_value=0.5,
                    value=(0.1, 0.3),
                    step=0.05,
                    key="tune_dropout_range",
                )
                t_lrs = st.pills(
                    "Öğrenme oranı adayları (lr)",
                    options=[0.0005, 0.001, 0.003, 0.005],
                    default=[0.0005, 0.001, 0.003],
                    selection_mode="multi",
                    key="tune_lrs",
                )
                t_batches = st.pills(
                    "Batch boyutu adayları",
                    options=[16, 32, 64],
                    default=[16, 32],
                    selection_mode="multi",
                    key="tune_batches",
                )
                t_rnn_types = st.pills(
                    "RNN omurgası adayları",
                    options=["lstm", "gru"],
                    default=["lstm"],
                    selection_mode="multi",
                    key="tune_rnn_types",
                )
                t_noise_stds = st.pills(
                    "Denoising gürültü adayları (noise_std)",
                    options=[0.0, 0.05, 0.1],
                    default=[0.0],
                    selection_mode="multi",
                    key="tune_noise_stds",
                )
                tc1, tc2 = st.columns(2)
                with tc1:
                    t_trials = st.number_input("Maksimum deneme", min_value=2, max_value=24, value=6, key="tune_max_trials")
                with tc2:
                    t_epochs = st.number_input("Deneme başına epoch", min_value=5, max_value=50, value=15, key="tune_epochs")

            auto_train_clicked = st.button(
                "Hiperparametreleri otomatik bul",
                icon=":material/auto_fix_high:",
                help=TERMS["auto_train"],
                key="btn_auto_train",
            )

        if auto_train_clicked:
            tune_bar = st.progress(0.0, text="Hiperparametre araması başlatılıyor...")
            tune_status = st.empty()

            def on_trial(idx: int, total: int, rec: dict, is_best: bool) -> None:
                tag = " · en iyi" if is_best else ""
                tune_bar.progress(
                    idx / total,
                    text=(
                        f"Deneme {idx}/{total} | h={rec['hidden_dim']}, L={rec['num_layers']}, "
                        f"lr={rec['lr']} -> Val MSE: {rec['best_val_mse']:.5f}{tag}"
                    ),
                )

            try:
                best_hp, trials = tune_model_hyperparams(
                    data_dir=processed_dir,
                    hidden_dims=list(t_hidden) if t_hidden else [16, 32, 64],
                    num_layers_options=list(t_layers) if t_layers else [1, 2],
                    dropout_min=float(t_drop[0]),
                    dropout_max=float(t_drop[1]),
                    lr_options=list(t_lrs) if t_lrs else [5e-4, 1e-3, 3e-3],
                    batch_sizes=list(t_batches) if t_batches else [16, 32],
                    rnn_types=list(t_rnn_types) if t_rnn_types else ["lstm"],
                    noise_std_options=[float(x) for x in t_noise_stds] if t_noise_stds else [0.0],
                    grad_clip=float(st.session_state.train_grad_clip),
                    max_trials=int(t_trials),
                    tune_epochs=int(t_epochs),
                    patience=min(4, int(t_epochs)),
                    seed=int(st.session_state.train_seed),
                    device_arg=str(st.session_state.train_device),
                    on_trial_end=on_trial,
                )
                tune_bar.empty()
                st.session_state._pending_studio_updates = {
                    "train_rnn_type": best_hp["rnn_type"],
                    "train_hidden_dim": best_hp["hidden_dim"],
                    "train_num_layers": best_hp["num_layers"],
                    "train_dropout": best_hp["dropout"],
                    "train_lr": best_hp["lr"],
                    "train_batch_size": best_hp["batch_size"],
                    "train_noise_std": best_hp["noise_std"],
                }
                st.session_state.tune_trials_df = pd.DataFrame(trials)
                st.session_state.auto_train_notice = (
                    f"{len(trials)} deneme arasından en düşük doğrulama MSE (**{trials[0]['best_val_mse']:.5f}**) "
                    f"ile `rnn_type={best_hp['rnn_type']}`, `hidden_dim={best_hp['hidden_dim']}`, "
                    f"`num_layers={best_hp['num_layers']}`, `dropout={best_hp['dropout']}`, "
                    f"`lr={best_hp['lr']}`, `batch_size={best_hp['batch_size']}`, `noise_std={best_hp['noise_std']}` seçildi."
                )
                st.rerun()
            except RuntimeError as exc:
                tune_bar.empty()
                tune_status.warning(str(exc), title="Seçilen cihaz kullanılamıyor", icon=":material/memory:")
            except Exception as exc:
                tune_bar.empty()
                tune_status.error(f"Otomatik arama başarısız oldu: {exc}", title="Otomasyon hatası")

        if st.session_state.get("auto_train_notice"):
            st.info(
                st.session_state.pop("auto_train_notice"),
                title="En iyi eğitim parametreleri forma aktarıldı",
                icon=":material/auto_fix_high:",
            )

        if "tune_trials_df" in st.session_state:
            trials_exp = st.expander("Son hiperparametre arama denemeleri", on_change="rerun")
            if trials_exp.open:
                with trials_exp:
                    st.dataframe(
                        st.session_state.tune_trials_df,
                        hide_index=True,
                        alt="Hiperparametre arama denemeleri ve doğrulama MSE skorları",
                    )

        with st.form("train_form"):
            rnn_type = st.segmented_control(
                "RNN omurgası",
                options=["lstm", "gru"],
                format_func=lambda v: v.upper(),
                required=True,
                key="train_rnn_type",
                help=TERMS["rnn_type"],
            )
            t1, t2 = st.columns(2)
            with t1:
                hidden_dim = st.number_input("Gizli boyut (hidden_dim)", min_value=8, max_value=256, step=8, key="train_hidden_dim", help=TERMS["hidden_dim"])
                num_layers = st.number_input("Katman sayısı", min_value=1, max_value=4, key="train_num_layers", help=TERMS["num_layers"])
                dropout = st.slider("Dropout", min_value=0.0, max_value=0.5, step=0.05, key="train_dropout", help=TERMS["dropout"])
                batch_size = st.number_input("Batch boyutu", min_value=8, max_value=256, step=8, key="train_batch_size", help=TERMS["batch_size"])
                grad_clip = st.number_input("Gradyan kırpma (grad_clip)", min_value=0.0, max_value=10.0, step=0.5, key="train_grad_clip", help=TERMS["grad_clip"])
            with t2:
                epochs = st.number_input("Maksimum epoch", min_value=5, max_value=200, step=5, key="train_epochs", help=TERMS["epochs"])
                lr = st.number_input("Öğrenme oranı (lr)", min_value=1e-5, max_value=1e-1, format="%.5f", key="train_lr", help=TERMS["lr"])
                patience = st.number_input("Early stopping sabrı", min_value=2, max_value=25, key="train_patience", help=TERMS["patience"])
                seed = st.number_input("Rastgelelik tohumu (seed)", min_value=0, max_value=9999, key="train_seed", help=TERMS["seed"])
                noise_std = st.number_input("Denoising gürültü (noise_std)", min_value=0.0, max_value=0.5, step=0.01, format="%.2f", key="train_noise_std", help=TERMS["noise_std"])

            use_lr_scheduler = st.checkbox(
                "Adaptif öğrenme oranı (ReduceLROnPlateau)",
                key="train_use_lr_scheduler",
            )

            device_choice = st.segmented_control(
                "Çalıştırma cihazı",
                options=["auto", "cpu", "mps", "cuda"],
                required=True,
                key="train_device",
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
                    data_dir=processed_dir,
                    output_dir=model_dir,
                    hidden_dim=int(hidden_dim),
                    num_layers=int(num_layers),
                    dropout=float(dropout),
                    batch_size=int(batch_size),
                    epochs=int(epochs),
                    lr=float(lr),
                    patience=int(patience),
                    seed=int(seed),
                    device_arg=str(device_choice),
                    rnn_type=str(rnn_type),
                    grad_clip=float(grad_clip),
                    noise_std=float(noise_std),
                    use_lr_scheduler=bool(use_lr_scheduler),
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


def _render_evaluation_section(
    selected_parquet: str,
    processed_dir: str,
    model_dir: str,
) -> None:
    """Render evaluation controls, KPIs, anomaly plots, and filterable test-window table."""
    if not (has_processed_artifacts(processed_dir) and has_model_artifacts(model_dir)):
        st.info(
            f"`{os.path.basename(selected_parquet)}` için henüz eğitilmiş model yok. "
            "Sonuçları ve anomali grafiklerini görmek için yukarıdan **Ön işlemeyi çalıştır** ve **Modeli eğit** adımlarını tamamlayın.",
            title="Bu kullanıcı için model henüz eğitilmedi",
            icon=":material/info:",
        )
        return

    has_maha = os.path.isfile(os.path.join(model_dir, "val_error_stats.npz"))
    scoring_options = ["mse", "mahalanobis"] if has_maha else ["mse"]

    model_cfg = load_model_config(model_dir)
    meta = load_processed_meta(processed_dir)
    evaluated_source = os.path.basename(meta.get("input_parquet", "Bilinmiyor"))

    with st.container(border=True):
        controls = card_header(
            "4. Değerlendirme ve anomali analizi",
            f"Değerlendirilen veri: `{evaluated_source}` · Doğrulama hatalarından türetilen eşik ve 4 kademeli RBA kararı anlık güncellenir.",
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

        mode_c1, mode_c2, mode_c3 = st.columns([2, 2, 1.5], vertical_alignment="center")
        with mode_c1:
            scoring_mode = st.segmented_control(
                "Skorlama modu",
                options=scoring_options,
                default="mse",
                format_func=lambda k: _SCORING_LABELS[k],
                required=True,
                key="studio_scoring_mode",
                help=TERMS["scoring_mode"],
            )
        with mode_c2:
            decision_mode = st.segmented_control(
                "RBA karar eşik modu",
                options=list(_DECISION_LABELS.keys()),
                default="sigma",
                format_func=lambda k: _DECISION_LABELS[k],
                required=True,
                key="studio_decision_mode",
                help=TERMS["rba_decision"],
            )
        with mode_c3:
            enable_rule_escalation = st.toggle(
                "Kural eskalasyonu",
                value=True,
                key="studio_rule_escalation",
                help=TERMS["rba_decision"],
            )

        if not has_maha:
            st.caption("Not: Mahalanobis skorlamasını etkinleştirmek için modeli güncel sürümle bir kez yeniden eğitin.")

        try:
            eval_bundle = load_evaluation_bundle(processed_dir, model_dir, scoring_mode=str(scoring_mode))
        except ModelCompatibilityError as exc:
            st.warning(
                str(exc),
                title="Kayıtlı model işlenmiş veriyle uyumsuz",
                icon=":material/warning:",
            )
            return

        sig_col, btn_col = st.columns([3, 2], vertical_alignment="bottom")
        with sig_col:
            sigma = st.slider(
                "Anomali eşiği katsayısı (σ)",
                min_value=0.5,
                max_value=20.0,
                value=float(st.session_state.sigma),
                step=0.1,
                help=TERMS["threshold_sigma"],
                key="studio_sigma_slider",
            )
            st.session_state.sigma = sigma
        with btn_col:
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
                with st.popover("Eşik sınırları", icon=":material/tune:"):
                    s_method = st.segmented_control(
                        "Eşik bulma yöntemi",
                        options=list(_SIGMA_METHOD_LABELS.keys()),
                        default="validation_quantile",
                        format_func=lambda k: _SIGMA_METHOD_LABELS[k],
                        required=True,
                        key="bound_sigma_method",
                    )
                    s_bounds = st.slider(
                        "Sigma (σ) aralığı",
                        min_value=0.5,
                        max_value=20.0,
                        value=(1.0, 10.0),
                        step=0.1,
                        key="bound_sigma_range",
                    )
                    s_target_far = st.slider(
                        "Hedef yanlış alarm üst sınırı (FAR %)",
                        min_value=1.0,
                        max_value=20.0,
                        value=5.0,
                        step=0.5,
                        key="bound_sigma_far",
                    )
                auto_sigma_clicked = st.button(
                    "Eşiği otomatik bul",
                    icon=":material/auto_fix_high:",
                    help=TERMS["auto_sigma"],
                    key="btn_auto_sigma",
                )

        if auto_sigma_clicked:
            try:
                best_sigma, sigma_summary = find_optimal_sigma(
                    eval_bundle["val_errors"],
                    eval_bundle["test_errors"],
                    eval_bundle["y_test"],
                    method=str(s_method),
                    sigma_min=float(s_bounds[0]),
                    sigma_max=float(s_bounds[1]),
                    sigma_step=0.1,
                    target_far=float(s_target_far) / 100.0,
                )
                st.session_state._pending_studio_updates = {
                    "sigma": best_sigma,
                    "studio_sigma_slider": best_sigma,
                }
                st.session_state.auto_sigma_notice = sigma_summary
                st.rerun()
            except Exception as exc:
                st.error(f"Otomatik eşik hesaplanamadı: {exc}", title="Eşik otomasyon hatası")

        if st.session_state.get("auto_sigma_notice"):
            st.info(
                st.session_state.pop("auto_sigma_notice"),
                title="Anomali eşiği güncellendi",
                icon=":material/auto_fix_high:",
            )

    window_df, metrics = build_test_window_table(
        eval_bundle,
        sigma=sigma,
        processed_dir=processed_dir,
        decision_mode=str(decision_mode),
        enable_rule_escalation=bool(enable_rule_escalation),
    )
    render_kpi_metrics(metrics)

    tsum = metrics["tier_summary"]
    st.markdown(
        f"**RBA Karar Dağılımı:** "
        f":green-badge[ALLOW: {tsum['ALLOW']}] "
        f":blue-badge[MFA: {tsum['MFA']}] "
        f":orange-badge[ALERT: {tsum['ALERT']}] "
        f":red-badge[BLOCK: {tsum['BLOCK']}] "
        f":gray-badge[Kural eskalasyonu: {tsum['escalated']}]",
        help=TERMS["rba_decision"],
    )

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
                scoring_mode=str(scoring_mode),
                key="studio_anomaly_timeline",
            )

        left_col, right_col = st.columns(2)
        with left_col:
            with st.container(border=True):
                card_header(
                    "ATO olayı özeti",
                    "Test setindeki en yüksek skorlu gerçek hesap ele geçirme penceresi.",
                    help=TERMS["ato"],
                )
                if metrics["ato_idx"] is not None:
                    ato_row = window_df.loc[window_df["window_idx"] == metrics["ato_idx"]].iloc[0]
                    ato_dec = metrics["decisions"][metrics["ato_idx"]]
                    ato_reasons = metrics["explanations"][metrics["ato_idx"]]
                    ratio = metrics["ato_score"] / max(metrics["val_mean"], 1e-9)
                    score_label = "Mahalanobis skoru" if scoring_mode == "mahalanobis" else "Yeniden yapılandırma MSE"
                    summary_rows = [
                        ("ATO pencere indeksi", str(metrics["ato_idx"])),
                        (score_label, f"{metrics['ato_score']:.5f}"),
                        ("Anomali yüzdeliği", f"%{metrics['ato_percentile'] * 100:.1f}"),
                        ("Doğrulama ortalamasına oranı", f"{ratio:.2f}×"),
                        ("Sıralama (Rank)", f"{metrics['rank']} / {metrics['total_windows']}"),
                        ("RBA kararı", f"{ato_dec['tier_label']} (ML: {ato_dec['ml_tier']})"),
                        ("Eşik kararı", "Alarm üretildi (Eşik aşıldı)" if metrics["detected"] else "Kaçırıldı (Eşik altında)"),
                    ]
                    if ato_dec["triggered_rules"]:
                        summary_rows.append(("Tetiklenen kurallar", "; ".join(ato_dec["triggered_rules"])))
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
                    st.markdown("**Başlıca Anomali Nedenleri (Top-3)**", help=TERMS["explainability"])
                    st.table(
                        pd.DataFrame(
                            [
                                (r["reason"], r["feature"], f"%{r['share_pct']:.1f}")
                                for r in ato_reasons
                            ],
                            columns=["Açıklama", "Özellik", "Hata Katkısı"],
                        ),
                        alt="ATO penceresinde anomali skoruna en yüksek katkıyı yapan ilk 3 özellik",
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
                    ("RNN omurgası", str(model_cfg.get("rnn_type", "lstm")).upper()),
                    ("Gizli katman (hidden_dim)", str(model_cfg.get("hidden_dim", "—"))),
                    ("Katman sayısı", str(model_cfg.get("num_layers", "—"))),
                    ("Dropout", str(model_cfg.get("dropout", "—"))),
                    ("Gradyan kırpma / Gürültü", f"{model_cfg.get('grad_clip', 0.0)} / {model_cfg.get('noise_std', 0.0)}"),
                    ("Sayısal / Kategorik öznitelik", f"{len(meta['num_cols'])} / {len(meta['cat_cols'])}"),
                ]
                st.table(
                    pd.DataFrame(config_rows, columns=["Parametre", "Değer"]),
                    alt="LSTM-Autoencoder mimari ve eğitim parametreleri",
                )
    else:
        left_col, right_col = st.columns(2)
        with left_col:
            with st.container(border=True):
                card_header(
                    "Doğrulama vs. Test hata dağılımı",
                    "Normal doğrulama pencereleri ile test pencerelerinin anomali skoru histogramı.",
                    help=TERMS["error_distribution"],
                )
                render_error_distribution(
                    eval_bundle["val_errors"],
                    eval_bundle["test_errors"],
                    threshold=metrics["threshold"],
                    scoring_mode=str(scoring_mode),
                    key="studio_error_dist",
                )

        with right_col:
            with st.container(border=True):
                sweep_ctrl = card_header(
                    "Sigma (σ) eşiği duyarlılık analizi",
                    "Yanlış alarm oranı (FAR) ile ATO tespit başarısı arasındaki denge.",
                    help=TERMS["sweep_sampling"],
                )
                sweep_sampling = sweep_ctrl.segmented_control(
                    "Tarama ölçeği",
                    options=["linear", "log"],
                    default="linear",
                    format_func=lambda v: "Doğrusal" if v == "linear" else "Logaritmik",
                    required=True,
                    label_visibility="collapsed",
                    key="studio_sweep_sampling",
                )
                sweep_df = compute_sigma_sweep(
                    eval_bundle["test_errors"],
                    eval_bundle["val_errors"],
                    eval_bundle["y_test"],
                    sampling=str(sweep_sampling),
                    sigma_max=max(6.0, float(sigma), float(s_bounds[1])),
                )
                render_sigma_sensitivity(
                    sweep_df,
                    current_sigma=sigma,
                    key="studio_sigma_sweep",
                )

        with st.container(border=True):
            table_controls = card_header(
                "Test pencereleri tablosu",
                "Seçili durumlara ve RBA kademelerine göre filtrelenmiş test pencereleri, nedenleri ve oturum bağlamı.",
                help=TERMS["explainability"],
            )
            sort_mode = table_controls.segmented_control(
                "Sıralama",
                options=["En yüksek skor", "Kronolojik"],
                default="En yüksek skor",
                required=True,
                label_visibility="collapsed",
                key="studio_sort_mode",
            )
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                selected_statuses = st.pills(
                    "Pencere durumu filtresi",
                    options=["ATO", "False alarm", "Normal"],
                    default=["ATO", "False alarm"],
                    selection_mode="multi",
                    help=TERMS["ato"],
                    key="studio_status_pills",
                )
            with f_col2:
                selected_tiers = st.pills(
                    "RBA kademesi filtresi",
                    options=["ALLOW", "MFA", "ALERT", "BLOCK"],
                    default=["ALLOW", "MFA", "ALERT", "BLOCK"],
                    selection_mode="multi",
                    help=TERMS["rba_decision"],
                    key="studio_tier_pills",
                )

            filtered_df = window_df.copy()
            if selected_statuses:
                filtered_df = filtered_df[filtered_df["status"].isin(selected_statuses)]
            if selected_tiers:
                filtered_df = filtered_df[filtered_df["rba_tier"].isin(selected_tiers)]

            if sort_mode == "En yüksek skor":
                filtered_df = filtered_df.sort_values("score", ascending=False)
            else:
                filtered_df = filtered_df.sort_values("window_idx", ascending=True)

            st.dataframe(
                filtered_df,
                hide_index=True,
                height=380,
                alt="Filtrelenmiş test pencereleri, anomali skorları ve oturum detayları",
            )

            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Filtrelenmiş tabloyu CSV olarak indir",
                data=csv_bytes,
                file_name=f"rba_lstm_test_windows_sigma_{sigma:.1f}.csv",
                mime="text/csv",
                icon=":material/download:",
            )


def main() -> None:
    _init_studio_state()

    st.caption(
        "`data/` klasöründen bir kullanıcı Parquet dosyası seçin, sızıntısız ön işleme ve "
        "LSTM-Autoencoder eğitimini çalıştırın, ardından ATO tespit sonuçlarını aynı ekranda inceleyin."
    )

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
            st.stop()

        selected_parquet = render_parquet_selector(key="studio_parquet_select")

    if not selected_parquet or not os.path.isfile(selected_parquet):
        st.info(
            "Ön işleme, model eğitimi ve anomali analizini başlatmak için yukarıdan `data/` "
            "klasöründeki bir `.parquet` dosyasını seçin.",
            title="Kullanıcı Parquet dosyası seçilmedi",
            icon=":material/info:",
        )
        st.stop()

    processed_dir, model_dir = artifact_dirs_for_parquet(selected_parquet)
    assert processed_dir is not None and model_dir is not None

    prep_col, train_col = st.columns(2)
    with prep_col:
        _render_preprocess_card(selected_parquet, processed_dir, model_dir)
    with train_col:
        _render_training_card(processed_dir, model_dir)

    st.divider()
    _render_evaluation_section(selected_parquet, processed_dir, model_dir)


main()
