"""Data exploration and single-user extraction page."""

import os

import numpy as np
import polars as pl
import streamlit as st

from core.extract import (
    extract_user_sessions,
    resolve_csv_path,
)
from core.preprocess import compute_split_indices
from core.synthetic import (
    SCENARIO_CHOICES,
    SYNTHESIZER_CHOICES,
    generate_synthetic_user,
    load_sdv_report,
)
from app.utils.artifacts import (
    clear_artifact_caches,
    detect_local_csv,
    discover_parquet_files,
    load_all_user_ids,
    load_candidate_users,
    load_engineered_features,
    load_user_parquet,
)
from app.utils.charts import render_split_breakdown
from app.utils.glossary import TERMS
from app.utils.ui import card_header, render_parquet_selector

st.caption(
    "RBA veri setinden tekil kullanıcı çıkarın, kronolojik oturum geçmişini ve "
    "sızıntısız nedensel öznitelikleri inceleyin."
)

SCENARIO_LABELS = {
    "impossible_travel": "İmkânsız seyahat (hızlı ülke + cihaz değişimi)",
    "credential_stuffing": "Credential stuffing (ardışık başarısız denemeler + ATO)",
    "new_device_night": "Gece yabancı cihaz / ASN girişi",
    "bot_takeover": "Bot / otomasyon ele geçirme (Headless/script UA + hızlı denemeler)",
    "session_hijack": "Oturum kaçırma (kısa sürede farklı ASN + tarayıcı ailesi)",
}

SYNTHESIZER_LABELS = {
    "gaussian_copula": "SDV GaussianCopula (Hızlı + CAG kısıtlı — Önerilen)",
    "ctgan": "SDV CTGAN (Derin GAN + CAG kısıtlı)",
    "tvae": "SDV TVAE (Varyasyonel Otokodlayıcı + CAG kısıtlı)",
    "par": "SDV PAR (Ardışık / Sequential derin model)",
    "heuristic": "Hafif kural tabanlı (SDV olmadan hızlı önizleme)",
}

local_csv = detect_local_csv()

with st.container(border=True):
    controls = card_header(
        "Kullanıcı verisi kaynağı",
        "RBA CSV'den gerçek kullanıcı çıkarın veya gerçekçi sentetik kullanıcı verisi üretin.",
        help=TERMS["synthetic_data"],
    )
    source_mode = controls.segmented_control(
        "Veri kaynağı modu",
        options=["RBA CSV'den çıkar", "Sentetik veri üret"],
        default="RBA CSV'den çıkar",
        required=True,
        label_visibility="collapsed",
        key="explorer_source_mode",
    )

    if source_mode == "RBA CSV'den çıkar":
        st.caption(
            f"Yerel CSV: `{local_csv}`" if local_csv else "Yerel CSV bulunamadı; gerektiğinde Kaggle üzerinden indirilir."
        )
        with st.form("extract_user_form"):
            col1, col2, col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
            with col1:
                user_id_str = st.text_input(
                    "Hedef User ID",
                    value="",
                    placeholder="Boş bırakın (öneri), User ID veya 'random' / 'rastgele'",
                    help=(
                        "Sayısal bir User ID girin. Boş bırakırsanız en aktif ATO içeren 10 kullanıcı önerilir. "
                        "'random' veya 'rastgele' yazarsanız veri setindeki tüm kullanıcılar arasından rastgele biri çıkarılır."
                    ),
                )
            with col2:
                csv_override = st.text_input(
                    "CSV yolu (isteğe bağlı)",
                    value=local_csv or "",
                    placeholder="rba-data/rba-dataset.csv",
                )
            with col3:
                extract_submitted = st.form_submit_button(
                    "Kullanıcıyı çıkar",
                    type="primary",
                    icon=":material/download:",
                    width="stretch",
                )

        if extract_submitted:
            raw_input = user_id_str.strip()
            try:
                csv_path = resolve_csv_path(csv_override.strip() or None)
                if not raw_input:
                    suggested_df = load_candidate_users(csv_path, min_logins=100, top_k=10)
                    st.session_state.candidate_users_df = suggested_df
                    st.info(
                        "Hedef User ID boş bırakıldığı için en az 100 oturuma ve ATO olayına sahip "
                        "en aktif 10 kullanıcı aşağıda önerildi. Bir User ID seçip çıkarabilirsiniz.",
                        title="Önerilen kullanıcı ID'leri",
                        icon=":material/person_search:",
                    )
                else:
                    if raw_input.lower() in {"random", "rastgele"}:
                        all_user_ids = load_all_user_ids(csv_path)
                        if all_user_ids.size == 0:
                            raise ValueError("CSV dosyasında geçerli bir User ID bulunamadı.")
                        target_uid = int(np.random.default_rng().choice(all_user_ids))
                        mode_note = " (tüm kullanıcılar arasından rastgele seçildi)"
                    else:
                        try:
                            target_uid = int(raw_input)
                        except ValueError as parse_err:
                            raise ValueError(
                                f"Geçersiz User ID: '{raw_input}'. Sayısal bir User ID girin, "
                                "öneri için boş bırakın veya 'random' / 'rastgele' yazın."
                            ) from parse_err
                        mode_note = ""

                    with st.spinner(f"Kullanıcı {target_uid} oturumları çıkarılıyor..."):
                        user_df, out_path = extract_user_sessions(
                            csv_path,
                            target_uid,
                            output_dir=st.session_state.data_dir,
                        )
                    clear_artifact_caches()
                    st.session_state.selected_parquet = out_path
                    st.session_state.last_extract_notice = (
                        f"Kullanıcı `{target_uid}`{mode_note} için **{user_df.height:,}** oturum "
                        f"`{out_path}` konumuna kaydedildi."
                    )
                    st.rerun()
            except Exception as exc:
                st.error(f"Kullanıcı çıkarımı başarısız oldu: {exc}", title="Çıkarım hatası")

        if "candidate_users_df" in st.session_state:
            st.markdown("**Önerilen aday kullanıcılar**", help=TERMS["ato"])
            st.dataframe(
                st.session_state.candidate_users_df,
                hide_index=True,
                alt="ATO içeren en aktif aday kullanıcı listesi",
            )

        scan_exp = st.expander(
            "Özel filtreyle aday kullanıcıları tara",
            icon=":material/person_search:",
            on_change="rerun",
        )
        if scan_exp.open:
            with scan_exp:
                st.caption(
                    "Uyarı: Ham RBA CSV (~9 GB) taraması ilk çalıştırmada disk hızına bağlı olarak 10–30 saniye sürebilir."
                )
                c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
                with c1:
                    min_logins = st.number_input("Minimum oturum", min_value=50, max_value=5000, value=100, step=50)
                with c2:
                    top_k = st.number_input("Listelenecek kullanıcı", min_value=3, max_value=30, value=10, step=1)
                with c3:
                    scan_clicked = st.button("CSV'yi tara", icon=":material/search:", width="stretch")

                if scan_clicked:
                    try:
                        csv_path = resolve_csv_path(csv_override.strip() or None)
                        st.session_state.candidate_users_df = load_candidate_users(
                            csv_path, min_logins=int(min_logins), top_k=int(top_k)
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Tarama başarısız oldu: {exc}", title="Tarama hatası")
    else:
        existing_parquets = discover_parquet_files(st.session_state.data_dir)
        ref_options = [None, *existing_parquets]
        with st.form("synthetic_user_form"):
            m1, m2 = st.columns(2)
            with m1:
                synth_model = st.selectbox(
                    "SDV üretici modeli",
                    options=list(SYNTHESIZER_CHOICES),
                    format_func=lambda k: SYNTHESIZER_LABELS[k],
                    help=TERMS["sdv_synthesizer"],
                )
            with m2:
                synth_ref = st.selectbox(
                    "Referans kullanıcı Parquet (isteğe bağlı)",
                    options=ref_options,
                    format_func=lambda p: "Bağımsız çok-modlu kişi profili" if p is None else os.path.basename(p),
                    help=TERMS["sdv_reference"],
                )

            s1, s2, s3 = st.columns(3)
            with s1:
                synth_logins = st.number_input("Oturum sayısı", min_value=100, max_value=2000, value=400, step=50)
                synth_uid = st.text_input(
                    "Sentetik User ID (isteğe bağlı)",
                    value="",
                    placeholder="Boş bırakılırsa otomatik üretilir",
                )
                synth_epochs = st.number_input(
                    "SDV epoch (CTGAN/TVAE/PAR)",
                    min_value=10,
                    max_value=300,
                    value=40,
                    step=10,
                )
            with s2:
                synth_scenario = st.selectbox(
                    "ATO senaryosu",
                    options=list(SCENARIO_CHOICES),
                    format_func=lambda k: SCENARIO_LABELS[k],
                    help=TERMS["ato_scenario"],
                )
                synth_ato_pos = st.slider(
                    "ATO konumu (zaman çizelgesi oranı)",
                    min_value=0.45,
                    max_value=0.85,
                    value=0.75,
                    step=0.05,
                )
                synth_eval = st.checkbox(
                    "SDV kalite & tanısal raporu hesapla",
                    value=True,
                    help=TERMS["sdv_quality_report"],
                )
            with s3:
                synth_noise = st.slider(
                    "Doğal değişkenlik (gürültü)",
                    min_value=0.0,
                    max_value=0.25,
                    value=0.05,
                    step=0.01,
                    help=TERMS["noise_level"],
                )
                synth_seed = st.number_input("Rastgelelik tohumu (seed)", min_value=0, max_value=9999, value=42, help=TERMS["seed"])

            synth_submitted = st.form_submit_button(
                "SDV ile sentetik kullanıcı üret",
                type="primary",
                icon=":material/science:",
                width="stretch",
            )

        if synth_submitted:
            try:
                parsed_uid = int(synth_uid.strip()) if synth_uid.strip() else None
                with st.spinner(f"SDV ({synth_model}) normal davranış dağılımını öğrenip sentetik oturumlar üretiyor..."):
                    synth_df, out_path = generate_synthetic_user(
                        user_id=parsed_uid,
                        num_logins=int(synth_logins),
                        ato_position=float(synth_ato_pos),
                        scenario=str(synth_scenario),
                        noise_level=float(synth_noise),
                        seed=int(synth_seed),
                        output_dir=st.session_state.data_dir,
                        synthesizer=str(synth_model),
                        reference_parquet=synth_ref,
                        epochs=int(synth_epochs),
                        evaluate=bool(synth_eval),
                    )
                clear_artifact_caches()
                st.session_state.selected_parquet = out_path
                rep = load_sdv_report(out_path)
                qual_note = (
                    f" · SDV Kalite: **%{rep['overall_quality_pct']:.1f}** · Tanısal: **%{rep['diagnostic_pct']:.1f}**"
                    if rep and "overall_quality_pct" in rep
                    else ""
                )
                st.session_state.last_extract_notice = (
                    f"Sentetik kullanıcı verisi (**{synth_df.height:,}** oturum, model: `{synth_model}`, "
                    f"senaryo: `{synth_scenario}`{qual_note}) `{out_path}` konumuna kaydedildi."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Sentetik veri üretimi başarısız oldu: {exc}", title="Üretim hatası")

    if st.session_state.get("last_extract_notice"):
        st.success(
            st.session_state.pop("last_extract_notice"),
            title="Veri hazır",
            icon=":material/check_circle:",
        )

with st.container(border=True):
    card_header(
        "Mevcut kullanıcı verisini incele (`data/`)",
        "Çıkarılmış veya sentetik olarak üretilmiş bir `.parquet` dosyasını seçip oturumlarını inceleyin.",
    )
    selected_parquet = render_parquet_selector(key="explorer_parquet_select")

if not selected_parquet or not os.path.isfile(selected_parquet):
    st.info(
        "İncelemek için yukarıdan mevcut bir `.parquet` dosyası seçin, RBA CSV'den bir kullanıcı çıkarın "
        "(boş bırakarak öneri alabilir veya `rastgele` yazabilirsiniz) ya da **Sentetik veri üret** sekmesini kullanın.",
        title="Henüz seçili kullanıcı verisi yok",
        icon=":material/info:",
    )
    st.stop()

raw_df = load_user_parquet(selected_parquet)
feat_df = load_engineered_features(selected_parquet)

total_sessions = raw_df.height
ato_count = int(raw_df["Is Account Takeover"].cast(pl.Int64).sum())
success_rate = float(raw_df["Login Successful"].cast(pl.Float64).mean() * 100.0)
unique_countries = int(raw_df["Country"].n_unique())
unique_asns = int(raw_df["ASN"].n_unique())

with st.grid(4, gap="medium"):
    st.metric("Toplam oturum", f"{total_sessions:,}", border=True, height="stretch")
    st.metric("ATO olayı", f"{ato_count}", help=TERMS["ato"], border=True, height="stretch")
    st.metric("Başarılı giriş oranı", f"%{success_rate:.1f}", border=True, height="stretch")
    st.metric("Benzersiz ülke / ASN", f"{unique_countries} / {unique_asns}", help=TERMS["asn"], border=True, height="stretch")

sdv_report = load_sdv_report(selected_parquet)
if sdv_report:
    with st.container(border=True):
        card_header(
            "SDV sentetik veri kalite ve tanısal raporu",
            f"Üretici: `{sdv_report.get('synthesizer', '—')}` · Referans: `{sdv_report.get('reference_source', '—')}` · "
            f"Senaryo: `{sdv_report.get('scenario', '—')}`",
            badge=":green-badge[:material/verified: SDV 2.2]",
            help=TERMS["sdv_quality_report"],
        )
        if "overall_quality_pct" in sdv_report:
            with st.grid(4, gap="medium"):
                st.metric("Genel SDV kalitesi", f"%{sdv_report['overall_quality_pct']:.1f}", border=True, height="stretch")
                st.metric("Sütun şekilleri", f"%{sdv_report['column_shapes_pct']:.1f}", border=True, height="stretch")
                st.metric("Sütun çifti trendleri", f"%{sdv_report['column_pair_trends_pct']:.1f}", border=True, height="stretch")
                st.metric("Tanısal geçerlilik", f"%{sdv_report['diagnostic_pct']:.1f}", border=True, height="stretch")
        if sdv_report.get("cag_constraints"):
            st.caption("CAG Kısıtları: " + " · ".join(f"`{c}`" for c in sdv_report["cag_constraints"]))

with st.container(border=True):
    card_header(
        "Kronolojik bölünme önizlemesi",
        "Train ve Validation yalnızca normal (ATO == 0) oturumları içerir; ATO öncesi tampon Test setine ayrılır.",
        help=TERMS["chronological_split"],
    )
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        preview_seq = st.number_input("Pencere uzunluğu (seq_len)", min_value=3, max_value=50, value=10, help=TERMS["seq_len"])
    with sc2:
        preview_buffer = st.number_input(
            "Test tamponu (test_buffer ≥ seq_len)",
            min_value=int(preview_seq),
            max_value=200,
            value=max(30, int(preview_seq)),
            help=TERMS["test_buffer"],
        )
    with sc3:
        preview_ratio = st.slider("Train oranı", min_value=0.5, max_value=0.9, value=0.8, step=0.05, help=TERMS["train_ratio"])

    try:
        splits = compute_split_indices(
            feat_df,
            seq_len=int(preview_seq),
            train_ratio=float(preview_ratio),
            test_buffer=int(preview_buffer),
        )
        train_rows = splits["train_end_idx"]
        val_rows = splits["val_end_idx"] - splits["train_end_idx"]
        test_rows = splits["total_rows"] - splits["val_end_idx"]
        render_split_breakdown(train_rows, val_rows, test_rows, key="explorer_split_bar")
        if splits.get("adapted"):
            st.caption(
                "Not: Oturum geçmişi seçili `seq_len` / `test_buffer` değerlerinden kısa olduğu için "
                "ön işlemede uyarlamalı bölünme ve pencere dolgusu (padding) uygulanacaktır."
            )
    except ValueError as exc:
        st.warning(str(exc), icon=":material/warning:")

with st.container(border=True):
    controls = card_header(
        "Oturum ve öznitelik tablosu",
        f"Dosya: `{os.path.basename(selected_parquet)}`",
        help=TERMS["causal_features"],
    )
    table_mode = controls.segmented_control(
        "Tablo görünümü",
        options=["Ham oturumlar", "Nedensel öznitelikler", "Yalnızca ATO satırları"],
        default="Ham oturumlar",
        required=True,
        label_visibility="collapsed",
        key="explorer_table_mode",
    )

    if table_mode == "Ham oturumlar":
        st.dataframe(
            raw_df.to_pandas(),
            hide_index=True,
            height=380,
            alt="Seçili kullanıcının kronolojik ham oturum kayıtları",
        )
    elif table_mode == "Nedensel öznitelikler":
        causal_cols = [
            c
            for c in feat_df.columns
            if c in ("Login Timestamp", "Country", "ASN", "Device Type", "Is Account Takeover", "is_weekend", "causal_hour_zscore", "is_legacy_or_auto_ua")
            or c.startswith(("hour_", "weekday_", "log_time", "country_", "asn_", "device_", "prev_", "fast_", "recent_", "is_new_", "hist_freq_", "login_count_", "failed_count_", "distinct_"))
        ]
        st.dataframe(
            feat_df.select(causal_cols).to_pandas(),
            hide_index=True,
            height=380,
            alt="Geçmişe dönük olarak hesaplanmış nedensel davranışsal öznitelikler",
        )
    else:
        ato_only = raw_df.filter(pl.col("Is Account Takeover").cast(pl.Int8) == 1).to_pandas()
        st.dataframe(
            ato_only,
            hide_index=True,
            alt="Seçili kullanıcıya ait gerçek ATO oturum kayıtları",
        )
