"""Data exploration and single-user extraction page."""

import os

import polars as pl
import streamlit as st

from src.extract_user import (
    extract_user_sessions,
    resolve_csv_path,
)
from src.preprocess import compute_split_indices
from utils.artifacts import (
    clear_artifact_caches,
    detect_local_csv,
    load_candidate_users,
    load_engineered_features,
    load_user_parquet,
)
from utils.charts import render_split_breakdown
from utils.glossary import TERMS
from utils.ui import card_header

st.caption(
    "RBA veri setinden tekil kullanıcı çıkarın, kronolojik oturum geçmişini ve "
    "sızıntısız nedensel öznitelikleri inceleyin."
)

local_csv = detect_local_csv()

with st.container(border=True):
    card_header(
        "Tekil kullanıcı çıkarımı",
        f"Yerel CSV: `{local_csv}`" if local_csv else "Yerel CSV bulunamadı; gerektiğinde Kaggle üzerinden indirilir.",
    )
    with st.form("extract_user_form"):
        col1, col2, col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        with col1:
            user_id_str = st.text_input(
                "Hedef User ID",
                value="7470558100220665624",
                placeholder="Boş bırakın (öneri) veya 'random' / 'rastgele'",
                help=(
                    "Sayısal bir User ID girin. Boş bırakırsanız en aktif ATO içeren 10 kullanıcı önerilir. "
                    "'random' veya 'rastgele' yazarsanız uygun kullanıcılar arasından rastgele biri çıkarılır."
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
                    candidates_df = load_candidate_users(csv_path, min_logins=100, top_k=None)
                    if candidates_df.empty:
                        raise ValueError("En az 100 oturuma ve ATO olayına sahip uygun kullanıcı bulunamadı.")
                    target_uid = int(candidates_df["User ID"].sample(n=1).iloc[0])
                    mode_note = " (rastgele seçildi)"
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

    if st.session_state.get("last_extract_notice"):
        st.success(
            st.session_state.pop("last_extract_notice"),
            title="Çıkarım tamamlandı",
            icon=":material/check_circle:",
        )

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

selected_parquet = st.session_state.selected_parquet
if not selected_parquet or not os.path.isfile(selected_parquet):
    st.info(
        "İncelemek için yukarıdaki formdan bir kullanıcı çıkarın (varsayılan `7470558100220665624`) "
        "veya `data/` klasörüne bir kullanıcı `.parquet` dosyası yerleştirin.",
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
            if c in ("Login Timestamp", "Country", "ASN", "Device Type", "Is Account Takeover")
            or c.startswith(("hour_", "weekday_", "log_time", "country_", "asn_", "device_", "prev_", "fast_", "recent_", "is_new_", "hist_freq_"))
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
