"""Main entry point for the RBA-LSTM behavioral Account Takeover detection demo."""

import streamlit as st

from utils.ui import init_shared_state, render_workspace_sidebar

st.set_page_config(layout="wide")

init_shared_state()

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Genel bakış",
            icon=":material/shield:",
            help=(
                "Eğitilmiş LSTM-Autoencoder modelinin ATO tespit performansı, "
                "dengesiz sınıf metrikleri ve etkileşimli anomali zaman çizelgesi."
            ),
        ),
        st.Page(
            "app_pages/data_explorer.py",
            title="Veri keşfi",
            icon=":material/database:",
            help=(
                "RBA veri setinden tekil kullanıcı çıkarımı, kronolojik oturum "
                "incelemesi ve sızıntısız nedensel öznitelik önizlemesi."
            ),
        ),
        st.Page(
            "app_pages/training_lab.py",
            title="Eğitim laboratuvarı",
            icon=":material/model_training:",
            help=(
                "Kayan pencere ön işleme parametrelerini ayarlayın ve canlı "
                "kayıp takibiyle LSTM-Autoencoder modelini eğitin."
            ),
        ),
        st.Page(
            "app_pages/anomaly_inspector.py",
            title="Anomali inceleme",
            icon=":material/troubleshoot:",
            help=(
                "Sigma eşiği duyarlılık analizi, doğrulama ve test hata dağılımı "
                "karşılaştırması ve işaretlenen pencerelerin ayrıntılı incelemesi."
            ),
        ),
    ],
    position="top",
)

render_workspace_sidebar()

st.title(page.title, icon=page.icon)
page.run()
