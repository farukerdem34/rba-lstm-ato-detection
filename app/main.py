"""Main entry point for the RBA-LSTM behavioral Account Takeover detection demo."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from app.utils.ui import init_shared_state, render_workspace_sidebar

st.set_page_config(layout="wide")

init_shared_state()

page = st.navigation(
    [
        st.Page(
            "app_pages/model_studio.py",
            title="Model ve analiz",
            icon=":material/shield:",
            help=(
                "data/ klasöründen Parquet seçin, ön işleme ve LSTM-Autoencoder eğitimini "
                "çalıştırın, ATO tespit metriklerini ve anomali incelemesini tek ekranda yönetin."
            ),
        ),
        st.Page(
            "app_pages/data_explorer.py",
            title="Veri keşfi",
            icon=":material/database:",
            help=(
                "RBA veri setinden tekil kullanıcı çıkarımı, sentetik kullanıcı üretimi, "
                "kronolojik oturum incelemesi ve sızıntısız nedensel öznitelik önizlemesi."
            ),
        ),
    ],
    position="top",
)

render_workspace_sidebar()

st.title(page.title, icon=page.icon)
page.run()
