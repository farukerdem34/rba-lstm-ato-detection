from __future__ import annotations

import streamlit as st


def inject_global_css() -> None:
    """Inject restrained motion + polish CSS once per session."""
    if st.session_state.get("_global_css_injected"):
        return
    st.html(
        """
        <style>
        @keyframes rba-pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.45; }
        }
        .rba-live-pill { animation: rba-pulse 2s ease-in-out infinite; }
        @media (prefers-reduced-motion: reduce) {
            .rba-live-pill { animation: none; }
        }
        code, .stCode { font-family: 'JetBrains Mono', monospace; }
        </style>
        """,
        unsafe_allow_javascript=False,
    )
    st.session_state["_global_css_injected"] = True
