"""Shared workshop header rendered on every Streamlit page."""

from pathlib import Path

import streamlit as st


def render_header() -> None:
    logo_path = Path(__file__).resolve().parent / "assets" / "qa_stack_logo.png"
    if logo_path.exists():
        st.image(str(logo_path), width=120)
    else:
        st.caption("Add your logo at `assets/qa_stack_logo.png` to display it here.")
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">
            <h1 style="font-size: 42px; font-weight: 800; color: #FFFFFF; margin-bottom: 5px;">QA Stack LLM Workshop Demo</h1>
            <p style="font-size: 16px; color: #AEB6D0; letter-spacing: 0.5px;">AI Chat Bot Application Demo</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
