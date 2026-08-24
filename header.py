"""Shared workshop header rendered on every Streamlit page."""

import base64
from pathlib import Path

import streamlit as st


def render_header() -> None:
    logo_path = Path(__file__).resolve().parent / "assets" / "qa_stack_logo.png"
    if logo_path.exists():
        logo_data = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo = f'<img class="qa-brand-logo" src="data:image/png;base64,{logo_data}" alt="QA Stack logo">'
    else:
        logo = '<div class="qa-brand-logo qa-brand-logo--empty">QA</div>'
    st.markdown(
        f"""
        <header class="qa-app-header">
            <div class="qa-brand-lockup">
                {logo}
                <div class="qa-brand-copy">
                    <h1>QA Stack LLM Workshop</h1>
                    <p>Enterprise RAG Evaluation &amp; Security Testing Suite</p>
                </div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )
