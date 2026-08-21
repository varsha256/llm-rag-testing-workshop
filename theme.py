"""Shared dark visual system for the workshop pages."""

import streamlit as st


def render_dark_theme() -> None:
    """Add small UI refinements on top of Streamlit's dark base theme."""
    st.markdown(
        """
        <style>
        :root {
            --qa-bg: #0B1020;
            --qa-panel: #151D33;
            --qa-panel-soft: #1C2742;
            --qa-text: #F4F7FF;
            --qa-muted: #AEB6D0;
            --qa-accent: #00FFA3;
            --qa-blue: #00B8FF;
            --qa-border: rgba(174, 182, 208, 0.18);
        }

        .stApp {
            background: var(--qa-bg);
        }

        [data-testid="stSidebar"] {
            background: #0F172A;
            border-right: 1px solid var(--qa-border);
        }

        [data-testid="stSidebar"] * {
            color: var(--qa-text);
        }

        h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
            color: var(--qa-text);
        }

        .stCaption, [data-testid="stCaptionContainer"] {
            color: var(--qa-muted) !important;
        }

        [data-testid="stExpander"] {
            background: var(--qa-panel);
            border: 1px solid var(--qa-border);
            border-radius: 10px;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: var(--qa-panel-soft);
            border: 1px dashed rgba(0, 255, 163, 0.45);
        }

        .stTextInput input, textarea, [data-baseweb="select"] > div {
            background: var(--qa-panel-soft);
            color: var(--qa-text);
            border-color: var(--qa-border);
        }

        .stButton > button, .stDownloadButton > button {
            border: 1px solid var(--qa-accent);
            color: var(--qa-accent);
            background: transparent;
            border-radius: 8px;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--qa-blue);
            color: var(--qa-blue);
            background: rgba(0, 184, 255, 0.08);
        }

        [data-testid="stMetric"] {
            background: var(--qa-panel);
            border: 1px solid var(--qa-border);
            border-radius: 10px;
            padding: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
