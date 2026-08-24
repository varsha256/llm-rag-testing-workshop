"""Shared dark visual system for the workshop pages."""

import streamlit as st


def render_dark_theme() -> None:
    """Add small UI refinements on top of Streamlit's dark base theme."""
    st.markdown(
        """
        <style>
        :root {
            --qa-bg: #0B1120;
            --qa-panel: #111827;
            --qa-panel-soft: #1E293B;
            --qa-text: #F8FAFC;
            --qa-muted: #94A3B8;
            --qa-accent: #3B82F6;
            --qa-accent-soft: #6366F1;
            --qa-border: #374151;
        }

        .stApp {
            background: var(--qa-bg);
        }

        .block-container {
            max-width: 1440px;
            padding: 2rem clamp(1rem, 4vw, 3rem) 3rem;
        }

        /* -------------------------------------------------------------
           SIDEBAR STYLING & CONTAINER CLEANUP
        ------------------------------------------------------------- */
        [data-testid="stSidebar"] {
            background: #0F172A;
            border-right: 1px solid var(--qa-border);
        }

        [data-testid="stSidebarNav"] {
            padding: 16px;
        }

        [data-testid="stSidebarNav"] a {
            border-radius: 8px;
            padding-left: 12px;
            padding-right: 12px;
            margin: 2px 0;
        }

        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: #334155;
            color: #F8FAFC;
        }

        [data-testid="stSidebar"] * {
            color: var(--qa-text);
        }

        /* Remove default Streamlit wrapper borders and random box cards */
        [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stSidebar"] [data-testid="stElementContainer"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }

        /* Target explicit containers (st.container(border=True)) for clean card grouping */
        [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"][data-border="true"] {
            background: var(--qa-panel-soft) !important;
            border: 1px solid #334155 !important;
            border-radius: 8px !important;
            padding: 16px !important;
            margin-bottom: 16px !important;
        }

        /* Full-width sidebar buttons */
        [data-testid="stSidebar"] .stButton > button, 
        [data-testid="stSidebar"] .stDownloadButton > button {
            width: 100%;
        }

        /* -------------------------------------------------------------
           TYPOGRAPHY & MAIN ELEMENTS
        ------------------------------------------------------------- */
        h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
            color: var(--qa-text);
        }

        .qa-app-header {
            border-bottom: 1px solid var(--qa-border);
            margin-bottom: 2rem;
            padding-bottom: 1.2rem;
        }

        .qa-brand-lockup {
            align-items: center;
            display: flex;
            gap: 16px;
        }

        .qa-brand-logo {
            display: block;
            height: 56px;
            object-fit: contain;
            width: 112px;
        }

        .qa-brand-logo--empty {
            align-items: center;
            background: var(--qa-accent);
            border-radius: 8px;
            color: white;
            display: flex;
            font-size: 24px;
            font-weight: 800;
            justify-content: center;
        }

        .qa-brand-copy h1 {
            font-size: clamp(1.7rem, 3vw, 2.55rem);
            letter-spacing: 0;
            line-height: 1.1;
            margin: 0;
        }

        .qa-brand-copy p {
            color: var(--qa-muted);
            font-size: 0.95rem;
            margin: 7px 0 0;
        }

        .qa-section-heading {
            align-items: center;
            border-bottom: 1px solid #1E293B;
            border-top: 1px solid #1E293B;
            color: var(--qa-text);
            display: flex;
            font-size: 1.35rem;
            font-weight: 700;
            gap: 10px;
            margin: 0 0 0.85rem;
            padding: 0.8rem 0;
        }

        .block-container hr {
            border-color: #1E293B;
            margin-left: 0;
            margin-right: 0;
            max-width: 1440px;
            width: 100%;
        }

        .qa-section-kicker {
            color: #93C5FD;
            font-size: 0.75rem;
            font-weight: 800;
            letter-spacing: 0.08em;
        }

        .stCaption, [data-testid="stCaptionContainer"] {
            color: var(--qa-muted) !important;
        }

        [data-testid="stExpander"] {
            background: var(--qa-panel);
            border: 1px solid var(--qa-border);
            border-radius: 8px;
        }

        [data-testid="stAppViewContainer"] [data-testid="stVerticalBlockBorderWrapper"] {
            background: transparent;
            border: 0;
            border-radius: 0;
            box-shadow: none;
            padding: 1rem 0;
        }

        /* -------------------------------------------------------------
           FILE UPLOADER CLEANUPS
        ------------------------------------------------------------- */
        [data-testid="stAlert"] {
            background: rgba(59, 130, 246, 0.08);
            border: 0;
            box-shadow: none;
        }

        [data-testid="stFileUploader"] + [data-testid="stAlert"] {
            background: transparent;
            border: 0;
            color: var(--qa-muted);
            font-size: 0.82rem;
            padding: 0.25rem 0 0;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: #1E293B;
            border: 1px dashed #334155;
            border-radius: 8px;
            min-height: 0;
            padding: 0.7rem 1rem !important;
        }

        [data-testid="stFileUploaderDropzoneInstructions"] {
            padding: 0;
        }

        /* -------------------------------------------------------------
           CHAT INPUT STYLING (SINGLE SEAMLESS RECTANGLE)
        ------------------------------------------------------------- */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            margin: 0 auto !important;
            max-width: 1440px !important;
        }

        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            border-radius: 8px !important;
            padding: 4px 10px !important;
            box-shadow: none !important;
        }

        [data-testid="stChatInput"] [data-baseweb="base-input"]:focus-within {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.22) !important;
        }

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] [data-baseweb="textarea"] {
            background-color: transparent !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
        }

        [data-testid="stChatInput"] textarea:focus {
            outline: none !important;
            box-shadow: none !important;
        }

        /* -------------------------------------------------------------
           GENERIC INPUTS, BUTTONS & METRICS
        ------------------------------------------------------------- */
        .stTextInput input, textarea, [data-baseweb="select"] > div {
            background: var(--qa-panel-soft);
            color: var(--qa-text);
            border-color: var(--qa-border);
        }

        .stButton > button, .stDownloadButton > button {
            background: var(--qa-accent);
            border: 1px solid var(--qa-accent);
            color: #FFFFFF;
            border-radius: 8px;
            font-weight: 650;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            background: var(--qa-accent-soft);
            border-color: var(--qa-accent-soft);
            color: #FFFFFF;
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