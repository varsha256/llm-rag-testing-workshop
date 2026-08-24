"""Shared workshop footer rendered on every Streamlit page."""

import streamlit as st


def render_footer() -> None:
    st.markdown(
        """
        <style>
        .footer-container {
            border: 1px solid var(--qa-border);
            border-radius: 10px;
            background: rgba(30, 41, 59, 0.72);
            color: var(--qa-muted);
            font-size: 14px;
            line-height: 1.65;
            margin-top: 18px;
            padding: 16px 14px;
        }
        .footer-container p { margin: 0 0 10px; }
        .footer-container p:last-child { margin-bottom: 0; }
        .footer-link {
            color: var(--qa-accent) !important;
            text-decoration: none !important;
            font-size: 13px;
            font-weight: 600;
        }
        .footer-link:hover {
            text-decoration: underline !important;
            color: #93C5FD !important;
        }
        </style>

        <div class="footer-container">
            <p>Built with ⚡ by <span class="footer-link">Varsha Yadav</span><br>Staff SDET &amp; Test Architect</p>
            <p>
                <a class="footer-link" href="https://www.linkedin.com/in/varsha-yadav-1b63375a/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
                &nbsp;·&nbsp;
                <a class="footer-link" href="https://www.youtube.com/@QAStack/videos" target="_blank" rel="noopener noreferrer">YouTube</a>
            </p>
            <p>
                <a class="footer-link" href="mailto:varsha.y675423@gmail.com">varsha.y675423@gmail.com</a>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
