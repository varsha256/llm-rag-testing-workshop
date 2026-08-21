"""Shared workshop footer rendered on every Streamlit page."""

import streamlit as st


def render_footer() -> None:
    st.markdown("---")
    st.markdown(
        """
        <style>
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .footer-container {
            text-align: center;
            color: #AEB6D0;
            font-size: 14px;
            line-height: 1.8;
            margin-top: 20px;
            padding-bottom: 30px;
        }
        .footer-link {
            color: #00FFA3 !important;
            text-decoration: none !important;
            font-weight: 600;
        }
        .footer-link:hover {
            text-decoration: underline !important;
            color: #00b8ff !important;
        }
        </style>

        <div class="footer-container">
            <p>Built with ⚡ by <span style="color: #00FFA3; font-weight: 600;">Varsha Yadav</span> | Staff SDET &amp; Test Architect</p>
            <p>
                <a class="footer-link" href="https://www.linkedin.com/in/varsha-yadav-1b63375a/" target="_blank" rel="noopener noreferrer">🔗 Connect on LinkedIn</a>
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <a class="footer-link" href="https://www.youtube.com/@QAStack/videos" target="_blank" rel="noopener noreferrer">▶️ Watch on YouTube</a>
            </p>
            <p style="font-size: 13px; color: #767F9D;">
                Have feedback or feature requests? Reach out at <a class="footer-link" href="mailto:varsha.y675423@gmail.com">varsha.y675423@gmail.com</a>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
