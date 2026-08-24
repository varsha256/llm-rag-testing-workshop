"""Workshop landing page for the Streamlit multipage application."""

import streamlit as st

from footer import render_footer
from header import render_header
from theme import render_dark_theme


st.set_page_config(
    page_title="QA Stack LLM Workshop",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_dark_theme()
render_header()

st.title("LLM Testing & RAG-Based Testing")
st.subheader("Hands-on workshop workspace")
st.write(
    "Use the modules in the left sidebar to build a knowledge base, test a RAG "
    "application, and inspect evaluation results."
)

st.divider()

left, right = st.columns(2)
with left:
    st.markdown("### 1. Playground")
    st.write(
        "Upload TXT knowledge-base files to Pinecone, ask questions, inspect the "
        "retrieved context, and save exchanges to a test dataset."
    )
with right:
    st.markdown("### 2. Evaluation Dashboard")
    st.write(
        "Upload a RAG test-set CSV, run the evaluation pipeline, compare aggregate "
        "quality signals, and audit failing rows."
    )

st.info("Select **1_Playground** or **2_Evaluation** from the left sidebar to begin.")

st.markdown("### Workshop flow")
st.markdown(
    "1. Add source documents in **1_Playground**.\n"
    "2. Ask questions and save useful examples to `rag_test_set.csv`.\n"
    "3. Upload that CSV in **2_Evaluation**.\n"
    "4. Run the evaluation and investigate rows below the quality threshold."
)

st.caption("Credentials are read from Streamlit secrets and are never displayed in this landing page.")
render_footer()
