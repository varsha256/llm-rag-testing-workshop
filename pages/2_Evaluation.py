"""Multipage entry point for the RAG evaluation dashboard."""

# The existing implementation owns its page configuration and evaluation state.
# This wrapper keeps the migration small while sharing Streamlit's session state.
from app_evaluation import main


main()
