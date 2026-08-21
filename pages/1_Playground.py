"""Multipage entry point for the Pinecone RAG playground."""

# The existing implementation owns its page configuration, client setup, and
# session-state initialization. Keeping this file as a thin entry point avoids
# duplicating that logic and preserves state across native page navigation.
from app_playground import main


main()
