"""Streamlit RAG Knowledge Base Manager backed by Pinecone Cloud.

The app keeps chat and evaluation state in the Streamlit session while the
knowledge-base vectors and source text live in the configured Pinecone index.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Iterator

import pandas as pd
import streamlit as st
from openai import OpenAI
from pinecone import Pinecone

from footer import render_footer
from header import render_header
from theme import render_dark_theme
from src.semantic_chunking import chunk_for_embedding, parse_document


DATASET_COLUMNS = ["question", "contexts", "answer", "ground_truth"]
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5
UPSERT_BATCH_SIZE = 100
LOGGER = logging.getLogger(__name__)


def initialise_state() -> None:
    """Create session values once; Streamlit reruns this script on interaction."""
    defaults: dict[str, Any] = {
        "chat_history": [],
        "test_dataset": pd.DataFrame(columns=DATASET_COLUMNS),
        "last_exchange": None,
        "processed_uploads": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def initialise_clients(openai_api_key: str, pinecone_api_key: str, index_name: str):
    """Build authenticated clients from Streamlit secrets, once per session."""
    openai_client = OpenAI(api_key=openai_api_key)
    pinecone_client = Pinecone(api_key=pinecone_api_key)
    return openai_client, pinecone_client.Index(index_name)


def load_clients():
    """Read credentials only from Streamlit's secrets manager."""
    try:
        openai_api_key = st.secrets["OPENAI_API_KEY"]
        pinecone_api_key = st.secrets["PINECONE_API_KEY"]
        index_name = st.secrets["PINECONE_INDEX_NAME"]
    except KeyError as error:
        st.error(f"Missing Streamlit secret: {error.args[0]}")
        st.info("Add the required values to `.streamlit/secrets.toml` before starting the app.")
        render_footer()
        st.stop()
    return initialise_clients(openai_api_key, pinecone_api_key, index_name)


def embed_texts(openai_client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Generate OpenAI embeddings in one request for the uploaded chunks."""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def make_vector_id(filename: str, chunk_number: int, chunk: str) -> str:
    digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:12]
    return f"{filename}-{chunk_number}-{digest}"


def build_vector_records(source: str, semantic_chunks: list[Any], vectors: list[list[float]]) -> list[dict[str, Any]]:
    """Create and validate deterministic Pinecone records from rule chunks."""
    if len(semantic_chunks) != len(vectors):
        raise ValueError("Each semantic chunk must have exactly one embedding")
    records = []
    chunk_ids = set()
    for number, (semantic_chunk, embedding) in enumerate(zip(semantic_chunks, vectors), start=1):
        metadata = {
            "chunk_id": semantic_chunk.chunk_id,
            "source": source,
            "text": semantic_chunk.text,
        }
        if not metadata["text"].strip():
            raise ValueError(f"Chunk {metadata['chunk_id']} has empty text")
        if metadata["chunk_id"] in chunk_ids:
            raise ValueError(f"Duplicate chunk ID: {metadata['chunk_id']}")
        if any(value is None for value in metadata.values()):
            raise ValueError(f"Chunk {metadata['chunk_id']} contains null metadata")
        chunk_ids.add(metadata["chunk_id"])
        record = {"id": make_vector_id(source, number, semantic_chunk.text), "values": embedding, "metadata": metadata}
        LOGGER.info("Chunk ID: %s | Chunk Text: %s | Metadata: %s", metadata["chunk_id"], metadata["text"], metadata)
        records.append(record)
    return records


def ingest_file(uploaded_file: Any, openai_client: OpenAI, index: Any) -> int:
    """Parse, embed, format, and batch-upsert atomic rules into Pinecone."""
    raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace").strip()
    if not raw_text:
        raise ValueError(f"{uploaded_file.name} contains no readable text.")

    semantic_chunks = parse_document(raw_text, source=uploaded_file.name)
    if not semantic_chunks:
        raise ValueError("No semantic business rules were found in the uploaded file.")
    chunks = [chunk_for_embedding(chunk) for chunk in semantic_chunks]
    vectors = embed_texts(openai_client, chunks)
    records = build_vector_records(uploaded_file.name, semantic_chunks, vectors)
    for start in range(0, len(records), UPSERT_BATCH_SIZE):
        index.upsert(vectors=records[start : start + UPSERT_BATCH_SIZE])
    return len(records)


def extract_match(match: Any) -> dict[str, Any]:
    """Normalize Pinecone's object or dictionary response shapes."""
    if isinstance(match, dict):
        metadata = match.get("metadata") or {}
        parsed = {
            "id": match.get("id", ""),
            "score": match.get("score", 0),
            "text": metadata.get("text", ""),
            "source": metadata.get("source", ""),
        }
    else:
        metadata = getattr(match, "metadata", {}) or {}
        parsed = {
            "id": getattr(match, "id", ""),
            "score": getattr(match, "score", 0),
            "text": metadata.get("text", ""),
            "source": metadata.get("source", ""),
        }
    parsed.update({key: value for key, value in metadata.items() if key != "text"})
    return parsed


def retrieve(question: str, openai_client: OpenAI, index: Any, metadata_filter: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Embed a question and retrieve the highest-scoring Pinecone matches."""
    embedding = embed_texts(openai_client, [question])[0]
    query_options = {"vector": embedding, "top_k": TOP_K, "include_metadata": True}
    if metadata_filter:
        query_options["filter"] = metadata_filter
    result = index.query(**query_options)
    matches = []
    for match in result.matches:
        parsed = extract_match(match)
        if parsed["text"]:
            matches.append(parsed)
    LOGGER.info(
        "Query: %s\nRetrieved chunks:\n%s",
        question,
        "\n".join(
            f"{number}. chunk_id: {match.get('chunk_id', match['id'])} | similarity_score: {match['score']:.4f} | "
            f"source: {match.get('source', '')} | text: {match['text']}"
            for number, match in enumerate(matches, start=1)
        ),
    )
    return matches


def stream_answer(question: str, contexts: list[dict[str, Any]], openai_client: OpenAI) -> Iterator[str]:
    """Yield a grounded answer from an OpenAI streaming chat completion."""
    context_text = "\n\n".join(item["text"] for item in contexts)
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        stream=True,
        messages=[
            {
                "role": "system",
                "content": "Answer only from the supplied context. If the context is insufficient, say you do not have enough information in the knowledge base.",
            },
            {"role": "user", "content": f"Retrieved context:\n{context_text}\n\nQuestion: {question}"},
        ],
    )
    for event in response:
        content = event.choices[0].delta.content if event.choices else None
        if content:
            yield content


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Workshop Controls")
        st.caption("Credentials are loaded securely from `st.secrets`.")
        csv_bytes = st.session_state.test_dataset.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download rag_test_set.csv",
            data=csv_bytes,
            file_name="rag_test_set.csv",
            mime="text/csv",
            disabled=st.session_state.test_dataset.empty,
        )


def render_knowledge_base(openai_client: OpenAI, index: Any) -> None:
    st.subheader("📁 1. Dynamic Knowledge Base Manager")
    with st.container(border=True):
        uploads = st.file_uploader("Upload TXT files", type=["txt"], accept_multiple_files=True)
        if not uploads:
            st.info("Upload one or more TXT files to add them to the Pinecone index.")
            return

        new_uploads = []
        for uploaded_file in uploads:
            fingerprint = f"{uploaded_file.name}:{hashlib.sha256(uploaded_file.getvalue()).hexdigest()}"
            if fingerprint not in st.session_state.processed_uploads:
                new_uploads.append((uploaded_file, fingerprint))
        if not new_uploads:
            st.success("These files have already been ingested in this session.")
            return

        with st.status("Ingesting files into Pinecone...", expanded=True) as status:
            try:
                total_chunks = 0
                for uploaded_file, fingerprint in new_uploads:
                    chunk_count = ingest_file(uploaded_file, openai_client, index)
                    total_chunks += chunk_count
                    st.session_state.processed_uploads.add(fingerprint)
                    st.write(f"Upserted {chunk_count} chunks from `{uploaded_file.name}`.")
                status.update(label=f"Knowledge base ready: {total_chunks} chunks upserted", state="complete")
            except Exception as error:
                status.update(label="Ingestion failed", state="error")
                st.error(f"Could not ingest the upload: {error}")


def render_save_controls(exchange: dict[str, Any]) -> None:
    """Render the dataset action directly below the current generated answer."""
    if st.button("💾 Save to Test Dataset", key="save_exchange"):
        row = pd.DataFrame(
            [
                {
                    "question": exchange["question"],
                    "contexts": "\n\n".join(item["text"] for item in exchange["contexts"]),
                    "answer": exchange["answer"],
                    "ground_truth": "",
                }
            ],
            columns=DATASET_COLUMNS,
        )
        st.session_state.test_dataset = pd.concat([st.session_state.test_dataset, row], ignore_index=True)
        st.success("Saved the current exchange to the test dataset.")
    st.dataframe(st.session_state.test_dataset, use_container_width=True, hide_index=True)


def render_chat(openai_client: OpenAI, index: Any) -> None:
    st.subheader("Chat Playground")
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your uploaded knowledge base")
    if question:
        try:
            contexts = retrieve(question, openai_client, index)
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("assistant"):
                with st.expander("🔍 Retrieved Context Assets", expanded=True):
                    if contexts:
                        for number, context in enumerate(contexts, start=1):
                            st.markdown(
                                f"**Asset {number}** `{context.get('rule_id', context['id'])}` · "
                                f"{context.get('domain', 'general')} · score `{context['score']:.3f}`"
                            )
                            st.write(context["text"])
                    else:
                        st.info("No context was retrieved.")
                answer = st.write_stream(stream_answer(question, contexts, openai_client))
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.session_state.last_exchange = {"question": question, "contexts": contexts, "answer": answer}
            render_save_controls(st.session_state.last_exchange)
            return
        except Exception as error:
            st.error(f"The query could not be completed: {error}")

    exchange = st.session_state.last_exchange
    if exchange:
        with st.expander("🔍 Retrieved Context Assets"):
            for number, context in enumerate(exchange["contexts"], start=1):
                st.markdown(
                    f"**Asset {number}** `{context.get('rule_id', context['id'])}` · "
                    f"{context.get('domain', 'general')} · score `{context['score']:.3f}`"
                )
                st.write(context["text"])
        render_save_controls(exchange)


def main() -> None:
    st.set_page_config(page_title="Pinecone RAG Playground", page_icon="🧪", layout="wide")
    render_dark_theme()
    render_header()
    initialise_state()
    st.title("Pinecone RAG Knowledge Base Manager")
    st.caption("Upload evidence to Pinecone, inspect cloud retrieval, and curate a test dataset.")
    openai_client, index = load_clients()
    render_sidebar()
    render_knowledge_base(openai_client, index)
    render_chat(openai_client, index)
    render_footer()


if __name__ == "__main__":
    main()
