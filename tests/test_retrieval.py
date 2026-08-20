from pathlib import Path

from src.chunking import split_documents
from src.document_loader import Document
from src.embeddings import HashEmbeddings
from src.retriever import Retriever


def make_retriever():
    docs = [
        Document("Refunds are available within 30 days with proof of purchase.", "refund.txt"),
        Document("Store medicine in a cool, dry place away from sunlight.", "storage.txt"),
    ]
    chunks = split_documents(docs, chunk_size=100, chunk_overlap=0)
    return Retriever.build(chunks, HashEmbeddings())


def test_retrieval_returns_relevant_document():
    results = make_retriever().search("How long are refunds available?", 1)
    assert results and results[0].source == "refund.txt"


def test_top_k_is_respected():
    assert len(make_retriever().search("medicine storage", 1)) == 1
