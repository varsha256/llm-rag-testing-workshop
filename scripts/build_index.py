from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import split_documents
from src.config import RAGConfig, PROJECT_ROOT
from src.document_loader import load_documents
from src.embeddings import SentenceTransformerEmbeddings
from src.retriever import Retriever


def build(config: RAGConfig | None = None) -> Path:
    config = config or RAGConfig()
    documents = load_documents(PROJECT_ROOT / "data" / "knowledge_base")
    chunks = split_documents(documents, config.chunk_size, config.chunk_overlap)
    embeddings = SentenceTransformerEmbeddings(config.embedding_model)
    Retriever.build(chunks, embeddings).save(config.index_dir)
    print(f"Indexed {len(documents)} documents into {len(chunks)} chunks at {config.index_dir}")
    return config.index_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the workshop FAISS index")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()
    build(RAGConfig(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap))
