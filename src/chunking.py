from dataclasses import dataclass

from .document_loader import Document


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    chunk_id: int


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split text into overlapping character windows for easy workshop experimentation."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller")
    chunks = []
    chunk_id = 0
    step = chunk_size - chunk_overlap
    for document in documents:
        for start in range(0, len(document.text), step):
            text = document.text[start : start + chunk_size].strip()
            if text:
                chunks.append(Chunk(text=text, source=document.source, chunk_id=chunk_id))
                chunk_id += 1
            if start + chunk_size >= len(document.text):
                break
    return chunks
