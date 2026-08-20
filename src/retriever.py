from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings, index=None):
        self.chunks = chunks
        self.embeddings = embeddings
        self.index = index

    @classmethod
    def build(cls, chunks: list[Chunk], embeddings) -> "Retriever":
        import faiss

        vectors = np.asarray(embeddings.embed([chunk.text for chunk in chunks]), dtype="float32")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(chunks, embeddings, index)

    def search(self, query: str, top_k: int) -> list[Chunk]:
        if not query.strip() or not self.chunks:
            return []
        if self.index is None:
            raise RuntimeError("Retriever has no FAISS index")
        vector = np.asarray(self.embeddings.embed([query]), dtype="float32")
        _, positions = self.index.search(vector, min(top_k, len(self.chunks)))
        return [self.chunks[position] for position in positions[0] if position >= 0]

    def save(self, directory: Path) -> None:
        import faiss

        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([chunk.__dict__ for chunk in self.chunks], indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, embeddings) -> "Retriever":
        import faiss

        chunks = [Chunk(**item) for item in json.loads((directory / "chunks.json").read_text())]
        return cls(chunks, embeddings, faiss.read_index(str(directory / "index.faiss")))
