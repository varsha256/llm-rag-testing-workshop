from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    text: str
    source: str


def load_documents(directory: Path) -> list[Document]:
    """Load every text knowledge-base file in a stable order."""
    documents = []
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(Document(text=text, source=path.name))
    return documents
