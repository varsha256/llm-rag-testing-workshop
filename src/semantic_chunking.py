"""Simple rule-level chunking for business-rules knowledge bases."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class RuleChunk:
    """One complete, retrievable business-rule line."""

    chunk_id: str
    text: str
    source: str

    @property
    def rule_id(self) -> str:
        """Compatibility alias for callers that refer to rule identifiers."""
        return self.chunk_id

    @property
    def metadata(self) -> dict[str, str]:
        """Return only Pinecone-safe, minimal metadata."""
        return {"chunk_id": self.chunk_id, "source": self.source, "text": self.text}


_HEADING_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s+[^.]+\s*$")
_BULLET_RE = re.compile(r"^\s*[-*]\s*(.*)$")
_EXAMPLE_LABEL_RE = re.compile(r"^\s*Example\s+\d+\s*:\s*(.*)$", re.IGNORECASE)


def is_heading(line: str) -> bool:
    """Identify numbered headings without treating numbered sentences as headings."""
    candidate = line.strip()
    if not _HEADING_RE.match(candidate):
        return False
    # Headings are short title-like labels; normal rules usually contain a verb
    # or a sentence-ending period and therefore do not match this check.
    words = candidate.split(maxsplit=1)
    title = words[1].strip()
    return not title.endswith((".", "?", "!")) and len(title.split()) <= 12


def create_chunks(text: str, source: str = "food_booking_knowledge_base.txt") -> list[RuleChunk]:
    """Create one chunk per meaningful rule line, preserving rule text.

    A wrapped continuation line is joined to the preceding rule so conditions
    and actions remain atomic. Numbered section/subsection headings are ignored.
    """
    chunks: list[RuleChunk] = []
    pending = ""

    def flush() -> None:
        nonlocal pending
        if pending.strip():
            chunk_id = f"chunk-{len(chunks) + 1:03d}"
            chunks.append(RuleChunk(chunk_id=chunk_id, text=pending.strip(), source=source))
        pending = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or is_heading(line):
            if not line:
                flush()
            continue

        bullet_match = _BULLET_RE.match(line)
        example_match = _EXAMPLE_LABEL_RE.match(line)
        if bullet_match:
            flush()
            pending = bullet_match.group(1).strip()
        elif example_match:
            flush()
            pending = example_match.group(1).strip()
        elif pending:
            pending = f"{pending} {line}".strip()
        else:
            # A non-bulleted sentence is itself a rule/example.
            pending = line
    flush()
    return chunks


def parse_document(text: str, source: str = "food_booking_knowledge_base.txt") -> list[RuleChunk]:
    """Compatibility name for the simple line-based parser."""
    return create_chunks(text, source)


def chunk_for_embedding(chunk: RuleChunk) -> str:
    """Embed the original rule only; no hierarchy or duplicated overlap."""
    return chunk.text
