"""Structure-aware semantic chunking for knowledge bases.

Designed for clinical/business-rule RAG systems.

Chunking strategy:
- Preserve Markdown headings as semantic context.
- Keep related bullets/paragraphs together.
- Create one chunk per logical section/subsection.
- Split oversized sections at subsection/paragraph boundaries.
- Preserve section metadata for debugging and retrieval analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RuleChunk:
    """One semantically meaningful, retrievable knowledge-base chunk."""

    chunk_id: str
    text: str
    source: str
    section: str = ""
    subsection: str = ""

    @property
    def rule_id(self) -> str:
        """Compatibility alias for callers that refer to rule identifiers."""
        return self.chunk_id

    @property
    def metadata(self) -> dict[str, str]:
        """Pinecone-safe metadata."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
            "subsection": self.subsection,
            "text": self.text,
        }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Target size is approximate, not a hard token limit.
# This is intentionally conservative for RAG retrieval.
MAX_CHARS = 3500

# Minimum useful content before creating a chunk.
MIN_CHARS = 80


# ---------------------------------------------------------------------------
# Markdown detection
# ---------------------------------------------------------------------------

MARKDOWN_HEADING_RE = re.compile(
    r"^\s{0,3}(#{1,6})\s+(.+?)\s*$"
)

NUMBERED_HEADING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)*)[.)]\s+(.+?)\s*$"
)

BULLET_RE = re.compile(
    r"^\s*[-*+]\s+(.+?)\s*$"
)

NUMBERED_LIST_RE = re.compile(
    r"^\s*\d+[.)]\s+(.+?)\s*$"
)

EXAMPLE_LABEL_RE = re.compile(
    r"^\s*Example\s+\d+\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Heading helpers
# ---------------------------------------------------------------------------

def parse_heading(line: str) -> tuple[int, str] | None:
    """Return (heading_level, heading_text) if line is a heading."""

    candidate = line.strip()

    markdown_match = MARKDOWN_HEADING_RE.match(candidate)

    if markdown_match:
        level = len(markdown_match.group(1))
        title = markdown_match.group(2).strip()
        return level, title

    numbered_match = NUMBERED_HEADING_RE.match(candidate)

    if numbered_match:
        number = numbered_match.group(1)
        title = numbered_match.group(2).strip()

        # Avoid interpreting ordinary numbered sentences as headings.
        if title.endswith((".", "?", "!")):
            return None

        # Heading-like numbered items should be reasonably short.
        if len(title.split()) <= 15:
            level = number.count(".") + 1
            return level, title

    return None


def is_heading(line: str) -> bool:
    """Identify Markdown or numbered section headings."""
    return parse_heading(line) is not None


# ---------------------------------------------------------------------------
# Content helpers
# ---------------------------------------------------------------------------

def is_bullet(line: str) -> bool:
    return BULLET_RE.match(line.strip()) is not None


def is_numbered_list_item(line: str) -> bool:
    return NUMBERED_LIST_RE.match(line.strip()) is not None


def is_example(line: str) -> bool:
    return EXAMPLE_LABEL_RE.match(line.strip()) is not None


def clean_bullet(line: str) -> str:
    """Remove Markdown bullet marker while preserving the content."""

    match = BULLET_RE.match(line.strip())

    if match:
        return match.group(1).strip()

    return line.strip()


def clean_numbered_item(line: str) -> str:
    """Remove numbered-list marker."""

    match = NUMBERED_LIST_RE.match(line.strip())

    if match:
        return match.group(1).strip()

    return line.strip()


# ---------------------------------------------------------------------------
# Chunk construction
# ---------------------------------------------------------------------------

def _format_chunk_text(
    document_title: str,
    section: str,
    subsection: str,
    content: list[str],
) -> str:
    """Build embedding-friendly text with semantic hierarchy."""

    parts: list[str] = []

    if document_title:
        parts.append(f"Document: {document_title}")

    if section:
        parts.append(f"Section: {section}")

    if subsection:
        parts.append(f"Subsection: {subsection}")

    if content:
        parts.append("\n".join(content))

    return "\n\n".join(parts).strip()


def _flush_content(
    chunks: list[RuleChunk],
    content: list[str],
    source: str,
    document_title: str,
    section: str,
    subsection: str,
) -> None:
    """Create a chunk from accumulated semantic content."""

    if not content:
        return

    body = "\n".join(content).strip()

    if not body:
        return

    text = _format_chunk_text(
        document_title=document_title,
        section=section,
        subsection=subsection,
        content=content,
    )

    if len(text) < MIN_CHARS:
        return

    chunk_id = f"chunk-{len(chunks) + 1:03d}"

    chunks.append(
        RuleChunk(
            chunk_id=chunk_id,
            text=text,
            source=source,
            section=section,
            subsection=subsection,
        )
    )


# ---------------------------------------------------------------------------
# Oversized section splitting
# ---------------------------------------------------------------------------

def _split_large_content(
    content: list[str],
    max_chars: int = MAX_CHARS,
) -> list[list[str]]:
    """Split large semantic content at paragraph/list boundaries.

    We deliberately avoid splitting individual bullets whenever possible.
    """

    groups: list[list[str]] = []
    current: list[str] = []
    current_size = 0

    for item in content:
        item_size = len(item)

        # A single item is larger than max_chars.
        # Keep it intact rather than destroying the sentence.
        if item_size > max_chars:
            if current:
                groups.append(current)
                current = []
                current_size = 0

            groups.append([item])
            continue

        # Start a new semantic group if adding this item
        # would make the chunk too large.
        if current and current_size + item_size + 1 > max_chars:
            groups.append(current)
            current = []
            current_size = 0

        current.append(item)
        current_size += item_size + 1

    if current:
        groups.append(current)

    return groups


# ---------------------------------------------------------------------------
# Main chunking function
# ---------------------------------------------------------------------------

def create_chunks(
    text: str,
    source: str = "clinical_review_knowledge_base.md",
) -> list[RuleChunk]:
    """Create structure-aware semantic chunks.

    Strategy:

    1. Detect document title.
    2. Detect Markdown/numbered headings.
    3. Track section and subsection hierarchy.
    4. Keep related bullets and paragraphs together.
    5. Flush content when moving to a new semantic section.
    6. Split only oversized sections.
    """

    chunks: list[RuleChunk] = []

    lines = text.splitlines()

    document_title = ""
    current_section = ""
    current_subsection = ""

    content: list[str] = []

    # Track whether we have seen the first heading.
    seen_heading = False

    def flush() -> None:
        nonlocal content

        if not content:
            return

        groups = _split_large_content(content)

        for group in groups:
            _flush_content(
                chunks=chunks,
                content=group,
                source=source,
                document_title=document_title,
                section=current_section,
                subsection=current_subsection,
            )

        content = []

    for raw_line in lines:

        line = raw_line.strip()

        # ---------------------------------------------------------------
        # Empty line
        # ---------------------------------------------------------------

        if not line:
            # Preserve paragraph boundaries without immediately flushing.
            if content and content[-1] != "":
                content.append("")

            continue

        # ---------------------------------------------------------------
        # Heading
        # ---------------------------------------------------------------

        heading = parse_heading(line)

        if heading:

            level, title = heading

            # First top-level heading can act as document title.
            if not seen_heading and level == 1:
                document_title = title
                seen_heading = True
                continue

            seen_heading = True

            if level <= 2:

                # Major semantic section.
                flush()

                current_section = title
                current_subsection = ""

            else:

                # Subsection.
                flush()

                current_subsection = title

            continue

        # ---------------------------------------------------------------
        # Bullet
        # ---------------------------------------------------------------

        if is_bullet(line):

            cleaned = clean_bullet(line)

            if cleaned:
                content.append(f"- {cleaned}")

            continue

        # ---------------------------------------------------------------
        # Numbered list
        # ---------------------------------------------------------------

        if is_numbered_list_item(line):

            cleaned = clean_numbered_item(line)

            if cleaned:
                content.append(f"- {cleaned}")

            continue

        # ---------------------------------------------------------------
        # Example
        # ---------------------------------------------------------------

        if is_example(line):

            match = EXAMPLE_LABEL_RE.match(line)

            if match:
                content.append(f"Example: {match.group(1).strip()}")

            continue

        # ---------------------------------------------------------------
        # Normal paragraph / continuation line
        # ---------------------------------------------------------------

        # Remove empty separators created above.
        while content and content[-1] == "":
            content.pop()

        content.append(line)

    # Flush final section.
    flush()

    return chunks


# ---------------------------------------------------------------------------
# Compatibility API
# ---------------------------------------------------------------------------

def parse_document(
    text: str,
    source: str = "clinical_review_knowledge_base.md",
) -> list[RuleChunk]:
    """Compatibility wrapper used by the ingestion pipeline."""

    return create_chunks(text, source)


# ---------------------------------------------------------------------------
# Embedding representation
# ---------------------------------------------------------------------------

def chunk_for_embedding(chunk: RuleChunk) -> str:
    """Return hierarchy-aware text for embedding.

    The section/subsection context is intentionally included because
    semantic meaning is often dependent on the heading.
    """

    parts: list[str] = []

    if chunk.source:
        parts.append(f"Source: {chunk.source}")

    if chunk.section:
        parts.append(f"Section: {chunk.section}")

    if chunk.subsection:
        parts.append(f"Subsection: {chunk.subsection}")

    parts.append(chunk.text)

    return "\n\n".join(parts).strip()