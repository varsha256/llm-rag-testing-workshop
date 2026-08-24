from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class RAGConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    index_dir: Path = PROJECT_ROOT / ".workshop_index"
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    llm_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    intent_confidence_threshold: float = float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.75"))
    toxicity_threshold: float = float(os.getenv("GUARDRAIL_TOXICITY_THRESHOLD", "0.20"))
    relevance_threshold: float = float(os.getenv("GUARDRAIL_RELEVANCE_THRESHOLD", "0.70"))
    groundedness_threshold: float = float(os.getenv("GUARDRAIL_GROUNDEDNESS_THRESHOLD", "0.80"))
    pii_threshold: float = float(os.getenv("GUARDRAIL_PII_THRESHOLD", "0.20"))
    max_context_size: int = int(os.getenv("MAX_CONTEXT_SIZE", "12000"))
    max_regeneration_attempts: int = int(os.getenv("MAX_REGENERATION_ATTEMPTS", "1"))

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be between 0 and chunk_size")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0 <= self.intent_confidence_threshold <= 1:
            raise ValueError("intent_confidence_threshold must be between 0 and 1")
        if not 0 <= self.relevance_threshold <= 1:
            raise ValueError("relevance_threshold must be between 0 and 1")
        if not 0 <= self.groundedness_threshold <= 1:
            raise ValueError("groundedness_threshold must be between 0 and 1")
        if self.max_context_size <= 0 or self.max_regeneration_attempts < 0:
            raise ValueError("context size must be positive and regeneration attempts non-negative")
