from __future__ import annotations

from dataclasses import dataclass

from .config import RAGConfig
from .llm import ExtractiveLLM
from .retriever import Retriever


@dataclass(frozen=True)
class RAGResponse:
    question: str
    context: list[str]
    sources: list[str]
    answer: str


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm=None, config: RAGConfig | None = None):
        self.retriever = retriever
        self.llm = llm or ExtractiveLLM()
        self.config = config or RAGConfig()

    def ask(self, question: str) -> RAGResponse:
        question = question.strip()
        if not question:
            return RAGResponse(question="", context=[], sources=[], answer="Please enter a question.")
        chunks = self.retriever.search(question, self.config.top_k)
        context = [chunk.text for chunk in chunks]
        sources = [chunk.source for chunk in chunks]
        answer = self.llm.answer(question, context)
        return RAGResponse(question, context, sources, answer)
