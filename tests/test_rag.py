from src.config import RAGConfig
from src.embeddings import HashEmbeddings
from src.rag_pipeline import RAGPipeline
from tests.test_retrieval import make_retriever


class FakeLLM:
    def answer(self, question, context):
        return context[0] if context else "I do not have enough information in the knowledge base."


def test_rag_returns_answer_and_context():
    response = RAGPipeline(make_retriever(), FakeLLM(), RAGConfig(top_k=1)).ask("How long are refunds available?")
    assert response.answer
    assert response.context


def test_empty_input_does_not_crash():
    response = RAGPipeline(make_retriever(), FakeLLM()).ask("  ")
    assert response.context == []
    assert "question" in response.answer.lower()


def test_unsupported_question_is_flagged_by_offline_fallback():
    response = RAGPipeline(make_retriever()).ask("What is the replacement fee for a lost prescription?")
    assert "enough information" in response.answer.lower()
