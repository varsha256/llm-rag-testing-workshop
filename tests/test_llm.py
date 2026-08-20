from src.llm import ExtractiveLLM


def test_empty_context_is_handled():
    answer = ExtractiveLLM().answer("What is the policy?", [])
    assert "enough information" in answer.lower()


def test_semantic_answers_need_more_than_exact_match():
    expected = "The refund period is 30 days."
    actual = "Customers can request a refund within thirty days."
    assert expected != actual
    assert "refund" in actual and "thirty days" in actual
