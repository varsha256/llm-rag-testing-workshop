from pathlib import Path

from src.semantic_chunking import create_chunks, is_heading, parse_document


FOODBOOK_FIXTURE = """1. CUSTOMER RULES
1.1 Customer Types
- A customer can be Standard, Premium, or Corporate.
- Premium customers receive free delivery when the order value is at least 499 INR.

9. PROMOTION AND COUPON RULES
9.1 Coupon Examples
- WELCOME100 gives 100 INR discount on orders of at least 499 INR.
- FOOD50 gives 50 INR discount on orders of at least 299 INR.

10. DELIVERY FEE RULES
- Premium customers get zero delivery fee for orders of at least 499 INR.

16. IMPORTANT BUSINESS VALIDATION EXAMPLES
Example 1: If a Premium customer places an order worth 500 INR, the customer qualifies for zero delivery fee because the Premium threshold is 499 INR.
"""


def test_numbered_headings_are_ignored():
    assert is_heading("1. CUSTOMER RULES")
    assert is_heading("1.1 Customer Types")
    assert is_heading("10. DELIVERY FEE RULES")
    assert is_heading("10.1 Standard Delivery Fee")
    chunks = create_chunks(FOODBOOK_FIXTURE)
    assert all("CUSTOMER RULES" not in chunk.text for chunk in chunks)
    assert all("Coupon Examples" not in chunk.text for chunk in chunks)


def test_numbered_sentences_are_not_treated_as_headings():
    assert not is_heading("2. Standard delivery fee is 40 INR.")
    assert create_chunks("2. Standard delivery fee is 40 INR.")[0].text == "2. Standard delivery fee is 40 INR."


def test_coupon_and_delivery_rules_are_separate_atomic_chunks():
    chunks = create_chunks(FOODBOOK_FIXTURE)
    texts = [chunk.text for chunk in chunks]
    assert "WELCOME100 gives 100 INR discount on orders of at least 499 INR." in texts
    assert "FOOD50 gives 50 INR discount on orders of at least 299 INR." in texts
    assert "Premium customers get zero delivery fee for orders of at least 499 INR." in texts
    assert len(chunks) == 6


def test_wrapped_rule_remains_one_chunk():
    chunks = create_chunks("6. ORDER RULES\n- The minimum order is 199 INR\n  unless the restaurant configured another minimum.")
    assert len(chunks) == 1
    assert "199 INR unless the restaurant" in chunks[0].text


def test_examples_are_separate_and_ids_are_deterministic():
    first = parse_document(FOODBOOK_FIXTURE, source="food_booking_knowledge_base.txt")
    second = parse_document(FOODBOOK_FIXTURE, source="food_booking_knowledge_base.txt")
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert first[-1].chunk_id == "chunk-006"
    assert "zero delivery fee" in first[-1].text


def test_metadata_is_minimal_and_contains_no_null_values():
    chunk = create_chunks(FOODBOOK_FIXTURE, source="food_booking_knowledge_base.txt")[2]
    assert set(chunk.metadata) == {"chunk_id", "source", "text"}
    assert all(value is not None for value in chunk.metadata.values())
    assert chunk.metadata["source"] == "food_booking_knowledge_base.txt"


def test_source_document_is_not_modified():
    source = Path(__file__).parents[1] / "assets" / "foodbooking.txt"
    before = source.read_bytes()
    create_chunks(source.read_text(encoding="utf-8"), source=source.name)
    assert source.read_bytes() == before
