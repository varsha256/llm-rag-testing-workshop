from app_playground import build_vector_records
from src.semantic_chunking import parse_document


def test_premium_welcome100_records_have_minimal_metadata():
    document = """9. PROMOTION AND COUPON RULES
9.1 Coupon Examples
- WELCOME100 gives 100 INR discount on orders of at least 499 INR.

10. DELIVERY FEE RULES
- Premium customers get zero delivery fee for orders of at least 499 INR.
"""
    chunks = parse_document(document, source="food_booking_knowledge_base.txt")
    records = build_vector_records("food_booking_knowledge_base.txt", chunks, [[0.1, 0.2], [0.3, 0.4]])
    metadata_by_chunk = {record["metadata"]["chunk_id"]: record["metadata"] for record in records}

    assert {"chunk-001", "chunk-002"} == set(metadata_by_chunk)
    assert metadata_by_chunk["chunk-001"]["text"].startswith("WELCOME100 gives 100 INR")
    assert set(metadata_by_chunk["chunk-001"]) == {"chunk_id", "source", "text"}
    assert all(record["id"] for record in records)