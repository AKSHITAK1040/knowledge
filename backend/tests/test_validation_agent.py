from backend.agents.validation_agent import ValidationAgent
from backend.schemas import Citation, RetrievedChunk


def test_validation_requires_retrieved_chunks() -> None:
    score, status, reason = ValidationAgent().validate_answer("answer", [], [], [])
    assert score == 0
    assert status == "insufficient_context"
    assert "No document chunks" in reason


def test_validation_scores_grounded_answer() -> None:
    chunk = RetrievedChunk(
        text="Security incidents must be reported within 24 hours.",
        document_name="policy.txt",
        page_number=1,
        chunk_id="policy-p1-c1",
        similarity_score=0.92,
    )
    citation = Citation(
        document_name="policy.txt",
        page_number=1,
        chunk_id="policy-p1-c1",
    )
    score, status, _ = ValidationAgent().validate_answer(
        "Security incidents must be reported within 24 hours.",
        [chunk],
        [citation],
        ["policy-p1-c1"],
    )
    assert score >= 60
    assert status in {"grounded", "partially_grounded"}

