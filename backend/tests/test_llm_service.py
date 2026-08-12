from backend.config import Settings
from backend.schemas import RetrievedChunk
from backend.services.llm import LLMService


def test_assessment_from_json_uses_source_chunk_id() -> None:
    chunk = RetrievedChunk(
        text="Security incidents must be reported within 24 hours.",
        document_name="policy.txt",
        page_number=2,
        chunk_id="policy-p2-c1",
        similarity_score=0.91,
    )
    content = """
    {
      "questions": [
        {
          "question": "When must security incidents be reported?",
          "options": ["Within 24 hours", "Within 30 days"],
          "correct_answer": "Within 24 hours",
          "explanation": "The cited chunk states the reporting window.",
          "source_chunk_id": "policy-p2-c1"
        }
      ]
    }
    """

    questions = LLMService(Settings())._assessment_from_json(
        content=content,
        retrieved_chunks=[chunk],
        question_count=1,
        question_type="mcq",
    )

    assert questions[0].source_citation.chunk_id == "policy-p2-c1"
    assert questions[0].source_citation.page_number == 2
    assert questions[0].correct_answer == "Within 24 hours"

