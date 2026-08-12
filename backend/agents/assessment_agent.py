"""Assessment generation agent."""

from __future__ import annotations

from backend.schemas import AssessmentQuestion, QuestionType, RetrievedChunk
from backend.services.llm import LLMService


class AssessmentAgent:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def generate(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        question_count: int,
        question_type: QuestionType,
    ) -> list[AssessmentQuestion]:
        return self.llm_service.generate_assessment(
            query=query,
            retrieved_chunks=retrieved_chunks,
            question_count=question_count,
            question_type=question_type,
        )

