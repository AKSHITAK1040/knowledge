"""Grounded answer generation agent."""

from __future__ import annotations

from backend.schemas import Citation, RetrievedChunk
from backend.services.llm import LLMService


class AnswerGenerationAgent:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def generate(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, list[Citation], list[str]]:
        return self.llm_service.generate_answer(query, retrieved_chunks)

