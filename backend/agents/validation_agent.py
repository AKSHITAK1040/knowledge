"""Answer validation agent."""

from __future__ import annotations

import re
from statistics import mean

from backend.schemas import AssessmentQuestion, Citation, RetrievedChunk


STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "could",
    "does",
    "from",
    "have",
    "into",
    "more",
    "should",
    "that",
    "the",
    "their",
    "there",
    "this",
    "through",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "your",
}


class ValidationAgent:
    def validate_answer(
        self,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        citations: list[Citation],
        supporting_chunk_ids: list[str],
    ) -> tuple[int, str, str]:
        if not retrieved_chunks:
            return (
                0,
                "insufficient_context",
                "No document chunks were retrieved, so the answer cannot be grounded.",
            )

        if not answer.strip() or "insufficient context" in answer.lower():
            return (
                25,
                "insufficient_context",
                "The answer explicitly reports insufficient context.",
            )

        supported_chunks = [
            chunk for chunk in retrieved_chunks if chunk.chunk_id in supporting_chunk_ids
        ] or retrieved_chunks[:2]

        avg_similarity = mean(chunk.similarity_score for chunk in supported_chunks)
        chunk_factor = min(len(retrieved_chunks) / 5.0, 1.0)
        cited_ids = {citation.chunk_id for citation in citations}
        citation_factor = len(cited_ids.intersection({c.chunk_id for c in supported_chunks}))
        citation_factor = citation_factor / max(1, len(supported_chunks))

        context_terms = self._keywords(" ".join(chunk.text for chunk in supported_chunks))
        answer_terms = self._keywords(answer)
        support_ratio = (
            len(answer_terms.intersection(context_terms)) / len(answer_terms)
            if answer_terms
            else 0.0
        )

        confidence = int(
            round(
                100
                * (
                    0.45 * avg_similarity
                    + 0.20 * chunk_factor
                    + 0.20 * citation_factor
                    + 0.15 * support_ratio
                )
            )
        )
        if not citations:
            confidence = min(confidence, 55)

        if confidence >= 70:
            return (
                confidence,
                "grounded",
                "The answer is supported by retrieved chunks and includes source citations.",
            )
        if confidence >= 40:
            return (
                confidence,
                "partially_grounded",
                "Some answer claims are supported, but retrieval strength or citation coverage is limited.",
            )
        return (
            confidence,
            "insufficient_context",
            "The retrieved evidence is too weak to consider the answer grounded.",
        )

    def validate_assessment(
        self,
        assessment: list[AssessmentQuestion],
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[int, str, str]:
        if not retrieved_chunks:
            return (
                0,
                "insufficient_context",
                "No chunks were retrieved for assessment generation.",
            )
        if not assessment:
            return (20, "insufficient_context", "No assessment questions were generated.")

        cited_ids = {item.source_citation.chunk_id for item in assessment}
        retrieved_ids = {chunk.chunk_id for chunk in retrieved_chunks}
        citation_coverage = len(cited_ids.intersection(retrieved_ids)) / max(
            1, len(cited_ids)
        )
        avg_similarity = mean(chunk.similarity_score for chunk in retrieved_chunks)
        confidence = int(round(100 * (0.55 * avg_similarity + 0.45 * citation_coverage)))

        if confidence >= 70:
            return (
                confidence,
                "grounded",
                "Assessment questions are tied to retrieved source citations.",
            )
        if confidence >= 40:
            return (
                confidence,
                "partially_grounded",
                "Assessment has citations, but retrieval strength is limited.",
            )
        return (
            confidence,
            "insufficient_context",
            "The assessment is not sufficiently supported by retrieved chunks.",
        )

    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
            if token not in STOPWORDS
        }
