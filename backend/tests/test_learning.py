"""Tests for learning service functions."""

from __future__ import annotations

import pytest
from backend.schemas import Citation, QuizQuestion, RetrievedChunk
from backend.services.learning import (
    ai_quality,
    build_overview,
    infer_bloom_level,
    validate_quiz_questions,
)


def _make_chunk(text: str, doc: str = "doc.txt", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        document_name=doc,
        page_number=page,
        chunk_id=f"chunk-p{page}",
        similarity_score=0.9,
    )


def _make_question(
    q_type: str = "multiple_choice",
    confidence: int = 80,
    grounding: int = 80,
    has_explanation: bool = True,
) -> QuizQuestion:
    return QuizQuestion(
        id="q-test",
        document_id="doc.txt",
        topic="Test Topic",
        question="Which of the following is correct?",
        question_type=q_type,  # type: ignore
        difficulty="medium",
        options=["Correct answer", "Wrong A", "Wrong B", "Wrong C"],
        correct_answer="Correct answer",
        explanation="Because the source says so." if has_explanation else "",
        source_reference=Citation(
            document_name="doc.txt",
            page_number=1,
            chunk_id="chunk-p1",
            text_preview="Sample text",
        ),
        confidence=confidence,
        grounding_score=grounding,
    )


class TestBuildOverview:
    def test_empty_chunks(self):
        overview = build_overview("test.txt", [])
        assert overview.processing_status == "no indexed chunks found"

    def test_basic_overview(self):
        chunks = [_make_chunk("Database systems store data in tables using SQL queries.")]
        overview = build_overview("db.txt", chunks)
        assert overview.document_name == "db.txt"
        assert overview.pages == 1
        assert overview.chunks == 1
        assert isinstance(overview.estimated_difficulty, str)
        assert isinstance(overview.vocabulary_richness, float)

    def test_topics_extracted(self):
        chunks = [
            _make_chunk("SQL database normalization tables foreign keys primary keys indexes"),
        ]
        overview = build_overview("db.txt", chunks)
        assert len(overview.extracted_topics) > 0

    def test_hard_difficulty_long_sentences(self):
        long_text = (
            "The comprehensive normalization of relational database schemas "
            "involves the systematic decomposition of relations to eliminate "
            "redundancy and anomalies in data storage and retrieval operations. " * 5
        )
        chunks = [_make_chunk(long_text)]
        overview = build_overview("db.txt", chunks)
        assert overview.estimated_difficulty in {"medium", "hard"}


class TestInferBloomLevel:
    def test_remember_keywords(self):
        assert infer_bloom_level("Define the term normalization.") == "remember"

    def test_understand_keywords(self):
        assert infer_bloom_level("Explain what a foreign key does.") == "understand"

    def test_apply_keywords(self):
        assert infer_bloom_level("Apply the normalization rules to this table.") == "apply"

    def test_analyze_keywords(self):
        assert infer_bloom_level("Analyse the differences between 1NF and 3NF.") == "analyze"

    def test_evaluate_keywords(self):
        assert infer_bloom_level("Evaluate the trade-offs between denormalization and performance.") == "evaluate"

    def test_default_understand(self):
        assert infer_bloom_level("What is a primary key?") == "understand"


class TestValidateQuizQuestions:
    def test_empty_returns_insufficient(self):
        confidence, status, _ = validate_quiz_questions([])
        assert status == "insufficient_context"
        assert confidence == 20

    def test_good_mcq_passes(self):
        q = _make_question("multiple_choice", 85, 85)
        confidence, status, _ = validate_quiz_questions([q])
        assert status in {"grounded", "partially_grounded"}

    def test_missing_explanation_penalised(self):
        q_bad = _make_question("multiple_choice", 85, 85, has_explanation=False)
        q_good = _make_question("multiple_choice", 85, 85, has_explanation=True)
        conf_bad, _, _ = validate_quiz_questions([q_bad])
        conf_good, _, _ = validate_quiz_questions([q_good])
        assert conf_bad <= conf_good

    def test_low_confidence_fails(self):
        q = _make_question("multiple_choice", 30, 30)
        _, status, _ = validate_quiz_questions([q])
        assert status in {"partially_grounded", "insufficient_context"}


class TestAIQuality:
    def test_empty_questions_returns_zeros(self):
        quality = ai_quality(0, [])
        assert quality.grounding == 0
        assert quality.hallucination_risk == "high"

    def test_high_quality_low_risk(self):
        questions = [_make_question("multiple_choice", 90, 90)]
        quality = ai_quality(90, questions)
        assert quality.grounding >= 80
        assert quality.hallucination_risk == "low"

    def test_diversity_score_multiple_topics(self):
        q1 = _make_question(); q1 = q1.model_copy(update={"topic": "Topic A"})
        q2 = _make_question(); q2 = q2.model_copy(update={"topic": "Topic B"})
        quality = ai_quality(80, [q1, q2])
        assert quality.diversity_score == 100  # 2 unique / 2 total
