"""Learning-product services for KnowledgeOS Quiz Generator.

All functions are pure (no side-effects) and deterministic given the same inputs.
This makes them easy to unit-test and safe to call from any async context.

Design decisions
----------------
- Bloom's taxonomy levels are inferred from question linguistic patterns, allowing
  the system to tag questions without requiring LLM classification.
- Spaced repetition metadata is initialised at generation time with SM-2 defaults.
- Personalised learning paths are generated from performance report data without
  storing any personally-identifiable information.
- Distractor quality score rewards plausible distractors that test conceptual
  understanding rather than trivial knowledge.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import mean

from backend.schemas import (
    AIQuality,
    AgentTraceEvent,
    AssessmentQuestion,
    Citation,
    DocumentOverview,
    Flashcard,
    LearningLevel,
    LearningPathStep,
    PerformanceReport,
    PracticeQuestion,
    QuizDifficulty,
    QuizQuestion,
    QuizQuestionType,
    RetrievedChunk,
    TopicPerformance,
)


# ---------------------------------------------------------------------------
# Stopwords
# ---------------------------------------------------------------------------

STOPWORDS = {
    "about", "above", "after", "also", "because", "between", "chapter",
    "could", "document", "during", "example", "from", "have", "into",
    "material", "notes", "only", "other", "page", "should", "study",
    "that", "their", "there", "these", "this", "through", "using",
    "when", "where", "which", "with", "would",
}

# ---------------------------------------------------------------------------
# Bloom's taxonomy keyword heuristics
# ---------------------------------------------------------------------------

_BLOOM_PATTERNS: list[tuple[str, LearningLevel]] = [
    (r"\b(evaluate|critique|judge|justify|defend|argue|assess)\b", "evaluate"),
    (r"\b(analys[ie]|differentiat|compar|contrast|examin|break down)\b", "analyze"),
    (r"\b(apply|use|implement|demonstrat|calculate|solve|construct)\b", "apply"),
    (r"\b(explain|describ|summariz|interpret|paraphras|classify)\b", "understand"),
    (r"\b(define|list|recall|identif|recogni[sz]|state|name)\b", "remember"),
]


def infer_bloom_level(question: str) -> LearningLevel:
    """Heuristically infer Bloom's taxonomy level from question wording."""
    lower = question.lower()
    for pattern, level in _BLOOM_PATTERNS:
        if re.search(pattern, lower):
            return level
    return "understand"  # safe default


# ---------------------------------------------------------------------------
# Document overview
# ---------------------------------------------------------------------------

def build_overview(document_name: str, chunks: list[RetrievedChunk]) -> DocumentOverview:
    """Create a lightweight document understanding summary from indexed chunks."""
    if not chunks:
        return DocumentOverview(
            document_name=document_name,
            processing_status="no indexed chunks found",
        )

    text = " ".join(chunk.text for chunk in chunks)
    keywords = _ranked_terms(text, limit=12)
    topics = _title_terms(keywords[:6]) or ["General Concepts"]
    key_concepts = _title_terms(keywords[3:11]) or topics
    avg_sentence_words = _average_sentence_words(text)
    # Vocabulary richness = unique significant tokens / total tokens
    all_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", text.lower())
    sig_tokens = [t for t in all_tokens if t not in STOPWORDS]
    vocab_richness = round(len(set(sig_tokens)) / max(1, len(sig_tokens)), 3)

    estimated = "easy"
    if avg_sentence_words > 24 or len(keywords) > 9:
        estimated = "hard"
    elif avg_sentence_words > 16 or len(keywords) > 5:
        estimated = "medium"

    return DocumentOverview(
        document_name=document_name,
        pages=max(chunk.page_number for chunk in chunks),
        chunks=len(chunks),
        extracted_topics=topics,
        estimated_difficulty=estimated,
        key_concepts=key_concepts,
        processing_status="indexed",
        avg_sentence_words=round(avg_sentence_words, 1),
        vocabulary_richness=vocab_richness,
    )


# ---------------------------------------------------------------------------
# Quiz query builder
# ---------------------------------------------------------------------------

def quiz_query(
    document_name: str | None,
    topic: str,
    difficulty: str,
    learning_level: str,
    question_type: str,
) -> str:
    target = "" if topic.lower() == "all topics" else topic
    document_hint = f" from {document_name}" if document_name else ""
    return (
        f"Create grounded {difficulty} {question_type} learning questions{document_hint} "
        f"for Bloom's {learning_level} level. "
        f"Focus on {target or 'the most important topics'}. "
        "Include source citations for every question."
    )


# ---------------------------------------------------------------------------
# Assessment → quiz question conversion
# ---------------------------------------------------------------------------

def assessment_to_quiz_questions(
    assessment: list[AssessmentQuestion],
    retrieved_chunks: list[RetrievedChunk],
    requested_type: QuizQuestionType,
    difficulty: QuizDifficulty,
    topic: str,
    validation_confidence: int,
    include_hints: bool = False,
) -> list[QuizQuestion]:
    chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    overview_topics = _title_terms(
        _ranked_terms(" ".join(chunk.text for chunk in retrieved_chunks), 6)
    )
    questions: list[QuizQuestion] = []
    for index, item in enumerate(assessment):
        citation = item.source_citation
        chunk = chunks_by_id.get(citation.chunk_id)
        item_topic = _choose_topic(
            topic, overview_topics, item.question, chunk.text if chunk else ""
        )
        q_type = _map_assessment_type(item.question_type, requested_type, item.options)
        grounding = min(100, max(45, int((item.grounding_score + validation_confidence) / 2)))
        confidence = min(100, max(45, int((item.confidence + validation_confidence) / 2)))
        bloom = infer_bloom_level(item.question)
        hint = ""
        if include_hints and chunk:
            key_terms = _title_terms(_ranked_terms(chunk.text, 2))
            hint = f"Hint: think about {', '.join(key_terms)}." if key_terms else ""

        questions.append(
            QuizQuestion(
                id=f"q-{uuid.uuid4().hex[:10]}",
                document_id=citation.document_name,
                topic=item_topic,
                question=item.question,
                question_type=q_type,
                difficulty=difficulty if difficulty != "adaptive" else _adaptive_label(index),
                options=item.options,
                correct_answer=item.correct_answer,
                explanation=item.explanation,
                hint=hint,
                bloom_level=bloom,
                source_reference=citation,
                retrieved_context=[chunk.text] if chunk else [citation.text_preview or ""],
                confidence=confidence,
                grounding_score=grounding,
                hallucination_risk="low" if grounding >= 75 else "medium",
            )
        )
    return questions


# ---------------------------------------------------------------------------
# AI Quality metrics
# ---------------------------------------------------------------------------

def ai_quality(confidence: int, questions: list[QuizQuestion]) -> AIQuality:
    if not questions:
        return AIQuality(
            grounding=0,
            answer_confidence=0,
            citation_quality=0,
            hallucination_risk="high",
            prompt_adherence=0,
            diversity_score=0,
        )
    grounding = int(mean(q.grounding_score for q in questions))
    answer_confidence = int(mean(q.confidence for q in questions))
    citation_quality = int(
        100 * mean(1.0 if q.source_reference.chunk_id else 0.0 for q in questions)
    )
    # Diversity: unique topics / total questions
    unique_topics = len({q.topic for q in questions})
    diversity = min(100, int(100 * unique_topics / max(1, len(questions))))
    # Prompt adherence: proportion of questions with non-empty explanation
    prompt_adherence = int(
        100 * mean(1.0 if q.explanation.strip() else 0.0 for q in questions)
    )

    risk = "low"
    if min(grounding, confidence, citation_quality) < 45:
        risk = "high"
    elif min(grounding, confidence, citation_quality) < 70:
        risk = "medium"
    return AIQuality(
        grounding=grounding,
        answer_confidence=answer_confidence,
        citation_quality=citation_quality,
        hallucination_risk=risk,
        prompt_adherence=prompt_adherence,
        diversity_score=diversity,
    )


# ---------------------------------------------------------------------------
# Quiz validation
# ---------------------------------------------------------------------------

def validate_quiz_questions(questions: list[QuizQuestion]) -> tuple[int, str, str]:
    if not questions:
        return 20, "insufficient_context", "No quiz questions were generated."

    quality_scores: list[int] = []
    issues: list[str] = []
    for question in questions:
        score = min(question.confidence, question.grounding_score)
        if not question.source_reference.chunk_id:
            score -= 25
            issues.append("missing source references")
        if question.question_type == "multiple_choice":
            unique_options = {opt.strip().lower() for opt in question.options}
            if len(question.options) < 4 or len(unique_options) != len(question.options):
                score -= 20
                issues.append("weak MCQ options")
            if question.correct_answer.strip().lower() not in unique_options:
                score -= 25
                issues.append("correct answer is not one of the options")
        if question.question_type == "true_false" and set(question.options) != {"True", "False"}:
            score -= 15
            issues.append("true/false options are malformed")
        if not question.explanation.strip():
            score -= 10
            issues.append("missing explanation")
        quality_scores.append(max(0, score))

    confidence = int(mean(quality_scores))
    if confidence >= 75:
        return (
            confidence,
            "grounded",
            "Quiz questions passed grounding, answer, citation, and explanation checks.",
        )
    if confidence >= 50:
        return (
            confidence,
            "partially_grounded",
            f"Quiz is usable, but quality checks found: "
            f"{', '.join(sorted(set(issues))) or 'limited evidence'}.",
        )
    return (
        confidence,
        "insufficient_context",
        f"Quiz validation failed: {', '.join(sorted(set(issues))) or 'insufficient source support'}.",
    )


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------

def build_flashcards(
    chunks: list[RetrievedChunk],
    count: int,
    topic: str,
) -> list[Flashcard]:
    cards: list[Flashcard] = []
    for chunk in _select_chunks(chunks, count, topic):
        terms = _title_terms(_ranked_terms(chunk.text, 3))
        focus = terms[0] if terms else "Key Concept"
        sentence = _best_sentence(chunk.text)
        # Generate a mnemonic hint from the next-best keyword
        mnemonic_term = terms[1] if len(terms) > 1 else ""
        mnemonic = (
            f"Remember: '{focus}' is related to '{mnemonic_term}'."
            if mnemonic_term
            else f"Think of '{focus}' as the key idea in this passage."
        )
        from datetime import datetime, timedelta, timezone
        next_review = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
        cards.append(
            Flashcard(
                id=f"fc-{uuid.uuid4().hex[:10]}",
                front=f"What should you remember about {focus}?",
                back=sentence,
                key_point=focus,
                topic=focus,
                source_reference=_citation_from_chunk(chunk),
                mnemonic_hint=mnemonic,
                next_review_date=next_review,
            )
        )
    return cards


# ---------------------------------------------------------------------------
# Practice Questions
# ---------------------------------------------------------------------------

def build_practice_questions(
    chunks: list[RetrievedChunk],
    count: int,
    topic: str,
    difficulty: str,
) -> list[PracticeQuestion]:
    questions: list[PracticeQuestion] = []
    for index, chunk in enumerate(_select_chunks(chunks, count, topic), start=1):
        terms = _title_terms(_ranked_terms(chunk.text, 3))
        focus = terms[0] if terms else "the concept"
        sentence = _best_sentence(chunk.text)
        bloom = "apply" if index % 2 == 0 else "understand"
        scenario = (
            f"A student is reviewing {focus} in {chunk.document_name}. "
            "Use the cited material to justify your answer."
        )
        prompt = (
            f"How would you apply {focus} in a real-world example, and why is it important?"
            if index % 2 == 0
            else f"Explain the main idea behind {focus} in your own words."
        )
        rubric = [
            f"Accurately describes {focus}",
            "Cites or references the source material",
            "Provides at least one concrete example" if bloom == "apply" else "Uses clear, concise language",
        ]
        questions.append(
            PracticeQuestion(
                id=f"pq-{uuid.uuid4().hex[:10]}",
                prompt=prompt,
                expected_answer=sentence,
                explanation="A strong answer should stay consistent with the cited source chunk.",
                scenario=scenario,
                topic=focus,
                difficulty=difficulty,
                bloom_level=bloom,  # type: ignore[arg-type]
                source_reference=_citation_from_chunk(chunk),
                rubric_points=rubric,
            )
        )
    return questions


# ---------------------------------------------------------------------------
# Performance Report
# ---------------------------------------------------------------------------

def build_performance_report(
    quiz_id: str,
    session_id: str,
    questions: list[QuizQuestion],
    answers: dict[str, str],
    elapsed_seconds: int | None = None,
) -> PerformanceReport:
    attempted = len(questions)
    correct_questions: list[QuizQuestion] = []
    incorrect_questions: list[QuizQuestion] = []
    for question in questions:
        answer = answers.get(question.id, "")
        if _normalize_answer(answer) == _normalize_answer(question.correct_answer):
            correct_questions.append(question)
        else:
            incorrect_questions.append(question)

    correct = len(correct_questions)
    score = int(round(100 * correct / max(1, attempted)))
    topic_performance = _performance_by(questions, answers, key=lambda q: q.topic)
    difficulty_performance = _performance_by(questions, answers, key=lambda q: q.difficulty)
    strongest = [row.topic for row in topic_performance if row.accuracy >= 80]
    weakest = [row.topic for row in topic_performance if row.accuracy < 70]
    weakest_topic = weakest[0] if weakest else (
        topic_performance[-1].topic if topic_performance else "the uploaded material"
    )
    recommendation = (
        f"You appear weakest in '{weakest_topic}'. Generate 5 targeted questions, "
        "3 flashcards, and 1 concept explanation before attempting a harder quiz."
    )
    study_plan = (
        f"You scored {score}%. "
        + (
            f"Focus on reviewing '{weakest_topic}' — generate targeted flashcards and a practice set."
            if score < 70
            else "You're doing well! Attempt a harder quiz or explore an adjacent topic."
        )
    )
    # Percentile estimate (simple heuristic: 1% per score point)
    percentile = min(99, max(1, score))
    # Build learning path
    learning_path = _build_learning_path(weakest_topic, score, incorrect_questions)

    return PerformanceReport(
        quiz_id=quiz_id,
        session_id=session_id,
        score=score,
        accuracy=score,
        questions_attempted=attempted,
        correct_answers=correct,
        topic_performance=topic_performance,
        difficulty_performance=difficulty_performance,
        strongest_topics=strongest,
        weakest_topics=weakest,
        incorrect_questions=incorrect_questions,
        recommended_revision=recommendation,
        study_plan=study_plan,
        learning_path=learning_path,
        elapsed_seconds=elapsed_seconds,
        percentile_estimate=percentile,
    )


def _build_learning_path(
    weakest_topic: str,
    score: int,
    incorrect_questions: list[QuizQuestion],
) -> list[LearningPathStep]:
    """Generate a personalised step-by-step learning path."""
    steps: list[LearningPathStep] = []
    step = 1

    if incorrect_questions:
        steps.append(LearningPathStep(
            step=step, action=f"Review answers for {len(incorrect_questions)} incorrect question(s)",
            topic=weakest_topic, difficulty="easy", estimated_minutes=5, resource_type="reading",
        ))
        step += 1

    steps.append(LearningPathStep(
        step=step, action=f"Study {weakest_topic} flashcards (3 cards)",
        topic=weakest_topic, difficulty="easy", estimated_minutes=5, resource_type="flashcard",
    ))
    step += 1

    steps.append(LearningPathStep(
        step=step, action=f"Attempt a targeted practice question on {weakest_topic}",
        topic=weakest_topic, difficulty="medium", estimated_minutes=10, resource_type="practice",
    ))
    step += 1

    difficulty = "hard" if score >= 70 else "medium"
    steps.append(LearningPathStep(
        step=step, action=f"Re-take a {difficulty} quiz on {weakest_topic}",
        topic=weakest_topic, difficulty=difficulty, estimated_minutes=15, resource_type="quiz",
    ))
    return steps


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------

def trace_event(agent: str, message: str) -> AgentTraceEvent:
    return AgentTraceEvent(
        agent=agent,
        status="completed",
        message=message,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _ranked_terms(text: str, limit: int) -> list[str]:
    terms = [
        token
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", text.lower())
        if token not in STOPWORDS
    ]
    return [term for term, _count in Counter(terms).most_common(limit)]


def _title_terms(terms: list[str]) -> list[str]:
    return [term.replace("-", " ").title() for term in terms]


def _average_sentence_words(text: str) -> float:
    sentences = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if not sentences:
        return 0.0
    return mean(len(s.split()) for s in sentences)


def _choose_topic(requested: str, topics: list[str], question: str, context: str) -> str:
    if requested.lower() != "all topics":
        return requested
    haystack = f"{question} {context}".lower()
    for topic in topics:
        if topic.lower() in haystack:
            return topic
    return topics[0] if topics else "General"


def _map_assessment_type(
    question_type: str, requested_type: QuizQuestionType, options: list[str]
) -> QuizQuestionType:
    if requested_type != "mixed":
        return requested_type
    if question_type == "true_false" or set(options) == {"True", "False"}:
        return "true_false"
    if question_type == "short_answer" or not options:
        return "short_answer"
    return "multiple_choice"


def _adaptive_label(index: int) -> str:
    return ["easy", "medium", "hard", "medium"][index % 4]


def _select_chunks(
    chunks: list[RetrievedChunk], count: int, topic: str
) -> list[RetrievedChunk]:
    filtered = chunks
    if topic.lower() != "all topics":
        filtered = [c for c in chunks if topic.lower() in c.text.lower()]
    filtered = filtered or chunks
    if not filtered:
        return []
    return [filtered[i % len(filtered)] for i in range(count)]


def _best_sentence(text: str) -> str:
    sentences = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if not sentences:
        return text[:280].strip()
    sentences.sort(key=lambda s: len(_ranked_terms(s, 5)), reverse=True)
    return sentences[0][:320]


def _citation_from_chunk(chunk: RetrievedChunk) -> Citation:
    return Citation(
        document_name=chunk.document_name,
        page_number=chunk.page_number,
        chunk_id=chunk.chunk_id,
        text_preview=chunk.text[:220].strip(),
    )


def _performance_by(
    questions: list[QuizQuestion],
    answers: dict[str, str],
    key,
) -> list[TopicPerformance]:
    buckets: dict[str, list[QuizQuestion]] = defaultdict(list)
    for q in questions:
        buckets[key(q)].append(q)

    rows: list[TopicPerformance] = []
    for name, bucket in buckets.items():
        correct = sum(
            1
            for q in bucket
            if _normalize_answer(answers.get(q.id, ""))
            == _normalize_answer(q.correct_answer)
        )
        accuracy = int(round(100 * correct / max(1, len(bucket))))
        rows.append(
            TopicPerformance(
                topic=name,
                attempted=len(bucket),
                correct=correct,
                accuracy=accuracy,
            )
        )
    rows.sort(key=lambda row: row.accuracy)
    return rows


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())
