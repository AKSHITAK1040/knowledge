"""Pydantic request and response models for KnowledgeOS Quiz Generator.

Data Model Design:
- All PII fields are explicitly typed and documented for privacy compliance.
- Schemas enforce strict validation ranges to prevent injection or abuse.
- Every quiz, session, and submission carries a full audit trail.
- LLM quality metrics are embedded in every learning artifact response.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Literal type aliases
# ---------------------------------------------------------------------------

RouteName = Literal[
    "document_question",
    "conversational_followup",
    "assessment_generation",
    "general_query",
]
ValidationStatus = Literal["grounded", "partially_grounded", "insufficient_context"]
QuestionType = Literal["mcq", "short_answer", "true_false"]
QuizQuestionType = Literal["multiple_choice", "true_false", "short_answer", "mixed"]
QuizDifficulty = Literal["easy", "medium", "hard", "adaptive"]
LearningLevel = Literal["remember", "understand", "apply", "analyze", "evaluate"]
SpacedRepetitionInterval = Literal["again", "hard", "good", "easy"]


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------


class AgentTraceEvent(BaseModel):
    """A single step in the multi-agent orchestration trace."""

    agent: str
    status: str
    message: str
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )


class Citation(BaseModel):
    """Source reference pointing to a specific chunk inside an indexed document."""

    document_name: str
    page_number: int
    chunk_id: str
    text_preview: str | None = None


class RetrievedChunk(BaseModel):
    """A text chunk returned by the vector store with its similarity score."""

    text: str
    document_name: str
    page_number: int
    chunk_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Upload / Document
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    """Response after a document is ingested and indexed."""

    status: str
    document_name: str
    chunks_created: int
    pages: int = 0
    extracted_topics: list[str] = Field(default_factory=list)
    estimated_difficulty: str = "medium"
    key_concepts: list[str] = Field(default_factory=list)
    processing_status: str = "indexed"
    word_count: int = 0
    language_hint: str = "en"


class DocumentsResponse(BaseModel):
    documents: list[str] = Field(default_factory=list)


class DocumentOverview(BaseModel):
    """Lightweight knowledge-map derived from indexed chunks."""

    document_name: str
    pages: int = 0
    chunks: int = 0
    extracted_topics: list[str] = Field(default_factory=list)
    estimated_difficulty: str = "medium"
    key_concepts: list[str] = Field(default_factory=list)
    processing_status: str = "indexed"
    # New: readability & coverage signals
    avg_sentence_words: float = 0.0
    vocabulary_richness: float = 0.0


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """A conversational query tied to a session. session_id is NOT a PII field."""

    session_id: str = "demo-session"
    query: str

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: int = Field(ge=0, le=100)
    validation_status: ValidationStatus
    validation_reason: str
    agent_trace: list[AgentTraceEvent] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    response_time_ms: int = 0


class ClearConversationResponse(BaseModel):
    status: str
    session_id: str


# ---------------------------------------------------------------------------
# Assessment (raw agent output, internal)
# ---------------------------------------------------------------------------


class AssessmentRequest(BaseModel):
    session_id: str = "demo-session"
    query: str = "Create an assessment from the uploaded document"
    question_count: int = Field(default=5, ge=1, le=10)
    question_type: QuestionType = "mcq"


class AssessmentQuestion(BaseModel):
    """A raw question produced by the Assessment Agent before quiz enrichment."""

    question: str
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    source_citation: Citation
    topic: str = "General"
    difficulty: str = "medium"
    question_type: QuestionType = "mcq"
    confidence: int = Field(default=75, ge=0, le=100)
    grounding_score: int = Field(default=75, ge=0, le=100)
    # Bloom's taxonomy level tag
    bloom_level: LearningLevel = "understand"
    # Distractor quality score (MCQ only, 0-100)
    distractor_quality: int = Field(default=70, ge=0, le=100)


class AssessmentResponse(BaseModel):
    assessment: list[AssessmentQuestion] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: int = Field(ge=0, le=100)
    validation_status: ValidationStatus
    validation_reason: str
    agent_trace: list[AgentTraceEvent] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    api: str
    vector_database: dict[str, Any]
    embedding_model: dict[str, Any]
    llm: dict[str, Any]
    # New: component-level health details
    memory_store: dict[str, Any] = Field(default_factory=dict)
    uptime_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Quiz
# ---------------------------------------------------------------------------


class QuizGenerateRequest(BaseModel):
    """Parameters for generating a grounded quiz from an indexed document."""

    session_id: str = "demo-session"
    document_name: str | None = None
    question_count: int = Field(default=5, ge=1, le=30)
    question_type: QuizQuestionType = "multiple_choice"
    difficulty: QuizDifficulty = "medium"
    topic: str = "All Topics"
    learning_level: LearningLevel = "understand"
    # New: learner-preference hints
    include_explanations: bool = True
    include_hints: bool = False
    language: str = "en"


class QuizQuestion(BaseModel):
    """An enriched, source-backed question ready for learner interaction."""

    id: str
    document_id: str
    topic: str
    question: str
    question_type: QuizQuestionType
    difficulty: str
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    hint: str = ""
    bloom_level: LearningLevel = "understand"
    source_reference: Citation
    retrieved_context: list[str] = Field(default_factory=list)
    confidence: int = Field(ge=0, le=100)
    grounding_score: int = Field(ge=0, le=100)
    hallucination_risk: str = "low"
    # Spaced repetition metadata
    ease_factor: float = Field(default=2.5, ge=1.3, le=5.0)
    interval_days: int = Field(default=1, ge=0)
    repetitions: int = Field(default=0, ge=0)


class AIQuality(BaseModel):
    """LLM output quality dimensions for transparency and audit."""

    grounding: int = Field(ge=0, le=100)
    answer_confidence: int = Field(ge=0, le=100)
    citation_quality: int = Field(ge=0, le=100)
    hallucination_risk: str = "low"
    prompt_adherence: int = Field(default=80, ge=0, le=100)
    diversity_score: int = Field(default=70, ge=0, le=100)


class QuizGenerateResponse(BaseModel):
    quiz_id: str
    questions: list[QuizQuestion] = Field(default_factory=list)
    document_overview: DocumentOverview | None = None
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: int = Field(ge=0, le=100)
    validation_status: ValidationStatus
    validation_reason: str
    ai_quality: AIQuality
    agent_trace: list[AgentTraceEvent] = Field(default_factory=list)
    generated_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )
    estimated_completion_minutes: int = 0


class QuizValidationRequest(BaseModel):
    questions: list[QuizQuestion] = Field(default_factory=list)


class QuizValidationResponse(BaseModel):
    confidence_score: int = Field(ge=0, le=100)
    validation_status: ValidationStatus
    validation_reason: str
    ai_quality: AIQuality


class QuizSubmitRequest(BaseModel):
    """Learner quiz submission. answers maps question_id → chosen_answer string."""

    session_id: str = "demo-session"
    answers: dict[str, str] = Field(default_factory=dict)
    elapsed_seconds: int | None = None
    # Spaced repetition ratings per question: question_id → interval label
    sr_ratings: dict[str, SpacedRepetitionInterval] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Performance / Analytics
# ---------------------------------------------------------------------------


class TopicPerformance(BaseModel):
    topic: str
    attempted: int
    correct: int
    accuracy: int = Field(ge=0, le=100)


class LearningPathStep(BaseModel):
    """A single recommended action in a personalised learning path."""

    step: int
    action: str  # e.g. "Review flashcards", "Attempt quiz"
    topic: str
    difficulty: str
    estimated_minutes: int
    resource_type: str  # "flashcard" | "quiz" | "practice" | "reading"


class PerformanceReport(BaseModel):
    quiz_id: str
    session_id: str
    score: int = Field(ge=0, le=100)
    accuracy: int = Field(ge=0, le=100)
    questions_attempted: int
    correct_answers: int
    topic_performance: list[TopicPerformance] = Field(default_factory=list)
    difficulty_performance: list[TopicPerformance] = Field(default_factory=list)
    strongest_topics: list[str] = Field(default_factory=list)
    weakest_topics: list[str] = Field(default_factory=list)
    incorrect_questions: list[QuizQuestion] = Field(default_factory=list)
    recommended_revision: str
    study_plan: str
    # New: Personalised learning path
    learning_path: list[LearningPathStep] = Field(default_factory=list)
    elapsed_seconds: int | None = None
    percentile_estimate: int = Field(default=50, ge=0, le=100)
    submitted_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------


class FlashcardGenerateRequest(BaseModel):
    session_id: str = "demo-session"
    document_name: str | None = None
    count: int = Field(default=5, ge=1, le=20)
    topic: str = "All Topics"
    difficulty: QuizDifficulty = "medium"


class Flashcard(BaseModel):
    id: str
    front: str
    back: str
    key_point: str
    topic: str
    source_reference: Citation
    mnemonic_hint: str = ""
    known: bool = False
    marked_for_revision: bool = False
    # Spaced repetition
    ease_factor: float = Field(default=2.5, ge=1.3, le=5.0)
    interval_days: int = Field(default=1, ge=0)
    repetitions: int = Field(default=0, ge=0)
    next_review_date: str = ""


class FlashcardGenerateResponse(BaseModel):
    cards: list[Flashcard] = Field(default_factory=list)
    agent_trace: list[AgentTraceEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Spaced Repetition
# ---------------------------------------------------------------------------


class SpacedRepetitionUpdateRequest(BaseModel):
    """SM-2 algorithm update for a flashcard or quiz question."""

    item_id: str
    item_type: Literal["flashcard", "quiz_question"]
    rating: SpacedRepetitionInterval


class SpacedRepetitionUpdateResponse(BaseModel):
    item_id: str
    new_interval_days: int
    new_ease_factor: float
    next_review_date: str
    message: str


# ---------------------------------------------------------------------------
# Practice Questions
# ---------------------------------------------------------------------------


class PracticeGenerateRequest(BaseModel):
    session_id: str = "demo-session"
    document_name: str | None = None
    count: int = Field(default=5, ge=1, le=20)
    topic: str = "All Topics"
    difficulty: QuizDifficulty = "medium"
    learning_level: LearningLevel = "apply"


class PracticeQuestion(BaseModel):
    id: str
    prompt: str
    expected_answer: str
    explanation: str
    scenario: str | None = None
    topic: str
    difficulty: str
    bloom_level: LearningLevel = "apply"
    source_reference: Citation
    rubric_points: list[str] = Field(default_factory=list)


class PracticeGenerateResponse(BaseModel):
    questions: list[PracticeQuestion] = Field(default_factory=list)
    agent_trace: list[AgentTraceEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Revision / Learning Path
# ---------------------------------------------------------------------------


class RevisionGenerateRequest(BaseModel):
    session_id: str = "demo-session"
    quiz_id: str | None = None


class RevisionRecommendation(BaseModel):
    weakest_topic: str
    recommendation: str
    targeted_questions: int = 5
    flashcards: int = 3
    concept_explanations: int = 1
    learning_path: list[LearningPathStep] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Analytics / Dashboard
# ---------------------------------------------------------------------------


class SessionSummary(BaseModel):
    session_id: str
    total_quizzes: int
    avg_score: float
    total_questions_answered: int
    favourite_topic: str
    streak_days: int
    last_active: str


class SystemMetrics(BaseModel):
    """Non-PII system-level telemetry for operations teams."""

    total_documents: int
    total_chunks: int
    total_quiz_sessions: int
    total_submissions: int
    avg_confidence_score: float
    vector_store_provider: str
    llm_mode: str
    uptime_seconds: float


# ---------------------------------------------------------------------------
# BRD / HLD Reference Models
# ---------------------------------------------------------------------------


class ComponentStatus(BaseModel):
    name: str
    status: Literal["healthy", "degraded", "offline"]
    detail: str = ""


class ArchitectureSummary(BaseModel):
    """High-level architecture snapshot for BRD/HLD documentation and demo."""

    components: list[ComponentStatus] = Field(default_factory=list)
    agent_count: int
    workflow_engine: str
    vector_store: str
    llm_backend: str
    embedding_model: str
    data_persistence: str
    security_notes: list[str] = Field(default_factory=list)
    design_decisions: list[str] = Field(default_factory=list)
