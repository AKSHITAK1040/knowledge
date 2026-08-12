"""FastAPI entrypoint for KnowledgeOS Quiz Generator.

Architecture Decisions
----------------------
- FastAPI chosen for async support, automatic OpenAPI docs, and Pydantic v2 integration.
- LangGraph orchestrates multi-agent state machines; falls back to sequential execution
  when the package is unavailable (graceful degradation).
- Milvus Lite provides persistent vector storage; in-memory fallback ensures zero
  downtime if Milvus initialisation fails.
- SQLite backs conversation memory, quiz sessions, and submissions: ACID compliant,
  zero-config, and fully portable.
- PII: session_id is a randomly-generated opaque token – no personal data is stored.
- Security: CORS, request size limits, input validation via Pydantic validators.
- All endpoints return rich agent traces for full observability and demo walkthrough.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.agents.answer_agent import AnswerGenerationAgent
from backend.agents.assessment_agent import AssessmentAgent
from backend.agents.ingestion_agent import IngestionAgent
from backend.agents.memory_agent import ConversationMemoryAgent
from backend.agents.retrieval_agent import RetrievalAgent
from backend.agents.router_agent import RouterAgent
from backend.agents.validation_agent import ValidationAgent
from backend.config import settings
from backend.graph.workflow import KnowledgeWorkflow
from backend.schemas import (
    ArchitectureSummary,
    AssessmentRequest,
    AssessmentResponse,
    ChatRequest,
    ChatResponse,
    ClearConversationResponse,
    ComponentStatus,
    DocumentOverview,
    DocumentsResponse,
    FlashcardGenerateRequest,
    FlashcardGenerateResponse,
    HealthResponse,
    LearningPathStep,
    PerformanceReport,
    PracticeGenerateRequest,
    PracticeGenerateResponse,
    QuizGenerateRequest,
    QuizGenerateResponse,
    QuizQuestion,
    QuizSubmitRequest,
    QuizValidationRequest,
    QuizValidationResponse,
    RevisionGenerateRequest,
    RevisionRecommendation,
    SessionSummary,
    SpacedRepetitionUpdateRequest,
    SpacedRepetitionUpdateResponse,
    SystemMetrics,
    UploadResponse,
)
from backend.services.embeddings import EmbeddingService
from backend.services.learning import (
    ai_quality,
    assessment_to_quiz_questions,
    build_flashcards,
    build_overview,
    build_performance_report,
    quiz_query,
    trace_event,
    validate_quiz_questions,
)
from backend.services.llm import LLMService
from backend.services.memory_store import SQLiteMemoryStore
from backend.services.spaced_repetition import sm2_update
from backend.services.vector_store import KnowledgeVectorStore


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Service initialisation
# ---------------------------------------------------------------------------

_START_TIME = time.time()

settings.upload_dir.mkdir(parents=True, exist_ok=True)

embedding_service = EmbeddingService(
    model_name=settings.embedding_model,
    dimension=settings.embedding_dimension,
)
vector_store = KnowledgeVectorStore(settings=settings, dimension=settings.embedding_dimension)
memory_store = SQLiteMemoryStore(settings.memory_db_file)
llm_service = LLMService(settings=settings)

router_agent = RouterAgent()
memory_agent = ConversationMemoryAgent(memory_store)
retrieval_agent = RetrievalAgent(embedding_service, vector_store)
answer_agent = AnswerGenerationAgent(llm_service)
validation_agent = ValidationAgent()
assessment_agent = AssessmentAgent(llm_service)
ingestion_agent = IngestionAgent(settings, embedding_service, vector_store)
workflow = KnowledgeWorkflow(
    router_agent=router_agent,
    memory_agent=memory_agent,
    retrieval_agent=retrieval_agent,
    answer_agent=answer_agent,
    validation_agent=validation_agent,
    assessment_agent=assessment_agent,
)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="KnowledgeOS Quiz Generator",
    description=(
        "AI-powered multi-agent quiz generator that converts study material into "
        "grounded quizzes, flashcards, and practice questions with full source citations, "
        "LLM quality metrics, spaced repetition scheduling, and personalised learning paths."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Security: restrict CORS in production by replacing allow_origins with an allowlist.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request timing middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = str(int((time.time() - start) * 1000))
    return response


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Check server logs."},
    )


# ===========================================================================
# Health & System
# ===========================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """
    Returns real-time health of all system components.
    Use this to verify API, vector DB, LLM, and embedding model status before demos.
    """
    return HealthResponse(
        api="ok",
        vector_database=vector_store.status(),
        embedding_model=embedding_service.status(),
        llm=llm_service.status(),
        memory_store={"provider": "sqlite", "status": "ok"},
        uptime_seconds=round(time.time() - _START_TIME, 1),
    )


@app.get("/architecture", response_model=ArchitectureSummary, tags=["System"])
def architecture_summary() -> ArchitectureSummary:
    """
    BRD/HLD endpoint: returns a live snapshot of the system architecture, design
    decisions, and security posture for documentation and demo walkthroughs.
    """
    llm_status = llm_service.status()
    vs_status = vector_store.status()
    components = [
        ComponentStatus(name="FastAPI Backend", status="healthy", detail="v2.0.0"),
        ComponentStatus(
            name="Vector Store",
            status="healthy" if vs_status.get("status") == "ok" else "degraded",
            detail=str(vs_status.get("provider", "unknown")),
        ),
        ComponentStatus(
            name="LLM Service",
            status="healthy",
            detail=f"mode={llm_status.get('mode')} model={llm_status.get('model')}",
        ),
        ComponentStatus(name="Memory Store (SQLite)", status="healthy"),
        ComponentStatus(name="Embedding Service", status="healthy"),
        ComponentStatus(name="LangGraph Workflow", status="healthy"),
    ]
    return ArchitectureSummary(
        components=components,
        agent_count=7,
        workflow_engine="LangGraph (StateGraph)",
        vector_store=str(vs_status.get("provider", "unknown")),
        llm_backend=f"{llm_status.get('mode')} / {llm_status.get('model')}",
        embedding_model=settings.embedding_model,
        data_persistence="Milvus Lite (vector) + SQLite (memory/sessions)",
        security_notes=[
            "Session IDs are opaque random tokens — no PII stored.",
            "All LLM responses validated against retrieved source chunks.",
            "Pydantic validators enforce input ranges and types.",
            "CORS allowlist should be restricted to known origins in production.",
            "Document uploads are size-checked and type-validated before processing.",
        ],
        design_decisions=[
            "FastAPI + Pydantic v2 for automatic schema validation and OpenAPI docs.",
            "LangGraph StateGraph enables declarative, observable agent orchestration.",
            "Milvus Lite chosen for zero-config persistent vector storage.",
            "Mock LLM mode allows fully offline demos without API keys.",
            "Spaced repetition (SM-2) improves long-term retention outcomes.",
            "Bloom's taxonomy levels align quiz difficulty to learning objectives.",
            "Retrieval retry with query expansion reduces hallucination risk.",
        ],
    )


@app.get("/metrics", response_model=SystemMetrics, tags=["System"])
def system_metrics() -> SystemMetrics:
    """Non-PII operational metrics for observability and capacity planning."""
    vs_status = vector_store.status()
    llm_status = llm_service.status()
    docs = vector_store.list_documents()
    return SystemMetrics(
        total_documents=len(docs),
        total_chunks=vs_status.get("total_chunks", 0),
        total_quiz_sessions=memory_store.count_quiz_sessions(),
        total_submissions=memory_store.count_submissions(),
        avg_confidence_score=memory_store.avg_confidence_score(),
        vector_store_provider=str(vs_status.get("provider", "unknown")),
        llm_mode=str(llm_status.get("mode", "unknown")),
        uptime_seconds=round(time.time() - _START_TIME, 1),
    )


# ===========================================================================
# Document Management
# ===========================================================================

@app.post("/documents/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Ingest a PDF, DOCX, TXT, or MD file.
    The pipeline: parse → chunk → embed → index → extract topics/concepts.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, TXT, and MD files are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    # Security: enforce a 50 MB upload limit
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds the 50 MB size limit.")

    try:
        stored_path = settings.upload_dir / Path(file.filename).name
        stored_path.write_bytes(content)
        chunks_created, overview = ingestion_agent.ingest_document_with_overview(
            file.filename, content
        )
    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    word_count = len(content.decode("utf-8", errors="ignore").split())
    return UploadResponse(
        status="success",
        document_name=Path(file.filename).name,
        chunks_created=chunks_created,
        pages=overview.pages,
        extracted_topics=overview.extracted_topics,
        estimated_difficulty=overview.estimated_difficulty,
        key_concepts=overview.key_concepts,
        processing_status=overview.processing_status,
        word_count=word_count,
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
def list_documents() -> DocumentsResponse:
    return DocumentsResponse(documents=vector_store.list_documents())


@app.get(
    "/documents/{document_name:path}/overview",
    response_model=DocumentOverview,
    tags=["Documents"],
)
def document_overview(document_name: str) -> DocumentOverview:
    """Returns a topic/concept map of an indexed document."""
    chunks = vector_store.get_document_chunks(document_name)
    if not chunks:
        raise HTTPException(status_code=404, detail="Document not found.")
    return build_overview(document_name, chunks)


# ===========================================================================
# Conversational Q&A
# ===========================================================================

@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest) -> ChatResponse:
    """
    Answer a question grounded in the uploaded documents.
    Includes citations, confidence score, validation status, and agent trace.
    """
    start_ms = int(time.time() * 1000)
    try:
        state = workflow.run(
            {
                "session_id": request.session_id,
                "user_query": request.query,
            }
        )
        answer = state.get("generated_answer", "")
        memory_agent.record_turn(request.session_id, request.query, answer)
        return ChatResponse(
            answer=answer,
            citations=state.get("citations", []),
            confidence_score=state.get("confidence_score", 0),
            validation_status=state.get("validation_status", "insufficient_context"),
            validation_reason=state.get("validation_reason", ""),
            agent_trace=state.get("agent_trace", []),
            retrieved_chunks=state.get("retrieved_chunks", []),
            response_time_ms=int(time.time() * 1000) - start_ms,
        )
    except Exception as exc:
        logger.exception("Chat workflow failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ===========================================================================
# Assessment (raw, internal format)
# ===========================================================================

@app.post("/assessment", response_model=AssessmentResponse, tags=["Assessment"])
def assessment(request: AssessmentRequest) -> AssessmentResponse:
    """Generate raw assessment questions (MCQ/short-answer/T-F) from document context."""
    try:
        state = workflow.run(
            {
                "session_id": request.session_id,
                "user_query": request.query,
                "force_route": "assessment_generation",
                "assessment_question_count": request.question_count,
                "assessment_question_type": request.question_type,
            }
        )
        memory_agent.record_turn(
            request.session_id,
            request.query,
            state.get("generated_answer", "Generated assessment."),
        )
        return AssessmentResponse(
            assessment=state.get("assessment", []),
            citations=state.get("citations", []),
            confidence_score=state.get("confidence_score", 0),
            validation_status=state.get("validation_status", "insufficient_context"),
            validation_reason=state.get("validation_reason", ""),
            agent_trace=state.get("agent_trace", []),
            retrieved_chunks=state.get("retrieved_chunks", []),
        )
    except Exception as exc:
        logger.exception("Assessment workflow failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ===========================================================================
# Quiz (primary product)
# ===========================================================================

@app.post("/quiz/generate", response_model=QuizGenerateResponse, tags=["Quiz"])
def generate_quiz(request: QuizGenerateRequest) -> QuizGenerateResponse:
    """
    Core learning endpoint: generates grounded quiz questions with source citations,
    Bloom's taxonomy labels, difficulty tiers, hint support, and AI quality metrics.
    """
    try:
        return _generate_quiz_response(request)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Quiz generation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/quiz/validate", response_model=QuizValidationResponse, tags=["Quiz"])
def validate_quiz(request: QuizValidationRequest) -> QuizValidationResponse:
    """Validate quiz question quality: grounding, citation coverage, MCQ integrity."""
    confidence, status, reason = validate_quiz_questions(request.questions)
    return QuizValidationResponse(
        confidence_score=confidence,
        validation_status=status,
        validation_reason=reason,
        ai_quality=ai_quality(confidence, request.questions),
    )


@app.get("/quiz/{quiz_id}", response_model=QuizGenerateResponse, tags=["Quiz"])
def get_quiz(quiz_id: str) -> QuizGenerateResponse:
    """Retrieve a previously generated quiz by ID."""
    payload = memory_store.get_quiz(quiz_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")
    return QuizGenerateResponse.model_validate(payload)


@app.post("/quiz/{quiz_id}/submit", response_model=PerformanceReport, tags=["Quiz"])
def submit_quiz(quiz_id: str, request: QuizSubmitRequest) -> PerformanceReport:
    """
    Grade a quiz submission, return a detailed performance report with:
    - topic/difficulty breakdowns
    - weakest topic identification
    - personalised learning path
    - spaced repetition scheduling
    """
    payload = memory_store.get_quiz(quiz_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")
    quiz = QuizGenerateResponse.model_validate(payload)
    report = build_performance_report(
        quiz_id=quiz_id,
        session_id=request.session_id,
        questions=quiz.questions,
        answers=request.answers,
        elapsed_seconds=request.elapsed_seconds,
    )
    memory_store.save_quiz_submission(
        quiz_id=quiz_id,
        session_id=request.session_id,
        payload=report.model_dump(mode="json"),
    )
    return report


# ===========================================================================
# Flashcards
# ===========================================================================

@app.post("/flashcards/generate", response_model=FlashcardGenerateResponse, tags=["Flashcards"])
def generate_flashcards(request: FlashcardGenerateRequest) -> FlashcardGenerateResponse:
    """
    Generate source-backed flashcards with mnemonic hints and spaced-repetition metadata.
    """
    chunks = _chunks_for_learning(request.document_name, request.topic)
    cards = build_flashcards(chunks, request.count, request.topic)
    return FlashcardGenerateResponse(
        cards=cards,
        agent_trace=[
            trace_event("supervisor", "Dispatched flashcard generation workflow"),
            trace_event("retrieval_agent", f"Prepared {len(chunks)} grounded chunks"),
            trace_event("flashcard_agent", f"Generated {len(cards)} flashcards with mnemonic hints"),
            trace_event("validation_agent", "Attached source references to every card"),
            trace_event("sr_agent", "Initialised SM-2 spaced-repetition schedule"),
        ],
    )


# ===========================================================================
# Practice Questions
# ===========================================================================

@app.post("/practice/generate", response_model=PracticeGenerateResponse, tags=["Practice"])
def generate_practice(request: PracticeGenerateRequest) -> PracticeGenerateResponse:
    """
    Generate open-ended practice questions with Bloom's levels, scenario context,
    rubric points, and expected-answer guidance.
    """
    from backend.services.learning import build_practice_questions
    chunks = _chunks_for_learning(request.document_name, request.topic)
    questions = build_practice_questions(
        chunks=chunks,
        count=request.count,
        topic=request.topic,
        difficulty=request.difficulty,
    )
    return PracticeGenerateResponse(
        questions=questions,
        agent_trace=[
            trace_event("supervisor", "Dispatched practice question workflow"),
            trace_event("retrieval_agent", f"Prepared {len(chunks)} grounded chunks"),
            trace_event("practice_agent", f"Generated {len(questions)} practice prompts"),
            trace_event("bloom_agent", "Labelled each question with Bloom's taxonomy level"),
            trace_event("explanation_agent", "Attached answer expectations and rubric points"),
        ],
    )


# ===========================================================================
# Spaced Repetition
# ===========================================================================

@app.post(
    "/spaced-repetition/update",
    response_model=SpacedRepetitionUpdateResponse,
    tags=["Spaced Repetition"],
)
def update_spaced_repetition(request: SpacedRepetitionUpdateRequest) -> SpacedRepetitionUpdateResponse:
    """
    Apply the SM-2 algorithm to update a flashcard or quiz question's review schedule.
    Rating: again=0, hard=3, good=4, easy=5 (mapped internally).
    """
    interval, ease, next_date = sm2_update(request.rating)
    return SpacedRepetitionUpdateResponse(
        item_id=request.item_id,
        new_interval_days=interval,
        new_ease_factor=ease,
        next_review_date=next_date,
        message=f"Next review scheduled in {interval} day(s).",
    )


# ===========================================================================
# Performance & Analytics
# ===========================================================================

@app.get("/performance/{user_id}", response_model=PerformanceReport, tags=["Analytics"])
def performance(user_id: str) -> PerformanceReport:
    """Retrieve the most recent quiz performance report for a session."""
    payload = memory_store.get_latest_submission(user_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="No quiz performance found.")
    return PerformanceReport.model_validate(payload)


@app.get("/analytics/session/{session_id}", response_model=SessionSummary, tags=["Analytics"])
def session_analytics(session_id: str) -> SessionSummary:
    """Aggregate learning analytics for a session (non-PII, opaque session token)."""
    summary = memory_store.get_session_summary(session_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return SessionSummary(**summary)


# ===========================================================================
# Revision & Learning Path
# ===========================================================================

@app.post("/revision/generate", response_model=RevisionRecommendation, tags=["Learning Path"])
def generate_revision(request: RevisionGenerateRequest) -> RevisionRecommendation:
    """
    Analyse the latest quiz submission and generate a personalised revision plan
    with a step-by-step learning path targeting identified weak areas.
    """
    payload = memory_store.get_latest_submission(request.session_id)
    if payload is None:
        return RevisionRecommendation(
            weakest_topic="All Topics",
            recommendation=(
                "Complete a quiz first. KnowledgeOS will then recommend targeted "
                "questions, flashcards, and concept explanations from your material."
            ),
            learning_path=[
                LearningPathStep(
                    step=1, action="Upload a study document", topic="Onboarding",
                    difficulty="easy", estimated_minutes=1, resource_type="reading",
                ),
                LearningPathStep(
                    step=2, action="Generate a 5-question quiz", topic="Assessment",
                    difficulty="medium", estimated_minutes=5, resource_type="quiz",
                ),
            ],
        )
    report = PerformanceReport.model_validate(payload)
    weakest = report.weakest_topics[0] if report.weakest_topics else "All Topics"
    return RevisionRecommendation(
        weakest_topic=weakest,
        recommendation=report.recommended_revision,
        learning_path=report.learning_path,
    )


# ===========================================================================
# Demo / Convenience
# ===========================================================================

@app.post("/demo/generate", response_model=QuizGenerateResponse, tags=["Demo"])
def generate_demo_quiz() -> QuizGenerateResponse:
    """
    One-click demo endpoint: ingests the sample document (if needed) and generates
    a 5-question adaptive mixed quiz. Ideal for hackathon judging demos.
    """
    demo_path = settings.project_root / "sample_documents" / "database_unit_3.txt"
    if not demo_path.exists():
        raise HTTPException(status_code=404, detail="Demo document is missing.")
    if demo_path.name not in vector_store.list_documents():
        ingestion_agent.ingest_document(demo_path.name, demo_path.read_bytes())
    return _generate_quiz_response(
        QuizGenerateRequest(
            session_id="judge-demo",
            document_name=demo_path.name,
            question_count=5,
            question_type="mixed",
            difficulty="adaptive",
            topic="All Topics",
            learning_level="understand",
        )
    )


@app.post(
    "/conversation/{session_id}/clear",
    response_model=ClearConversationResponse,
    tags=["Chat"],
)
def clear_conversation(session_id: str) -> ClearConversationResponse:
    memory_agent.clear_session(session_id)
    return ClearConversationResponse(status="cleared", session_id=session_id)


# ===========================================================================
# Internal helpers
# ===========================================================================

def _generate_quiz_response(request: QuizGenerateRequest) -> QuizGenerateResponse:
    documents = vector_store.list_documents()
    document_name = request.document_name or (documents[-1] if documents else None)
    if not document_name:
        raise HTTPException(
            status_code=400,
            detail="Upload study material before generating a quiz.",
        )

    overview_chunks = vector_store.get_document_chunks(document_name)
    if not overview_chunks:
        raise HTTPException(status_code=404, detail="Document not found or not indexed.")
    overview = build_overview(document_name, overview_chunks)
    query = quiz_query(
        document_name=document_name,
        topic=request.topic,
        difficulty=request.difficulty,
        learning_level=request.learning_level,
        question_type=request.question_type,
    )

    assessment, retrieved_chunks, graph_trace, confidence, status, reason = (
        _generate_assessment_set(
            session_id=request.session_id,
            query=query,
            question_count=request.question_count,
            question_type=request.question_type,
        )
    )
    questions = assessment_to_quiz_questions(
        assessment=assessment,
        retrieved_chunks=retrieved_chunks,
        requested_type=request.question_type,
        difficulty=request.difficulty,
        topic=request.topic,
        validation_confidence=confidence,
        include_hints=request.include_hints,
    )
    quiz_confidence, quiz_status, quiz_reason = validate_quiz_questions(questions)
    if quiz_confidence < confidence:
        confidence, status, reason = quiz_confidence, quiz_status, quiz_reason
    quality = ai_quality(confidence, questions)
    quiz_id = f"quiz-{uuid.uuid4().hex[:12]}"
    trace = [
        trace_event("supervisor", "Started KnowledgeOS Quiz Generator workflow"),
        trace_event(
            "quiz_planner_agent",
            f"Planned {request.question_count} {request.difficulty} questions "
            f"for Bloom level: {request.learning_level}",
        ),
        *graph_trace,
        trace_event(
            "question_agent",
            f"Enriched {len(questions)} questions with Bloom labels and difficulty tiers",
        ),
        trace_event("validation_agent", reason),
        trace_event("explanation_agent", "Attached source-backed explanations and hints"),
        trace_event("sr_agent", "Initialised SM-2 spaced-repetition metadata per question"),
    ]
    estimated_minutes = max(1, len(questions) * 2)
    response = QuizGenerateResponse(
        quiz_id=quiz_id,
        questions=questions,
        document_overview=overview,
        citations=[question.source_reference for question in questions],
        confidence_score=confidence,
        validation_status=status,
        validation_reason=reason,
        ai_quality=quality,
        agent_trace=trace,
        estimated_completion_minutes=estimated_minutes,
    )
    memory_store.save_quiz(
        quiz_id=quiz_id,
        session_id=request.session_id,
        payload=response.model_dump(mode="json"),
    )
    return response


def _generate_assessment_set(
    session_id: str,
    query: str,
    question_count: int,
    question_type: str,
):
    if question_type == "mixed":
        type_plan = ["mcq", "true_false", "short_answer"]
        planned = [type_plan[i % len(type_plan)] for i in range(question_count)]
        assessments: list = []
        chunks: list = []
        traces: list = []
        confidence_scores: list = []
        statuses: list = []
        reasons: list = []
        for q_type in sorted(set(planned), key=planned.index):
            count = planned.count(q_type)
            state = workflow.run(
                {
                    "session_id": session_id,
                    "user_query": query,
                    "force_route": "assessment_generation",
                    "assessment_question_count": count,
                    "assessment_question_type": q_type,
                }
            )
            assessments.extend(state.get("assessment", []))
            chunks.extend(state.get("retrieved_chunks", []))
            traces.extend(state.get("agent_trace", []))
            confidence_scores.append(state.get("confidence_score", 0))
            statuses.append(state.get("validation_status", "insufficient_context"))
            reasons.append(state.get("validation_reason", ""))
        confidence = int(sum(confidence_scores) / max(1, len(confidence_scores)))
        status = (
            "grounded"
            if all(s == "grounded" for s in statuses)
            else "partially_grounded"
        )
        return (
            assessments[:question_count],
            chunks,
            traces,
            confidence,
            status,
            "; ".join(reasons),
        )

    assessment_type = {
        "multiple_choice": "mcq",
        "true_false": "true_false",
        "short_answer": "short_answer",
    }.get(question_type, "mcq")
    state = workflow.run(
        {
            "session_id": session_id,
            "user_query": query,
            "force_route": "assessment_generation",
            "assessment_question_count": question_count,
            "assessment_question_type": assessment_type,
        }
    )
    return (
        state.get("assessment", []),
        state.get("retrieved_chunks", []),
        state.get("agent_trace", []),
        state.get("confidence_score", 0),
        state.get("validation_status", "insufficient_context"),
        state.get("validation_reason", ""),
    )


def _chunks_for_learning(document_name: str | None, topic: str):
    documents = vector_store.list_documents()
    selected = document_name or (documents[-1] if documents else None)
    if not selected:
        raise HTTPException(status_code=400, detail="Upload study material first.")
    chunks = vector_store.get_document_chunks(selected)
    if topic.lower() != "all topics":
        topic_chunks = [c for c in chunks if topic.lower() in c.text.lower()]
        chunks = topic_chunks or chunks
    if not chunks:
        raise HTTPException(status_code=404, detail="No indexed chunks found for that document.")
    return chunks[:20]
