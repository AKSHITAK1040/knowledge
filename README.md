# KnowledgeOS Quiz Generator — v2.0

> **AI-powered multi-agent system that converts study material into grounded quizzes,
> flashcards, and practice questions with full source citations, LLM quality metrics,
> spaced repetition scheduling, and personalised learning paths.**

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Solution Overview & Innovation](#2-solution-overview--innovation)
3. [Architecture (HLD)](#3-architecture-hld)
4. [Agent Responsibilities](#4-agent-responsibilities)
5. [Data Modeling & Database Design](#5-data-modeling--database-design)
6. [Technology Stack & Justification](#6-technology-stack--justification)
7. [Prompt Engineering & LLM Utilization](#7-prompt-engineering--llm-utilization)
8. [Security, PII & Data Privacy](#8-security-pii--data-privacy)
9. [Scalability, Performance & Testing](#9-scalability-performance--testing)
10. [Business Value & Impact](#10-business-value--impact)
11. [API Reference](#11-api-reference)
12. [Running Locally](#12-running-locally)
13. [Evaluation](#13-evaluation)

---

## 1. Problem Statement

**Business Problem**: Creating practice questions from study material takes hours of manual
effort. Students, educators, and corporate trainers waste 40–60% of study preparation time
writing questions — time that could be spent on actual learning.

**User Pain Points**:
- Manually writing MCQs, flashcards, and practice questions is tedious and error-prone.
- Generic AI chatbots hallucinate content not present in the source material.
- There is no feedback loop connecting quiz performance to targeted revision.
- Flashcards are not scheduled intelligently — learners review what they already know.

**KnowledgeOS Solution**: Upload any document → instantly receive grounded quizzes,
flashcards, and practice questions with source citations, LLM quality assurance, and a
personalised learning path based on performance analytics.

---

## 2. Solution Overview & Innovation

### Core Features
| Feature | Description |
|---|---|
| **Grounded Quiz Generation** | MCQ, True/False, Short Answer — every question linked to a source chunk |
| **Spaced Repetition Flashcards** | SM-2 algorithm schedules next review for maximum retention |
| **Practice Questions** | Open-ended questions with Bloom's level, scenario context, rubric |
| **Document Q&A** | Conversational answers with citations and confidence scoring |
| **Performance Analytics** | Topic/difficulty breakdown, weakest areas, percentile estimate |
| **Personalised Learning Path** | Step-by-step revision plan generated from quiz results |
| **AI Quality Metrics** | Grounding %, citation quality %, diversity score, hallucination risk |
| **Agent Trace** | Full observability into the multi-agent LangGraph workflow |
| **Architecture Endpoint** | Live BRD/HLD snapshot — components, security, design decisions |
| **System Metrics** | Non-PII operational telemetry for capacity planning |

### Innovation Differentiators
1. **Hallucination prevention**: Every question must be traceable to a retrieved source chunk;
   the Validation Agent rejects or flags unsupported claims before delivery.
2. **Bloom's taxonomy tagging**: Questions are automatically labelled with the appropriate
   cognitive level (remember → evaluate) using linguistic pattern matching — no LLM call required.
3. **SM-2 Spaced Repetition**: The scientifically-proven SuperMemo 2 algorithm schedules
   flashcard and question reviews to maximise long-term retention.
4. **Adaptive difficulty**: Questions escalate from easy → medium → hard → medium in a
   4-cycle pattern when `adaptive` mode is selected.
5. **Retrieval retry with query expansion**: If confidence < 60%, the Retrieval Agent
   expands the query and retries — reducing the unsupported answer rate.
6. **Mock LLM mode**: Fully offline, deterministic operation without any API key, enabling
   demos and testing without external dependencies.

---

## 3. Architecture (HLD)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                               │
│                  Streamlit (8 Tabs)                                  │
│  Quiz · Flashcards · Practice · Chat · Performance · Trace · Arch   │
└────────────────────────────┬────────────────────────────────────────┘
                             │ HTTP REST (FastAPI)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         FastAPI Backend                              │
│                    (uvicorn · CORS · timing middleware)             │
│                                                                      │
│  /quiz/generate   /flashcards/generate   /practice/generate         │
│  /chat            /documents/upload      /quiz/{id}/submit           │
│  /health          /architecture          /metrics                    │
│  /spaced-repetition/update   /analytics/session/{id}                │
└─────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    LangGraph StateGraph Workflow                      │
│                                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐                      │
│  │  Router  ├─►│  Memory  ├─►│  Retrieval   │                      │
│  │  Agent   │  │  Agent   │  │  Agent       │                      │
│  └──────────┘  └──────────┘  └──────┬───────┘                      │
│                                      │                               │
│                    ┌─────────────────┼──────────────┐              │
│                    ▼                                 ▼              │
│             ┌─────────────┐                ┌──────────────┐        │
│             │   Answer    │                │ Assessment   │        │
│             │   Agent     │                │   Agent      │        │
│             └──────┬──────┘                └──────┬───────┘        │
│                    └──────────────┬───────────────┘                │
│                                   ▼                                 │
│                          ┌─────────────────┐                       │
│                          │   Validation    │◄──┐                   │
│                          │   Agent         │   │ retry             │
│                          └────────┬────────┘   │                   │
│                                   │             │                   │
│                              confidence < 60 ───┘                  │
│                                   │                                 │
│                               Final State                           │
└─────────────────────────────────────────────────────────────────────┘
           │                                        │
           ▼                                        ▼
┌──────────────────────┐              ┌────────────────────────────┐
│ Milvus Lite (vector) │              │  SQLite (memory/sessions)  │
│ In-memory fallback   │              │  quiz_sessions             │
│                      │              │  quiz_submissions          │
│  document chunks     │              │  conversation_turns        │
│  embeddings          │              │  analytics aggregates      │
└──────────────────────┘              └────────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  Sentence Transformers   │
│  all-MiniLM-L6-v2 (384d) │
│  local, no API key needed│
└──────────────────────────┘
```

### Data Flow (Quiz Generation)
1. **Upload** → `IngestionAgent`: parse → chunk (650 chars, 120 overlap) → embed → index
2. **Generate** → `RouterAgent` classifies → `MemoryAgent` loads history → `RetrievalAgent`
   embeds query, searches vector store (top-5 chunks)
3. **Assess** → `AssessmentAgent` calls LLM with system prompt + context + JSON schema
4. **Validate** → `ValidationAgent` scores grounding, citation coverage, MCQ integrity
5. **Retry** → if confidence < 60, query is expanded and retrieval retried once
6. **Enrich** → `assessment_to_quiz_questions`: Bloom's labels, SM-2 init, hint generation
7. **Persist** → quiz saved to SQLite; `quiz_id` returned to client

---

## 4. Agent Responsibilities

| Agent | Responsibility |
|---|---|
| **RouterAgent** | Classifies query into: document_question / conversational_followup / assessment_generation / general_query |
| **IngestionAgent** | Parses uploads, chunks text, attaches metadata, embeds chunks, stores vectors |
| **MemoryAgent** | Loads prior turns, rewrites follow-up questions, maintains session context |
| **RetrievalAgent** | Embeds query, searches vector store, deduplicates results, expands query on retry |
| **AnswerAgent** | Generates grounded answers using only retrieved context, inline citations |
| **ValidationAgent** | Scores citation coverage, retrieval strength, context support; flags hallucination risk |
| **AssessmentAgent** | Creates source-cited MCQ, short-answer, or T/F questions via LLM prompt |

---

## 5. Data Modeling & Database Design

### Entities & Relationships

```
Document (1) ──── (N) Chunk ──── (N) Embedding
    │                                     │
    │                                     ▼
    │                              VectorStore (Milvus)
    │
    └──► (N) QuizSession
              │
              └──► (N) QuizSubmission
                        │
                        └──► PerformanceReport
                                   │
                                   └──► LearningPath (1–N steps)

Session (opaque token) ──► (N) ConversationTurn
```

### SQLite Schema

```sql
-- Conversation turns (rolling context window)
CREATE TABLE conversation_turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,   -- opaque random token, no PII
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    created_at  TEXT NOT NULL    -- ISO 8601 UTC
);
CREATE INDEX idx_turns_session ON conversation_turns(session_id, id);

-- Quiz sessions (generated quizzes)
CREATE TABLE quiz_sessions (
    quiz_id      TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL,
    payload_json TEXT NOT NULL,  -- full QuizGenerateResponse JSON
    created_at   TEXT NOT NULL
);
CREATE INDEX idx_quiz_sessions_session ON quiz_sessions(session_id, created_at);

-- Quiz submissions (learner answers + performance report)
CREATE TABLE quiz_submissions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id      TEXT NOT NULL,
    session_id   TEXT NOT NULL,
    payload_json TEXT NOT NULL,  -- full PerformanceReport JSON
    created_at   TEXT NOT NULL
);
CREATE INDEX idx_quiz_submissions_session ON quiz_submissions(session_id, id);
```

### Milvus Vector Store Schema
- Collection: `knowledge_chunks`
- Fields: `id` (VARCHAR PK), `text`, `embedding` (FLOAT_VECTOR 384d),
  `document_name`, `page_number`, `chunk_id`, `uploaded_at`
- Index: IVF_FLAT with L2 metric (cosine-equivalent after normalisation)

---

## 6. Technology Stack & Justification

| Technology | Version | Justification |
|---|---|---|
| **Python** | 3.11+ | Type-safe, mature ML ecosystem, async support |
| **FastAPI** | 0.111+ | Auto OpenAPI docs, Pydantic v2 validation, async-ready |
| **Pydantic v2** | 2.7+ | Schema validation, serialisation, type enforcement |
| **LangGraph** | 0.2+ | Declarative state-machine agent orchestration with retry edges |
| **Milvus Lite** | 3.0+ | Zero-config persistent vector DB, local-first, scales to cloud |
| **Sentence Transformers** | 3.0+ | High-quality local embeddings (all-MiniLM-L6-v2, 384d) — no API key |
| **OpenAI SDK** | 1.40+ | Compatible with any OpenAI-format endpoint (GPT, Gemini, etc.) |
| **SQLite** | stdlib | ACID transactions, zero external deps, portable |
| **Streamlit** | 1.36+ | Rapid ML UI prototyping, built-in session state, multi-tab support |
| **PyMuPDF** | 1.24+ | High-quality PDF text extraction with page metadata |
| **pytest** | 8.2+ | Unit and integration test framework |

**Why not alternatives?**
- Pinecone/Weaviate: require external API keys and network; Milvus Lite runs locally.
- Redis for memory: overkill for single-node; SQLite provides equivalent ACID guarantees.
- LangChain: LangGraph is its successor with explicit state machines and better observability.
- Django/Flask: FastAPI offers native async, auto-validation, and OpenAPI at no extra cost.

---

## 7. Prompt Engineering & LLM Utilization

### System Prompt (Assessment Generation)
```
Create assessment questions ONLY from the supplied context.
Return valid JSON with a top-level 'questions' array.
Each item MUST include: question, options, correct_answer, explanation, source_chunk_id.
Use ONLY chunk IDs that appear in the context. Do NOT invent content.
Explanation must cite which part of the source justifies the correct answer.
```

### System Prompt (Answer Generation)
```
Answer ONLY from the supplied context.
If the context is insufficient, say so clearly — do not guess.
Use inline citations like [Document: name, Page N].
```

### Prompt Engineering Techniques Applied
| Technique | Implementation |
|---|---|
| **Role prompting** | "You are a grounding-first educational assessment generator" |
| **Constrained output** | JSON schema specified in prompt; parsed and validated |
| **Retrieval augmentation** | Context = top-5 semantically similar chunks |
| **Citation enforcement** | `source_chunk_id` required; validated against known IDs |
| **Temperature tuning** | 0.1 for answers (factual), 0.2 for assessments (slight variety) |
| **Fallback chain** | OpenAI failure → deterministic mock LLM (heuristic extraction) |
| **Query expansion** | On low confidence, query is broadened with contextual terms |

### LLM Quality Measurement
Every response carries an `ai_quality` object:
- `grounding`: average retrieval similarity × citation coverage
- `answer_confidence`: average per-question confidence score
- `citation_quality`: % of questions with valid source chunk IDs
- `diversity_score`: unique topics / total questions
- `prompt_adherence`: % of questions with non-empty explanations
- `hallucination_risk`: low / medium / high composite

---

## 8. Security, PII & Data Privacy

| Concern | Implementation |
|---|---|
| **PII Storage** | `session_id` is an opaque random token (UUID prefix). No name, email, or IP stored. |
| **Upload validation** | File type whitelist (.pdf, .docx, .txt, .md), 50 MB size limit, empty-file rejection |
| **Input validation** | Pydantic validators enforce ranges (e.g. question_count 1–30), reject blanks |
| **CORS** | Configurable; defaults to `*` for dev; restrict to known origins in production |
| **SQL injection** | All SQLite queries use parameterised statements (`?` placeholders) |
| **LLM output** | Validated against source chunks before delivery; flagged if unsupported |
| **Error handling** | Global exception handler masks internal stack traces; structured error responses |
| **Secrets** | API keys loaded from `.env` file; never logged or included in responses |
| **Document storage** | Uploaded files stored in a configurable local directory; path traversal prevented |
| **Rate limiting** | Recommended: add `slowapi` in production for per-IP throttling |
| **Thread safety** | `threading.Lock` wraps all SQLite write operations |

---

## 9. Scalability, Performance & Testing

### Performance Optimisations
- Chunk deduplication in `RetrievalAgent` reduces redundant LLM context.
- Embedding batch processing: all chunks embedded in a single `encode()` call.
- SQLite WAL mode recommended for concurrent read/write at modest scale.
- `X-Process-Time-Ms` header on every response for latency monitoring.

### Scalability Path
| Scale | Solution |
|---|---|
| Single user | Current: Milvus Lite + SQLite |
| Team (10–100 users) | Milvus standalone + PostgreSQL (drop-in replacements) |
| Enterprise (1000+ users) | Milvus cluster + Redis session cache + async FastAPI workers |

### Error Handling & Edge Cases
- Empty file upload → 400 Bad Request
- File > 50 MB → 413 Entity Too Large
- Unsupported file type → 400 Bad Request
- No documents indexed → 400 with actionable message
- LLM API failure → graceful fallback to mock LLM
- Milvus init failure → in-memory fallback with health warning
- Quiz not found → 404 Not Found
- Low confidence quiz → `partially_grounded` status, not rejected

### Testing
```bash
pytest backend/tests/ -v
```

Test coverage:
- `test_chunker.py`: split_text edge cases (empty, single chunk, overlap)
- `test_learning.py`: build_overview, validate_quiz_questions, ai_quality
- `test_validation_agent.py`: grounded/partially_grounded/insufficient thresholds
- `test_spaced_repetition.py`: SM-2 all ratings, ease bounds, interval growth
- Integration: full quiz generation pipeline with mock LLM

### Evaluation
```bash
python -m backend.evaluation
```
Outputs `evaluation_report.json` with:
- `retrieval_hit_rate`: keyword presence in retrieved chunks
- `citation_coverage`: % of responses with source citations
- `answer_grounding_score`: average validation confidence
- `unsupported_answer_rate`: % with insufficient_context status

---

## 10. Business Value & Impact

### Quantified Benefits
| Metric | Impact |
|---|---|
| **Time to create quiz** | 40–60 minutes manual → <30 seconds automated |
| **Content accuracy** | Hallucination risk labelled and minimised via retrieval grounding |
| **Retention improvement** | SM-2 spaced repetition proven to improve recall by 2× vs passive review |
| **Learner personalisation** | Learning path adapts to individual weak areas after every quiz |

### Target Users
1. **Students**: Upload lecture notes, receive instant personalised quizzes and flashcards
2. **Educators**: Generate exam question banks from syllabi in seconds
3. **Corporate trainers**: Convert policy documents and SOPs into compliance quizzes
4. **Self-learners**: Study any topic systematically with SM-2 scheduling

### ROI Estimate
- A trainer spending 5 hours/week creating quizzes → saved to 1 hour → 4 hours/week × $50/hr = **$10,400/year per trainer**

### Future Opportunities
- Multi-language support (LLM translation layer)
- Collaborative quiz authoring (multi-user sessions)
- LMS integration (Canvas, Moodle, Google Classroom APIs)
- Adaptive question difficulty based on rolling accuracy trend
- Voice-based flashcard review (Text-to-Speech)
- Analytics dashboard for instructors (class-level weak topic identification)

---

## 11. API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Component health (API, vector DB, LLM, memory) |
| GET | `/architecture` | Live BRD/HLD snapshot |
| GET | `/metrics` | System-level non-PII telemetry |
| POST | `/documents/upload` | Ingest PDF/DOCX/TXT/MD |
| GET | `/documents` | List indexed documents |
| GET | `/documents/{name}/overview` | Topic/concept map for a document |
| POST | `/quiz/generate` | Generate grounded quiz |
| POST | `/quiz/validate` | Validate quiz question quality |
| GET | `/quiz/{id}` | Retrieve quiz by ID |
| POST | `/quiz/{id}/submit` | Grade submission, return performance report |
| POST | `/flashcards/generate` | Generate SM-2 flashcards |
| POST | `/practice/generate` | Generate open-ended practice questions |
| POST | `/spaced-repetition/update` | Apply SM-2 rating to a card/question |
| POST | `/chat` | Document Q&A with citations |
| GET | `/performance/{user_id}` | Latest performance report |
| GET | `/analytics/session/{id}` | Session-level learning analytics |
| POST | `/revision/generate` | Personalised learning path |
| POST | `/demo/generate` | One-click demo quiz |
| POST | `/conversation/{id}/clear` | Clear session memory |

**OpenAPI docs**: `http://localhost:8000/docs`

---

## 12. Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure (optional — defaults to mock LLM)
cp .env.example .env
# Set OPENAI_API_KEY and OPENAI_BASE_URL for real LLM calls

# 3. Start backend
uvicorn backend.main:app --reload

# 4. Start frontend (new terminal)
streamlit run frontend/app.py

# 5. Open http://localhost:8501
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | _(empty)_ | API key for LLM calls |
| `OPENAI_BASE_URL` | _(OpenAI default)_ | Custom LLM endpoint (e.g. Gemini) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `USE_MOCK_LLM` | `false` | Force mock mode (no API calls) |
| `MILVUS_DB_PATH` | `./knowledgeos.db` | Milvus Lite database path |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `MEMORY_DB_PATH` | `./knowledgeos_memory.sqlite` | SQLite database path |
| `UPLOAD_DIR` | `./uploaded_documents` | Document storage directory |

---

## 13. Evaluation

```bash
python -m backend.evaluation
```

Measures on 8 benchmark questions against `company_policy.txt`:
- Retrieval hit rate (keywords found in retrieved chunks)
- Citation coverage (% of answers with source citations)
- Answer grounding score (average validation confidence)
- Unsupported answer rate (% with insufficient_context)

Results are written to `evaluation_report.json`.

---

*KnowledgeOS Quiz Generator — Built for the AI/LLM Hackathon · v2.0*
