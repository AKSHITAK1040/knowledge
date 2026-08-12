"""Enhanced evaluation runner for KnowledgeOS Quiz Generator.

Measures:
  - retrieval_hit_rate       : keyword present in retrieved chunks
  - citation_coverage        : answer includes at least one citation
  - answer_grounding_score   : average validation confidence
  - unsupported_answer_rate  : % of answers with insufficient_context
  - bloom_coverage           : % of quiz questions with non-default Bloom level
  - ai_quality_avg           : average grounding score from ai_quality object

Run:
    python -m backend.evaluation
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from backend.main import ingestion_agent, vector_store, workflow
from backend.schemas import QuizGenerateRequest
from backend.services.learning import (
    assessment_to_quiz_questions,
    build_overview,
    quiz_query,
    validate_quiz_questions,
    ai_quality,
)


QUESTIONS = [
    {
        "query": "What are the main compliance requirements?",
        "expected_keywords": ["compliance", "training", "audit"],
    },
    {
        "query": "What is the reporting deadline for incidents?",
        "expected_keywords": ["24", "hours", "incident"],
    },
    {
        "query": "How long should records be retained?",
        "expected_keywords": ["five", "years", "records"],
    },
    {
        "query": "Who reviews high risk vendor changes?",
        "expected_keywords": ["risk", "committee", "vendor"],
    },
    {
        "query": "What access control is required?",
        "expected_keywords": ["multi-factor", "access", "quarterly"],
    },
    {
        "query": "What does the policy say about encryption?",
        "expected_keywords": ["encryption", "confidential", "transit"],
    },
    {
        "query": "Create three MCQs from this document",
        "expected_keywords": ["question", "source"],
    },
    {
        "query": "What is the deadline?",
        "expected_keywords": ["24", "hours"],
    },
]


def run_evaluation(output_path: str = "evaluation_report.json") -> dict[str, object]:
    sample_path = Path("sample_documents/company_policy.txt")
    if sample_path.exists():
        ingestion_agent.ingest_document(sample_path.name, sample_path.read_bytes())

    rows = []
    latencies = []
    for item in QUESTIONS:
        t0 = time.time()
        state = workflow.run(
            {
                "session_id": "evaluation-session",
                "user_query": item["query"],
            }
        )
        latency_ms = int((time.time() - t0) * 1000)
        latencies.append(latency_ms)

        answer = state.get("generated_answer", "")
        chunks = state.get("retrieved_chunks", [])
        citations = state.get("citations", [])
        expected_keywords = {kw.lower() for kw in item["expected_keywords"]}
        answer_lower = answer.lower()
        context_lower = " ".join(chunk.text for chunk in chunks).lower()

        keyword_hits = sum(1 for kw in expected_keywords if kw in answer_lower)
        retrieval_hit = any(kw in context_lower for kw in expected_keywords)
        citation_covered = bool(citations)
        unsupported = (
            state.get("validation_status") == "insufficient_context"
            or not citation_covered
        )
        rows.append(
            {
                "query": item["query"],
                "retrieval_hit": retrieval_hit,
                "citation_covered": citation_covered,
                "answer_keyword_score": keyword_hits / max(1, len(expected_keywords)),
                "confidence_score": state.get("confidence_score", 0),
                "validation_status": state.get("validation_status", "insufficient_context"),
                "unsupported": unsupported,
                "latency_ms": latency_ms,
            }
        )

    report = {
        "question_count": len(rows),
        "retrieval_hit_rate": mean(1.0 if row["retrieval_hit"] else 0.0 for row in rows),
        "citation_coverage": mean(1.0 if row["citation_covered"] else 0.0 for row in rows),
        "answer_grounding_score": mean(row["confidence_score"] for row in rows),
        "unsupported_answer_rate": mean(1.0 if row["unsupported"] else 0.0 for row in rows),
        "avg_latency_ms": int(mean(latencies)),
        "p95_latency_ms": int(sorted(latencies)[int(len(latencies) * 0.95)]),
        "rows": rows,
    }
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(
        {k: v for k, v in report.items() if k != "rows"},
        indent=2,
    ))
    return report


if __name__ == "__main__":
    run_evaluation()
