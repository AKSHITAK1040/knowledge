"""Typed shared state for the KnowledgeOS LangGraph workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from backend.schemas import (
    AgentTraceEvent,
    AssessmentQuestion,
    Citation,
    RetrievedChunk,
    RouteName,
    ValidationStatus,
)


class KnowledgeState(TypedDict, total=False):
    session_id: str
    user_query: str
    rewritten_query: str
    route: RouteName
    force_route: RouteName | None
    conversation_history: list[dict[str, str]]
    retrieved_chunks: list[RetrievedChunk]
    generated_answer: str
    citations: list[Citation]
    supporting_chunk_ids: list[str]
    confidence_score: int
    validation_status: ValidationStatus
    validation_reason: str
    retry_count: int
    needs_retry: bool
    assessment: list[AssessmentQuestion]
    assessment_question_count: int
    assessment_question_type: str
    agent_trace: list[AgentTraceEvent]
    metadata: dict[str, Any]


def append_trace(state: KnowledgeState, agent: str, status: str, message: str) -> None:
    trace = state.setdefault("agent_trace", [])
    trace.append(AgentTraceEvent(agent=agent, status=status, message=message))

