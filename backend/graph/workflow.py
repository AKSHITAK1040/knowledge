"""LangGraph orchestration for KnowledgeOS agents."""

from __future__ import annotations

import logging
from typing import Callable

from backend.agents.answer_agent import AnswerGenerationAgent
from backend.agents.assessment_agent import AssessmentAgent
from backend.agents.memory_agent import ConversationMemoryAgent
from backend.agents.retrieval_agent import RetrievalAgent
from backend.agents.router_agent import RouterAgent
from backend.agents.validation_agent import ValidationAgent
from backend.graph.state import KnowledgeState, append_trace
from backend.schemas import QuestionType


logger = logging.getLogger(__name__)


class KnowledgeWorkflow:
    def __init__(
        self,
        router_agent: RouterAgent,
        memory_agent: ConversationMemoryAgent,
        retrieval_agent: RetrievalAgent,
        answer_agent: AnswerGenerationAgent,
        validation_agent: ValidationAgent,
        assessment_agent: AssessmentAgent,
    ) -> None:
        self.router_agent = router_agent
        self.memory_agent = memory_agent
        self.retrieval_agent = retrieval_agent
        self.answer_agent = answer_agent
        self.validation_agent = validation_agent
        self.assessment_agent = assessment_agent
        self._compiled_graph = self._build_graph()

    def run(self, payload: KnowledgeState) -> KnowledgeState:
        state = self._default_state(payload)
        if self._compiled_graph is None:
            return self._run_without_langgraph(state)
        return self._compiled_graph.invoke(state)

    def _build_graph(self):  # type: ignore[no-untyped-def]
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(KnowledgeState)
            graph.add_node("router", self._router_node)
            graph.add_node("memory", self._memory_node)
            graph.add_node("retrieval", self._retrieval_node)
            graph.add_node("answer", self._answer_node)
            graph.add_node("assessment", self._assessment_node)
            graph.add_node("validation", self._validation_node)
            graph.add_node("retry", self._retry_node)

            graph.set_entry_point("router")
            graph.add_edge("router", "memory")
            graph.add_edge("memory", "retrieval")
            graph.add_conditional_edges(
                "retrieval",
                self._after_retrieval,
                {"assessment": "assessment", "answer": "answer"},
            )
            graph.add_edge("answer", "validation")
            graph.add_edge("assessment", "validation")
            graph.add_conditional_edges(
                "validation", self._after_validation, {"retry": "retry", "end": END}
            )
            graph.add_edge("retry", "retrieval")
            return graph.compile()
        except Exception as exc:  # pragma: no cover - only used without langgraph
            logger.warning("LangGraph unavailable; using sequential workflow: %s", exc)
            return None

    def _run_without_langgraph(self, state: KnowledgeState) -> KnowledgeState:
        for node in (self._router_node, self._memory_node, self._retrieval_node):
            state = node(state)
        state = (
            self._assessment_node(state)
            if self._after_retrieval(state) == "assessment"
            else self._answer_node(state)
        )
        state = self._validation_node(state)
        if self._after_validation(state) == "retry":
            state = self._retry_node(state)
            state = self._retrieval_node(state)
            state = (
                self._assessment_node(state)
                if self._after_retrieval(state) == "assessment"
                else self._answer_node(state)
            )
            state = self._validation_node(state)
        return state

    def _router_node(self, state: KnowledgeState) -> KnowledgeState:
        forced = state.get("force_route")
        route = forced or self.router_agent.classify(state.get("user_query", ""))
        state["route"] = route
        append_trace(
            state,
            "router_agent",
            "completed",
            f"Request classified as {route}",
        )
        return state

    def _memory_node(self, state: KnowledgeState) -> KnowledgeState:
        history = self.memory_agent.load_history(state["session_id"])
        state["conversation_history"] = history
        state["rewritten_query"] = self.memory_agent.rewrite_query(
            state["user_query"], state.get("route", "general_query"), history
        )
        message = (
            "Loaded history and rewrote follow-up query"
            if state["rewritten_query"] != state["user_query"]
            else f"Loaded {len(history)} prior turns"
        )
        append_trace(state, "memory_agent", "completed", message)
        return state

    def _retrieval_node(self, state: KnowledgeState) -> KnowledgeState:
        query = state.get("rewritten_query") or state.get("user_query", "")
        chunks = self.retrieval_agent.retrieve(query, top_k=5)
        state["retrieved_chunks"] = chunks
        append_trace(
            state,
            "retrieval_agent",
            "completed",
            f"Retrieved {len(chunks)} relevant chunks",
        )
        return state

    def _answer_node(self, state: KnowledgeState) -> KnowledgeState:
        answer_query = (
            state.get("rewritten_query") or state.get("user_query", "")
            if state.get("route") == "conversational_followup"
            else state.get("user_query", "")
        )
        answer, citations, supporting_ids = self.answer_agent.generate(
            answer_query,
            state.get("retrieved_chunks", []),
        )
        state["generated_answer"] = answer
        state["citations"] = citations
        state["supporting_chunk_ids"] = supporting_ids
        append_trace(
            state,
            "answer_agent",
            "completed",
            f"Generated answer with {len(citations)} citations",
        )
        return state

    def _assessment_node(self, state: KnowledgeState) -> KnowledgeState:
        question_type = state.get("assessment_question_type", "mcq")
        if question_type not in {"mcq", "short_answer", "true_false"}:
            question_type = "mcq"
        assessment = self.assessment_agent.generate(
            query=state.get("rewritten_query") or state.get("user_query", ""),
            retrieved_chunks=state.get("retrieved_chunks", []),
            question_count=int(state.get("assessment_question_count", 5)),
            question_type=question_type,  # type: ignore[arg-type]
        )
        state["assessment"] = assessment
        state["citations"] = [item.source_citation for item in assessment]
        state["generated_answer"] = f"Generated {len(assessment)} assessment questions."
        state["supporting_chunk_ids"] = [item.source_citation.chunk_id for item in assessment]
        append_trace(
            state,
            "assessment_agent",
            "completed",
            f"Generated {len(assessment)} {question_type} questions",
        )
        return state

    def _validation_node(self, state: KnowledgeState) -> KnowledgeState:
        if state.get("route") == "assessment_generation":
            confidence, status, reason = self.validation_agent.validate_assessment(
                state.get("assessment", []), state.get("retrieved_chunks", [])
            )
        else:
            confidence, status, reason = self.validation_agent.validate_answer(
                state.get("generated_answer", ""),
                state.get("retrieved_chunks", []),
                state.get("citations", []),
                state.get("supporting_chunk_ids", []),
            )
        state["confidence_score"] = confidence
        state["validation_status"] = status
        state["validation_reason"] = reason
        state["needs_retry"] = confidence < 60 and int(state.get("retry_count", 0)) < 1
        append_trace(
            state,
            "validation_agent",
            "completed",
            f"Validation status {status} with confidence {confidence}",
        )
        return state

    def _retry_node(self, state: KnowledgeState) -> KnowledgeState:
        state["retry_count"] = int(state.get("retry_count", 0)) + 1
        state["rewritten_query"] = self.retrieval_agent.expand_query(
            state.get("rewritten_query") or state.get("user_query", ""),
            state.get("retrieved_chunks", []),
        )
        append_trace(
            state,
            "retrieval_retry",
            "completed",
            "Expanded query and retried retrieval once because confidence was below 60",
        )
        return state

    @staticmethod
    def _after_retrieval(state: KnowledgeState) -> str:
        return "assessment" if state.get("route") == "assessment_generation" else "answer"

    @staticmethod
    def _after_validation(state: KnowledgeState) -> str:
        return "retry" if state.get("needs_retry") else "end"

    @staticmethod
    def _default_state(payload: KnowledgeState) -> KnowledgeState:
        state: KnowledgeState = {
            "session_id": payload.get("session_id", "demo-session"),
            "user_query": payload.get("user_query", ""),
            "rewritten_query": payload.get("rewritten_query", ""),
            "conversation_history": [],
            "retrieved_chunks": [],
            "generated_answer": "",
            "citations": [],
            "supporting_chunk_ids": [],
            "confidence_score": 0,
            "validation_status": "insufficient_context",
            "validation_reason": "",
            "retry_count": int(payload.get("retry_count", 0)),
            "needs_retry": False,
            "assessment": [],
            "assessment_question_count": int(payload.get("assessment_question_count", 5)),
            "assessment_question_type": payload.get("assessment_question_type", "mcq"),
            "agent_trace": [],
            "metadata": {},
        }
        if payload.get("force_route"):
            state["force_route"] = payload.get("force_route")
        return state
