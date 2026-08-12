"""Conversation memory agent."""

from __future__ import annotations

from backend.services.memory_store import ConversationTurn, SQLiteMemoryStore


class ConversationMemoryAgent:
    def __init__(self, memory_store: SQLiteMemoryStore) -> None:
        self.memory_store = memory_store

    def load_history(self, session_id: str) -> list[dict[str, str]]:
        return [
            {
                "question": turn.question,
                "answer": turn.answer,
                "created_at": turn.created_at,
            }
            for turn in self.memory_store.get_history(session_id)
        ]

    def rewrite_query(
        self, query: str, route: str, history: list[dict[str, str]]
    ) -> str:
        if route != "conversational_followup" or not history:
            return query

        last_turn = history[-1]
        last_question = last_turn.get("question", "")
        last_answer = last_turn.get("answer", "")
        if query.strip().lower().startswith(("explain", "simplify", "summarize")):
            return (
                f"{query.strip()} Previous answer context: {last_answer[:600]} "
                f"Previous question: {last_question}"
            )
        return (
            f"{query.strip()} Related to the previous question: {last_question}. "
            "Use the uploaded documents as the source of truth."
        )

    def record_turn(self, session_id: str, question: str, answer: str) -> None:
        self.memory_store.append_turn(session_id, question, answer)

    def clear_session(self, session_id: str) -> None:
        self.memory_store.clear_session(session_id)


def history_to_text(history: list[ConversationTurn]) -> str:
    return "\n".join(
        f"Q: {turn.question}\nA: {turn.answer}" for turn in history
    )

