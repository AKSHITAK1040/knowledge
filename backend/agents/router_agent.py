"""Request router agent."""

from __future__ import annotations

import re

from backend.schemas import RouteName


class RouterAgent:
    assessment_terms = {
        "assessment",
        "quiz",
        "mcq",
        "multiple choice",
        "short answer",
        "true false",
        "true/false",
        "questions",
        "test me",
    }
    followup_patterns = [
        r"^explain (that|it|this)",
        r"^tell me more",
        r"^what about",
        r"^what is the deadline",
        r"^why is that",
        r"^can you simplify",
        r"^simplify",
        r"^summarize that",
    ]
    document_terms = {
        "document",
        "policy",
        "pdf",
        "uploaded",
        "source",
        "according to",
        "cite",
        "compliance",
        "requirement",
        "requirements",
        "deadline",
        "obligation",
        "obligations",
        "reporting",
    }

    def classify(self, query: str) -> RouteName:
        normalized = query.strip().lower()
        if not normalized:
            return "general_query"

        if any(term in normalized for term in self.assessment_terms):
            return "assessment_generation"

        if any(re.search(pattern, normalized) for pattern in self.followup_patterns):
            return "conversational_followup"

        if any(term in normalized for term in self.document_terms):
            return "document_question"

        question_words = ("what", "when", "where", "who", "why", "how", "which")
        if normalized.startswith(question_words):
            return "document_question"

        return "general_query"

