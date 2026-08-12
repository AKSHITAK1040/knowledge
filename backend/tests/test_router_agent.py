from backend.agents.router_agent import RouterAgent


def test_router_classifies_assessment() -> None:
    assert RouterAgent().classify("Create five MCQs from this document") == "assessment_generation"


def test_router_classifies_followup() -> None:
    assert RouterAgent().classify("Explain that more simply") == "conversational_followup"


def test_router_classifies_document_question() -> None:
    assert RouterAgent().classify("What does the policy say about compliance?") == "document_question"

