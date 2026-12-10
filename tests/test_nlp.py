
"""Unit tests for Module C: Question Understanding Engine."""

from __future__ import annotations

import pytest

from app.config import DEFAULT_KB_PATH
from app.ingestion import DocumentIngestionEngine
from app.nlp import QuestionUnderstandingEngine
from app.preprocessing import TextPreprocessingEngine


@pytest.fixture(scope="module")
def nlp_engine() -> QuestionUnderstandingEngine:
    catalog = DocumentIngestionEngine(DEFAULT_KB_PATH).load()
    pre = TextPreprocessingEngine.from_catalog(catalog)

    return QuestionUnderstandingEngine(catalog, pre)


@pytest.mark.parametrize(
    "query",
    [
        "Who is Jaya?",
        "Tell me about Jaya Sonica.",
        "What does Jaya do?",
        "What is her professional background?",
        "Who is Jaya Sonica S.?",
    ],
)
def test_identity_paraphrases_resolve_consistently(
    nlp_engine: QuestionUnderstandingEngine,
    query: str,
) -> None:
    analysis = nlp_engine.analyze(query)

    assert analysis.intent == "IDENTITY_OVERVIEW"
    assert analysis.has_portfolio_anchor is True


def test_project_facet_intents_and_entities(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    # RAG project technology stack
    a1 = nlp_engine.analyze(
        "What technologies does the RAG-Based Document Question Answering System use?"
    )

    assert a1.intent == "PROJECT_TECH_STACK"
    assert any(
        "RAG" in project or "Document" in project
        for project in a1.target_projects
    )

    # Customer Intelligence project overview
    a2 = nlp_engine.analyze(
        "Explain the AI Customer Intelligence System."
    )

    assert a2.intent == "PROJECT_OVERVIEW"
    assert any(
        "Customer Intelligence" in project
        for project in a2.target_projects
    )

    # Trackora project architecture
    a3 = nlp_engine.analyze(
        "Explain the system architecture of Trackora."
    )

    assert a3.intent == "PROJECT_ARCHITECTURE"
    assert "Trackora" in a3.target_projects

    # Project-specific technology stack
    a4 = nlp_engine.analyze(
        "What technologies are used in Trackora?"
    )

    assert a4.intent == "PROJECT_TECH_STACK"
    assert "Trackora" in a4.target_projects


def test_fuzzy_typo_recovery_and_unknown_technologies(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    typo = nlp_engine.analyze(
        "How experienced is Jaya with Pyton and FastApi?"
    )

    assert "Python" in typo.target_technologies
    assert "FastAPI" in typo.target_technologies

    unknown = nlp_engine.analyze(
        "Does Jaya know Rust or Angular?"
    )

    assert "Rust" in unknown.unknown_technologies
    assert "Angular" in unknown.unknown_technologies
    assert unknown.has_portfolio_anchor is True


def test_unsupported_attribute_detection_and_anchor_predicate_split(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    # Education is supported by the portfolio knowledge base.
    education = nlp_engine.analyze(
        "Which university does Jaya study at?"
    )

    assert education.intent == "EDUCATION"
    assert "university" in education.predicate_terms

    # Verify the actual education details are recognized.
    college = nlp_engine.analyze(
        "What college does Jaya attend?"
    )

    assert college.intent == "EDUCATION"

    # Phone number is not provided in the portfolio.
    phone = nlp_engine.analyze(
        "What is Jaya's phone number?"
    )

    assert phone.unsupported_cues

    # Unknown personal information should not become a supported fact.
    birthday = nlp_engine.analyze(
        "When is Jaya's birthday?"
    )

    assert birthday.unsupported_cues


def test_music_information_is_not_part_of_portfolio(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    music = nlp_engine.analyze(
        "Tell me about Jaya's music journey."
    )

    assert music.intent == "OUT_OF_DOMAIN" or music.unsupported_cues


def test_cross_project_tech_and_multi_aspect(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    cross = nlp_engine.analyze(
        "Which projects use Python?"
    )

    assert cross.intent == "CROSS_PROJECT_TECH"
    assert "Python" in cross.target_technologies

    multi = nlp_engine.analyze(
        "Tell me about Jaya's education and internship experience."
    )

    assert multi.is_multi_aspect is True


def test_internship_intent(nlp_engine: QuestionUnderstandingEngine) -> None:
    internship = nlp_engine.analyze(
        "Where did Jaya complete her AI and Machine Learning internship?"
    )

    assert internship.intent == "INTERNSHIP_OVERVIEW"
    assert internship.has_portfolio_anchor is True


def test_career_interest_intent(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    career = nlp_engine.analyze(
        "What are Jaya's career interests?"
    )

    assert career.intent == "CAREER_INTERESTS"
    assert career.has_portfolio_anchor is True


def test_contact_information_intent(
    nlp_engine: QuestionUnderstandingEngine,
) -> None:
    contact = nlp_engine.analyze(
        "How can I contact Jaya?"
    )

    assert contact.intent == "CONTACT_INFO"
    assert contact.has_portfolio_anchor is True
