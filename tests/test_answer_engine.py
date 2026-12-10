"""Integration tests for the AI/ML Portfolio Chatbot and Answer Generation Engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import (
    AppConfig,
    DEFAULT_KB_PATH,
    OUT_OF_DOMAIN_MESSAGE,
    UNSUPPORTED_PORTFOLIO_MESSAGE,
)
from app.orchestrator import PortfolioChatOrchestrator


@pytest.fixture(scope="module")
def orchestrator() -> PortfolioChatOrchestrator:
    return PortfolioChatOrchestrator(
        AppConfig(knowledge_base_path=DEFAULT_KB_PATH)
    )


def test_required_multi_turn_conversation(orchestrator: PortfolioChatOrchestrator) -> None:
    sid, r1 = orchestrator.chat("Tell me about Jaya Sonica.")

    assert r1.decision == "answer"
    assert "Jaya" in r1.answer
    assert "AI" in r1.answer

    _, r2 = orchestrator.chat(
        "What projects has she developed?",
        session_id=sid,
    )

    assert r2.decision == "answer"
    assert r2.was_context_resolved is True

    for project in (
        "RAG",
        "Customer Intelligence",
        "Trackora",
    ):
        assert project.lower() in r2.answer.lower()

    _, r3 = orchestrator.chat(
        "Tell me more about the first one.",
        session_id=sid,
    )

    assert r3.decision == "answer"
    assert "RAG" in r3.resolved_query or "Document" in r3.resolved_query
    assert "FAISS" in r3.answer or "document" in r3.answer.lower()

    _, r4 = orchestrator.chat(
        "What technologies does it use?",
        session_id=sid,
    )

    assert r4.decision == "answer"

    for technology in (
        "Python",
        "FastAPI",
        "FAISS",
        "Sentence Transformers",
        "BM25",
        "Ollama",
    ):
        assert technology.lower() in r4.answer.lower(), (
            f"Expected {technology} in RAG technology stack answer"
        )

    _, r5 = orchestrator.chat(
        "Tell me more.",
        session_id=sid,
    )

    assert r5.decision == "answer"


def test_skills_answer_contains_actual_portfolio_skills(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, result = orchestrator.chat(
        "What technologies and skills does Jaya know?"
    )

    assert result.decision == "answer"

    for technology in (
        "Python",
        "Java",
        "SQL",
        "React",
        "FastAPI",
        "Flutter",
        "PyTorch",
        "TensorFlow",
        "Power BI",
        "Tableau",
        "FAISS",
        "BERT",
    ):
        assert technology.lower() in result.answer.lower(), (
            f"Expected {technology} in skills answer"
        )


def test_project_specific_technology_questions(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, rag = orchestrator.chat(
        "What technologies are used in the RAG document question answering system?"
    )

    assert rag.decision == "answer"

    for technology in (
        "Python",
        "FastAPI",
        "FAISS",
        "BM25",
        "Ollama",
    ):
        assert technology.lower() in rag.answer.lower()

    _, customer = orchestrator.chat(
        "What technologies are used in the AI Customer Intelligence System?"
    )

    assert customer.decision == "answer"

    for technology in (
        "Python",
        "Pandas",
        "Scikit-learn",
        "TF-IDF",
        "Logistic Regression",
        "BERT",
    ):
        assert technology.lower() in customer.answer.lower()

    _, trackora = orchestrator.chat(
        "Tell me about Trackora and its technology stack."
    )

    assert trackora.decision == "answer"
    assert "Trackora" in trackora.answer
    assert "Flutter" in trackora.answer


def test_internship_information(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, result = orchestrator.chat(
        "Where did Jaya complete her AI and Machine Learning internship?"
    )

    assert result.decision == "answer"
    assert "Viyan" in result.answer
    assert "Intern" in result.answer or "internship" in result.answer.lower()


def test_education_information(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, result = orchestrator.chat(
        "Where is Jaya studying and what is her degree?"
    )

    assert result.decision == "answer"
    assert "Rajalakshmi" in result.answer
    assert "Artificial Intelligence" in result.answer


def test_contact_information(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, result = orchestrator.chat(
        "How can I contact Jaya?"
    )

    assert result.decision == "answer"

    assert (
        "veenajayasonica@gmail.com" in result.answer
        or "linkedin.com" in result.answer
        or "github.com" in result.answer
    )


def test_multi_section_and_project_comparison(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, multi = orchestrator.chat(
        "Tell me about Jaya's internship and contact information."
    )

    assert multi.decision == "answer"
    assert "Viyan" in multi.answer or "intern" in multi.answer.lower()

    _, comparison = orchestrator.chat(
        "Compare the RAG system and Customer Intelligence System."
    )

    assert comparison.decision == "answer"
    assert "RAG" in comparison.answer
    assert "Customer Intelligence" in comparison.answer


def test_exact_refusal_messages_for_ood_and_unsupported(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, ood = orchestrator.chat(
        "What is the capital of France?"
    )

    assert ood.decision == "out_of_domain"
    assert ood.answer == OUT_OF_DOMAIN_MESSAGE

    # Education is supported by input.txt.
    _, education = orchestrator.chat(
        "What college does Jaya study at?"
    )

    assert education.decision == "answer"
    assert "Rajalakshmi" in education.answer

    # Rust is not listed in the portfolio knowledge base.
    _, unsupported = orchestrator.chat(
        "Does Jaya know Rust?"
    )

    assert unsupported.decision == "unsupported"
    assert unsupported.answer == UNSUPPORTED_PORTFOLIO_MESSAGE


def test_music_information_is_not_included(
    orchestrator: PortfolioChatOrchestrator,
) -> None:
    _, result = orchestrator.chat(
        "Tell me about Jaya's Veena journey."
    )

    assert result.decision == "unsupported"
    assert result.answer == UNSUPPORTED_PORTFOLIO_MESSAGE


def test_live_reload_answers_newly_added_section(
    tmp_path: Path,
) -> None:
    kb_file = tmp_path / "input.txt"

    kb_file.write_text(
        DEFAULT_KB_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    orch = PortfolioChatOrchestrator(
        AppConfig(knowledge_base_path=kb_file)
    )

    extra = (
        "\n\n7. ADDITIONAL AI DEVELOPMENT EXPERIENCE\n"
        "----------------------------------------\n"
        "Jaya explores intelligent automation and "
        "context-aware AI application development.\n"
    )

    kb_file.write_text(
        kb_file.read_text(encoding="utf-8") + extra,
        encoding="utf-8",
    )

    reload_info = orch.reload_knowledge_base()

    assert reload_info["changed"] is True

    _, result = orch.chat(
        "Does Jaya explore intelligent automation?"
    )

    assert result.decision == "answer"
    assert "intelligent automation" in result.answer.lower()