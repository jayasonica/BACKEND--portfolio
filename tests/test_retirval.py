
"""Unit tests for Module D: 7-Signal Hybrid Retrieval & Two-Stage Confidence Gating."""

from __future__ import annotations

import pytest

from app.config import DEFAULT_KB_PATH
from app.ingestion import DocumentIngestionEngine
from app.nlp import QuestionUnderstandingEngine
from app.preprocessing import TextPreprocessingEngine
from app.retrieval import HybridRetrievalEngine


@pytest.fixture(scope="module")
def stack():
    catalog = DocumentIngestionEngine(DEFAULT_KB_PATH).load()
    pre = TextPreprocessingEngine.from_catalog(catalog)
    nlp = QuestionUnderstandingEngine(catalog, pre)
    retriever = HybridRetrievalEngine(catalog, pre)

    return catalog, pre, nlp, retriever


def test_retrieves_from_all_portfolio_sections_accurately(stack) -> None:
    _, _, nlp, retriever = stack

    cases = [
        ("Who is Jaya Sonica?", "identity_overview"),
        ("What are Jaya's engineering principles?", "engineering_philosophy"),
        ("Where does Jaya study?", "education"),
        ("What technologies does the RAG-Based Document Question Answering System use?", "project_tech_stack"),
        ("What technologies are included in Jaya's skills?", "skill_item"),
        ("How can I contact Jaya?", "contact_info"),
        ("Where did Jaya complete her internship?", "internship_overview"),
    ]

    for query, expected_chunk_type in cases:
        result = retriever.retrieve(nlp.analyze(query))

        assert result.decision == "answer", (
            f"Failed decision for: {query} "
            f"({result.decision_reason})"
        )

        top_types = [
            scored.chunk.chunk_type
            for scored in result.scored_chunks[:5]
        ]

        assert expected_chunk_type in top_types, (
            f"{query} -> got {top_types}"
        )


def test_retrieves_rag_project_technology_stack(stack) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(
        nlp.analyze(
            "What technologies does the RAG document question answering project use?"
        )
    )

    assert result.decision == "answer"

    retrieved_text = " ".join(
        scored.chunk.raw_text.lower()
        for scored in result.scored_chunks[:5]
    )

    assert "python" in retrieved_text
    assert "fastapi" in retrieved_text
    assert "faiss" in retrieved_text

    assert any(
        scored.signals.synonym > 0.0
        for scored in result.scored_chunks[:5]
    )


def test_cross_project_technology_retrieves_multiple_projects(stack) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(
        nlp.analyze("Which projects use Python?")
    )

    assert result.decision == "answer"

    entities = {
        scored.chunk.entity_scope
        for scored in result.scored_chunks
    }

    assert any(
        "RAG" in str(entity)
        for entity in entities
    )

    assert any(
        "Customer Intelligence" in str(entity)
        for entity in entities
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is the capital of France?",
        "Write a poem about cats",
        "What is the weather in Tokyo today?",
        "Who won the 2022 FIFA World Cup?",
        "Give me a pasta recipe",
    ],
)
def test_out_of_domain_queries_are_refused(stack, query: str) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(nlp.analyze(query))

    assert result.decision == "out_of_domain", (
        f"Expected out_of_domain for '{query}', "
        f"got {result.decision} ({result.decision_reason})"
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is Jaya's salary expectation?",
        "Does Jaya know Rust?",
        "What is Jaya's phone number?",
        "How many employees work at Viyan Infotech?",
        "Does Jaya speak Spanish?",
        "How many years of professional experience does Jaya have?",
        "What is Jaya's birthday?",
        "Tell me about Jaya's research publications.",
        "What is Jaya's Veena journey?",
    ],
)
def test_unsupported_portfolio_queries_are_refused(
    stack,
    query: str,
) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(nlp.analyze(query))

    assert result.decision == "unsupported", (
        f"Expected unsupported for '{query}', "
        f"got {result.decision} ({result.decision_reason})"
    )


def test_education_is_not_misclassified_as_unsupported(stack) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(
        nlp.analyze("Which university does Jaya study at?")
    )

    assert result.decision == "answer"

    retrieved_text = " ".join(
        scored.chunk.raw_text.lower()
        for scored in result.scored_chunks[:5]
    )

    assert "rajalakshmi" in retrieved_text


def test_internship_is_retrieved_as_internship_not_company_profile(stack) -> None:
    _, _, nlp, retriever = stack

    result = retriever.retrieve(
        nlp.analyze("What did Jaya do during her internship?")
    )

    assert result.decision == "answer"

    retrieved_text = " ".join(
        scored.chunk.raw_text.lower()
        for scored in result.scored_chunks[:5]
    )

    assert "intern" in retrieved_text
    assert "viyan" in retrieved_text
