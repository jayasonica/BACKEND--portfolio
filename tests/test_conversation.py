
"""Unit tests for Module E: Multi-Turn Conversation Context Manager."""

from __future__ import annotations

import pytest

from app.config import DEFAULT_KB_PATH
from app.conversation import ConversationContextResolver, SessionMemoryStore
from app.ingestion import DocumentIngestionEngine
from app.models import GeneratedAnswer
from app.preprocessing import TextPreprocessingEngine


@pytest.fixture(scope="module")
def conv_stack():
    catalog = DocumentIngestionEngine(DEFAULT_KB_PATH).load()
    pre = TextPreprocessingEngine.from_catalog(catalog)
    resolver = ConversationContextResolver(catalog, pre)

    return catalog, pre, resolver


def _dummy_answer(
    intent: str,
    active_entity: str | None = None,
    active_type: str | None = None,
    listed: list[tuple[str, str]] | None = None,
    facets: list[str] | None = None,
) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="ok",
        intent=intent,
        decision="answer",
        confidence=0.9,
        resolved_query="q",
        was_context_resolved=False,
        resolution_notes=[],
        sources=[],
        suggested_followups=[],
        active_entity=active_entity,
        active_entity_type=active_type,
        listed_entities=listed or [],
        facets_shown=facets or [],
    )


def test_canonical_multi_turn_portfolio_conversation(conv_stack) -> None:
    catalog, _, resolver = conv_stack

    memory = SessionMemoryStore()
    session = memory.create_session("demo-session")

    assert len(catalog.projects) == 3

    # Turn 1: Portfolio identity
    r1 = resolver.resolve(
        "Tell me about Jaya Sonica.",
        session,
    )

    assert r1.was_rewritten is False

    memory.record_turn(
        session.session_id,
        "Tell me about Jaya Sonica.",
        _dummy_answer(
            "IDENTITY_OVERVIEW",
            "Jaya Sonica S.",
            "person",
        ),
    )

    # Turn 2: Pronoun reference to Jaya
    r2 = resolver.resolve(
        "What projects has she developed?",
        session,
    )

    assert r2.was_rewritten is True
    assert "Jaya" in r2.rewritten_query

    project_list = [
        (project.name, "project")
        for project in catalog.projects
    ]

    memory.record_turn(
        session.session_id,
        "What projects has she developed?",
        _dummy_answer(
            "PROJECT_LIST",
            "Jaya Sonica S.",
            "person",
            listed=project_list,
        ),
    )

    # Turn 3: Ordinal reference to the third project
    third_project = catalog.projects[2].name

    r3 = resolver.resolve(
        "Tell me more about the third one.",
        session,
    )

    assert r3.was_rewritten is True
    assert third_project in r3.rewritten_query
    assert r3.inherited_entity == third_project

    memory.record_turn(
        session.session_id,
        "Tell me more about the third one.",
        _dummy_answer(
            "PROJECT_OVERVIEW",
            third_project,
            "project",
            facets=["overview"],
        ),
    )

    # Turn 4: Pronoun reference to the selected project
    r4 = resolver.resolve(
        "What technologies does it use?",
        session,
    )

    assert r4.was_rewritten is True
    assert third_project in r4.rewritten_query
    assert r4.inherited_entity == third_project

    memory.record_turn(
        session.session_id,
        "What technologies does it use?",
        _dummy_answer(
            "PROJECT_TECH_STACK",
            third_project,
            "project",
            facets=["technology_stack"],
        ),
    )

    # Turn 5: Elliptical architecture follow-up
    r5 = resolver.resolve(
        "What about its architecture?",
        session,
    )

    assert r5.was_rewritten is True
    assert third_project in r5.rewritten_query
    assert "architecture" in r5.rewritten_query.lower()

    memory.record_turn(
        session.session_id,
        "What about its architecture?",
        _dummy_answer(
            "PROJECT_ARCHITECTURE",
            third_project,
            "project",
            facets=["architecture"],
        ),
    )

    # Turn 6: More information about the active project
    r6 = resolver.resolve(
        "Tell me more.",
        session,
    )

    assert r6.is_more_request is True
    assert third_project in r6.rewritten_query
    assert "overview" in r6.excluded_facets

    # Turn 7: Reference to the last project in the list
    last_project = catalog.projects[-1].name

    r7 = resolver.resolve(
        "What about the last one?",
        session,
    )

    assert r7.was_rewritten is True
    assert last_project in r7.rewritten_query


def test_project_ordinal_and_pronoun_chain(conv_stack) -> None:
    catalog, _, resolver = conv_stack

    memory = SessionMemoryStore()
    session = memory.create_session("project-session")

    projects = [
        (project.name, "project")
        for project in catalog.projects
    ]

    memory.record_turn(
        session.session_id,
        "What projects has Jaya developed?",
        _dummy_answer(
            "PROJECT_LIST",
            "Jaya Sonica S.",
            "person",
            listed=projects,
        ),
    )

    # Select the first project.
    first_project = catalog.projects[0].name

    r2 = resolver.resolve(
        "Tell me more about the first one.",
        session,
    )

    assert r2.was_rewritten is True
    assert first_project in r2.rewritten_query

    memory.record_turn(
        session.session_id,
        "Tell me more about the first one.",
        _dummy_answer(
            "PROJECT_OVERVIEW",
            first_project,
            "project",
            facets=["overview"],
        ),
    )

    # Continue discussing the selected project.
    r3 = resolver.resolve(
        "What technologies does it use?",
        session,
    )

    assert r3.was_rewritten is True
    assert first_project in r3.rewritten_query

    # Switch to another project using an ordinal reference.
    second_project = catalog.projects[1].name

    r4 = resolver.resolve(
        "What about the second one?",
        session,
    )

    assert r4.was_rewritten is True
    assert second_project in r4.rewritten_query


def test_unrelated_topic_shift_does_not_leak_context(conv_stack) -> None:
    _, _, resolver = conv_stack

    memory = SessionMemoryStore()
    session = memory.create_session("shift-session")

    memory.record_turn(
        session.session_id,
        "Explain the RAG-Based Document Question Answering System.",
        _dummy_answer(
            "PROJECT_OVERVIEW",
            "RAG-Based Document Question Answering System",
            "project",
        ),
    )

    query = "What is the capital of France?"

    result = resolver.resolve(query, session)

    assert result.was_rewritten is False
    assert result.rewritten_query == query


def test_session_clear_and_reset() -> None:
    memory = SessionMemoryStore()

    session = memory.create_session("clear-test")

    memory.record_turn(
        session.session_id,
        "Who is Jaya Sonica?",
        _dummy_answer(
            "IDENTITY_OVERVIEW",
            "Jaya Sonica S.",
            "person",
        ),
    )

    stored_session = memory.get_session(session.session_id)

    assert stored_session is not None
    assert len(stored_session.turns) == 1

    assert memory.clear_session(session.session_id) is True

    cleared_session = memory.get_session(session.session_id)

    assert cleared_session is not None
    assert len(cleared_session.turns) == 0
    assert cleared_session.active_entity is None
