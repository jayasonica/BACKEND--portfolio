"""API integration tests for the Jaya Sonica Portfolio Chatbot."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import (
    OUT_OF_DOMAIN_MESSAGE,
    UNSUPPORTED_PORTFOLIO_MESSAGE,
)
from app.main import create_app


def test_api_lifecycle_chat_sessions_status_and_reload() -> None:
    app = create_app()
    client = TestClient(app)

    # Health check
    health = client.get("/health")

    assert health.status_code == 200
    health_data = health.json()

    assert health_data["status"] == "healthy"
    assert health_data["chunks_count"] >= 0

    # Application status
    status = client.get("/api/v1/status")

    assert status.status_code == 200

    status_data = status.json()

    assert status_data["status"] == "healthy"
    assert status_data["uses_external_ai_apis"] is False

    knowledge_base = status_data["knowledge_base"]

    assert knowledge_base["projects_count"] == 3
    assert knowledge_base["skills_count"] > 0

    # Suggested questions
    suggestions = client.get("/api/v1/suggestions")

    assert suggestions.status_code == 200
    assert len(suggestions.json()["suggestions"]) >= 1

    # Create conversation session
    session = client.post("/api/v1/sessions")

    assert session.status_code == 200

    session_id = session.json()["session_id"]

    # Turn 1: Portfolio identity
    t1 = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "Tell me about Jaya Sonica.",
        },
    )

    assert t1.status_code == 200
    assert "Jaya" in t1.json()["answer"]
    assert "AI" in t1.json()["answer"]

    # Turn 2: Project list
    t2 = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "What projects has she developed?",
        },
    )

    assert t2.status_code == 200

    project_answer = t2.json()["answer"].lower()

    assert "rag" in project_answer
    assert "customer intelligence" in project_answer
    assert "trackora" in project_answer

    # Turn 3: Follow-up project reference
    t3 = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "Tell me more about the first one.",
        },
    )

    assert t3.status_code == 200

    assert (
        "RAG" in t3.json()["resolved_query"]
        or "Document" in t3.json()["resolved_query"]
    )

    # Turn 4: Project technology stack
    t4 = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "What technologies does it use?",
        },
    )

    assert t4.status_code == 200

    technology_answer = t4.json()["answer"].lower()

    for technology in (
        "python",
        "fastapi",
        "faiss",
        "bm25",
        "ollama",
    ):
        assert technology in technology_answer

    # Inspect session history
    history = client.get(
        f"/api/v1/sessions/{session_id}"
    )

    assert history.status_code == 200

    history_data = history.json()

    assert history_data["turn_count"] == 4
    assert history_data["active_entity"] is not None

    # Out-of-domain guardrail
    ood = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "What is the capital of France?",
        },
    )

    assert ood.status_code == 200
    assert ood.json()["answer"] == OUT_OF_DOMAIN_MESSAGE

    # Unsupported personal information
    unsupported = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "What is Jaya's phone number?",
        },
    )

    assert unsupported.status_code == 200
    assert unsupported.json()["answer"] == UNSUPPORTED_PORTFOLIO_MESSAGE

    # Education is supported
    education = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "Which college does Jaya study at?",
        },
    )

    assert education.status_code == 200
    assert "Rajalakshmi" in education.json()["answer"]

    # Clear conversation session
    clear = client.delete(
        f"/api/v1/sessions/{session_id}"
    )

    assert clear.status_code == 200
    assert clear.json()["cleared"] is True

    cleared_history = client.get(
        f"/api/v1/sessions/{session_id}"
    )

    assert cleared_history.status_code == 200
    assert cleared_history.json()["turn_count"] == 0

    # Reload knowledge base
    reload_response = client.post(
        "/api/v1/knowledge/reload"
    )

    assert reload_response.status_code == 200

    reload_data = reload_response.json()

    assert reload_data["reloaded"] is True
    assert reload_data["chunks_indexed"] >= 1