
"""Unit and integration tests for live CMS-to-Chatbot synchronization."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import UNSUPPORTED_PORTFOLIO_MESSAGE
from app.main import create_app


def test_cms_push_sync_adds_published_project_and_filters_drafts() -> None:
    app = create_app()
    client = TestClient(app)

    cms_projects = [
        {
            "number": "04",
            "slug": "ai-document-classifier",
            "title": "AI Document Classification System",
            "subtitle": "Intelligent document classification using NLP",
            "status": "published",
            "problem": "Manual document classification requires repetitive effort.",
            "outcome": "Automated document categorization using machine learning.",
            "role": "AI/ML Developer",
            "tech": [
                "Python",
                "Scikit-learn",
                "NLP",
                "TF-IDF",
            ],
            "architecture": {
                "description": "Text preprocessing and classification pipeline",
                "components": [
                    {
                        "name": "Text Processing",
                        "description": "Prepares document text for classification.",
                    },
                    {
                        "name": "Classification Engine",
                        "description": "Predicts document categories.",
                    },
                ],
            },
        },
        {
            "number": "05",
            "slug": "unreleased-draft",
            "title": "Unreleased Draft Project",
            "subtitle": "Private draft",
            "status": "draft",
            "problem": "Draft content.",
            "outcome": "Draft content.",
            "role": "Draft content.",
            "tech": ["Python"],
        },
    ]

    response = client.post(
        "/api/v1/knowledge/sync",
        json={"projects": cms_projects},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["synced"] is True
    assert body["projects_count"] == 4

    # Ask for the project list after synchronization.
    first = client.post(
        "/api/v1/chat",
        json={"message": "What projects has Jaya developed?"},
    )

    assert first.status_code == 200

    session_id = first.json()["session_id"]
    answer = first.json()["answer"].lower()

    assert "rag" in answer
    assert "customer intelligence" in answer
    assert "trackora" in answer
    assert "document classification" in answer
    assert "unreleased draft project" not in answer

    # Ask about the newly synchronized project.
    second = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "Tell me more about the fourth project.",
        },
    )

    assert second.status_code == 200

    assert (
        "Document Classification" in second.json()["resolved_query"]
        or "AI Document" in second.json()["resolved_query"]
    )

    # Follow-up about its technology stack.
    third = client.post(
        "/api/v1/chat",
        json={
            "session_id": session_id,
            "message": "What technologies does it use?",
        },
    )

    assert third.status_code == 200

    technology_answer = third.json()["answer"].lower()

    assert "python" in technology_answer
    assert "scikit-learn" in technology_answer or "scikit learn" in technology_answer
    assert "nlp" in technology_answer

    # Existing internship information must remain available.
    internship = client.post(
        "/api/v1/chat",
        json={
            "message": "Where did Jaya complete her AI and Machine Learning internship?",
        },
    )

    assert internship.status_code == 200
    assert "Viyan" in internship.json()["answer"]


def test_cms_sync_does_not_expose_viyan_company_information() -> None:
    app = create_app()
    client = TestClient(app)

    internship_payload = {
        "companyName": "Viyan Infotech",
        "role": "AI & Machine Learning Intern",
        "domain": [
            "Artificial Intelligence",
            "Machine Learning",
            "Generative AI",
        ],
        "description": (
            "Internship experience involving Python-based AI development, "
            "NLP, LLMs, transformers, and RAG."
        ),
        "technologies": [
            "Python",
            "NLP",
            "LLMs",
            "Transformers",
            "RAG",
        ],
        "responsibilities": [
            "Python-based AI development",
            "Data preprocessing",
            "AI application integration",
        ],
        "products": [
            {
                "name": "Unrelated Company Product",
                "description": "Must not be exposed by the portfolio chatbot.",
            }
        ],
        "services": [
            {
                "name": "Unrelated Company Service",
                "description": "Must not be exposed by the portfolio chatbot.",
            }
        ],
    }

    response = client.post(
        "/api/v1/knowledge/sync",
        json={"internship": internship_payload},
    )

    assert response.status_code == 200
    assert response.json()["synced"] is True

    # Internship information should be available.
    internship = client.post(
        "/api/v1/chat",
        json={
            "message": "Tell me about Jaya's internship at Viyan Infotech.",
        },
    )

    assert internship.status_code == 200

    internship_answer = internship.json()["answer"].lower()

    assert "viyan" in internship_answer
    assert "intern" in internship_answer

    # Company products must not be exposed.
    products = client.post(
        "/api/v1/chat",
        json={
            "message": "What products does Viyan Infotech build?",
        },
    )

    assert products.status_code == 200
    assert products.json()["answer"] == UNSUPPORTED_PORTFOLIO_MESSAGE

    # Company services must not be exposed.
    services = client.post(
        "/api/v1/chat",
        json={
            "message": "What services does Viyan Infotech provide?",
        },
    )

    assert services.status_code == 200
    assert services.json()["answer"] == UNSUPPORTED_PORTFOLIO_MESSAGE


def test_cms_sync_does_not_add_music_information() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/knowledge/sync",
        json={
            "portfolioData": {
                "music": {
                    "title": "Music Journey",
                    "description": "This information must not enter the chatbot.",
                }
            }
        },
    )

    assert response.status_code == 200

    music = client.post(
        "/api/v1/chat",
        json={
            "message": "Tell me about Jaya's music journey.",
        },
    )

    assert music.status_code == 200
    assert music.json()["answer"] == UNSUPPORTED_PORTFOLIO_MESSAGE
