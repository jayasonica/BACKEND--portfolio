"""FastAPI application factory and Uvicorn entrypoint for Jaya Sonica's Portfolio Chatbot."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import create_router
from app.config import AppConfig
from app.orchestrator import PortfolioChatOrchestrator


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    """Create and configure the portfolio chatbot application."""

    cfg = config or AppConfig()
    orchestrator = PortfolioChatOrchestrator(cfg)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Custom conversational AI assistant for Jaya Sonica S.'s portfolio, "
            "focused on Artificial Intelligence, Machine Learning, Generative AI, "
            "LLM applications, RAG systems, projects, technical skills, education, "
            "and internship experience. "
            "Built using custom Python NLP, hybrid information retrieval, "
            "and deterministic multi-turn conversation handling."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.orchestrator = orchestrator
    app.include_router(create_router(orchestrator))

    @app.get("/health", tags=["Health"])
    def health_check() -> dict:
        """Return application health and knowledge-base statistics."""

        status = orchestrator.get_status()

        return {
            "status": status["status"],
            "uses_pretrained_models": False,
            "chunks_count": status["knowledge_base"]["chunks_count"],
        }

    return app


app = create_app()