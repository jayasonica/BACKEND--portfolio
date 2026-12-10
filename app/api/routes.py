
"""FastAPI REST endpoints for the Jaya Sonica Portfolio Chatbot."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.orchestrator import PortfolioChatOrchestrator

from .schemas import (
    ChatRequest,
    ChatResponse,
    ClearSessionResponse,
    ReloadResponse,
    SessionCreateResponse,
    SessionDetailResponse,
    SourceCitationResponse,
    StatusResponse,
    SuggestionsResponse,
    SyncRequest,
    SyncResponse,
    TurnHistoryItem,
)


def create_router(orchestrator: PortfolioChatOrchestrator) -> APIRouter:
    router = APIRouter(
        prefix="/api/v1",
        tags=["Portfolio Chatbot"],
    )

    @router.post("/chat", response_model=ChatResponse)
    def send_message(payload: ChatRequest) -> ChatResponse:
        message = payload.message.strip()

        if not message:
            raise HTTPException(
                status_code=422,
                detail="Message must not be blank.",
            )

        session_id, result = orchestrator.chat(
            message=message,
            session_id=payload.session_id,
        )

        return ChatResponse(
            session_id=session_id,
            answer=result.answer,
            intent=result.intent,
            decision=result.decision,
            confidence=result.confidence,
            resolved_query=result.resolved_query,
            was_context_resolved=result.was_context_resolved,
            resolution_notes=result.resolution_notes,
            sources=[
                SourceCitationResponse(
                    chunk_id=source.chunk_id,
                    section_title=source.section_title,
                    subsection=source.subsection,
                    entity_scope=source.entity_scope,
                    line_start=source.line_start,
                    line_end=source.line_end,
                    score=source.score,
                )
                for source in result.sources
            ],
            suggested_followups=result.suggested_followups,
            latency_ms=result.latency_ms,
        )

    @router.post("/sessions", response_model=SessionCreateResponse)
    def create_session() -> SessionCreateResponse:
        state = orchestrator.create_session()

        return SessionCreateResponse(
            session_id=state.session_id,
            created_at=state.created_at.isoformat(),
        )

    @router.get(
        "/sessions/{session_id}",
        response_model=SessionDetailResponse,
    )
    def get_session(session_id: str) -> SessionDetailResponse:
        state = orchestrator.get_session(session_id)

        if state is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session '{session_id}' not found.",
            )

        return SessionDetailResponse(
            session_id=state.session_id,
            created_at=state.created_at.isoformat(),
            updated_at=state.updated_at.isoformat(),
            active_entity=state.active_entity,
            active_entity_type=state.active_entity_type,
            turn_count=len(state.turns),
            turns=[
                TurnHistoryItem(
                    turn_index=turn.turn_index,
                    timestamp=turn.timestamp.isoformat(),
                    user_message=turn.user_message,
                    rewritten_query=turn.rewritten_query,
                    intent=turn.intent,
                    decision=turn.decision,
                    answer=turn.answer,
                    active_entity=turn.active_entity,
                )
                for turn in state.turns
            ],
        )

    @router.post(
        "/sessions/{session_id}/clear",
        response_model=ClearSessionResponse,
    )
    @router.delete(
        "/sessions/{session_id}",
        response_model=ClearSessionResponse,
    )
    def clear_session(session_id: str) -> ClearSessionResponse:
        cleared = orchestrator.clear_session(session_id)

        if not cleared:
            orchestrator.create_session(session_id)

            return ClearSessionResponse(
                session_id=session_id,
                cleared=True,
                message="Session initialized cleanly.",
            )

        return ClearSessionResponse(
            session_id=session_id,
            cleared=True,
            message="Conversation history cleared.",
        )

    @router.get("/status", response_model=StatusResponse)
    def system_status() -> StatusResponse:
        return StatusResponse(**orchestrator.get_status())

    @router.post(
        "/knowledge/reload",
        response_model=ReloadResponse,
    )
    def reload_knowledge_base(
        x_api_key: Optional[str] = Header(default=None),
    ) -> ReloadResponse:
        required_key = orchestrator.config.reload_api_key

        if required_key and (
            not x_api_key
            or x_api_key.strip() != required_key
        ):
            raise HTTPException(
                status_code=401,
                detail="Valid X-API-Key header required to reload knowledge base.",
            )

        try:
            info = orchestrator.reload_knowledge_base()
            return ReloadResponse(**info)

        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    @router.post(
        "/knowledge/sync",
        response_model=SyncResponse,
    )
    def sync_knowledge_base(
        payload: Optional[SyncRequest] = None,
        x_api_key: Optional[str] = Header(default=None),
    ) -> SyncResponse:
        required_key = orchestrator.config.reload_api_key

        if required_key and (
            not x_api_key
            or x_api_key.strip() != required_key
        ):
            raise HTTPException(
                status_code=401,
                detail="Valid X-API-Key header required to sync knowledge base.",
            )

        portfolio_data = (
            dict(payload.portfolioData)
            if payload and payload.portfolioData
            else {}
        )

        if payload:
            if payload.education is not None:
                portfolio_data["education"] = payload.education

            if payload.internship is not None:
                portfolio_data["internship"] = payload.internship

            if payload.music is not None:
                portfolio_data["music"] = payload.music

        info = orchestrator.sync_from_cms(
            cms_api_url=payload.cms_api_url if payload else None,
            portfolio_data=portfolio_data or None,
            projects=payload.projects if payload else None,
            capabilities=payload.skills if payload else None,
            viyan_data=payload.internship if payload else None,
        )

        return SyncResponse(**info)

    @router.get(
        "/suggestions",
        response_model=SuggestionsResponse,
    )
    def get_suggestions() -> SuggestionsResponse:
        return SuggestionsResponse(
            suggestions=orchestrator.get_suggested_questions()
        )

    return router
