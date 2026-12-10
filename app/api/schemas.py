"""Pydantic v2 request and response schemas for the Jaya Sonica Portfolio Chatbot REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=1200,
        description="Visitor question about Jaya Sonica's portfolio"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional conversation session identifier"
    )


class SourceCitationResponse(BaseModel):
    chunk_id: str
    section_title: str
    subsection: str
    entity_scope: str
    line_start: int
    line_end: int
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str
    decision: str
    confidence: float
    resolved_query: str
    was_context_resolved: bool
    resolution_notes: List[str] = Field(default_factory=list)
    sources: List[SourceCitationResponse] = Field(default_factory=list)
    suggested_followups: List[str] = Field(default_factory=list)
    latency_ms: float


class SessionCreateResponse(BaseModel):
    session_id: str
    created_at: str


class TurnHistoryItem(BaseModel):
    turn_index: int
    timestamp: str
    user_message: str
    rewritten_query: str
    intent: str
    decision: str
    answer: str
    active_entity: Optional[str] = None


class SessionDetailResponse(BaseModel):
    session_id: str
    created_at: str
    updated_at: str
    active_entity: Optional[str] = None
    active_entity_type: Optional[str] = None
    turn_count: int
    turns: List[TurnHistoryItem] = Field(default_factory=list)


class ClearSessionResponse(BaseModel):
    session_id: str
    cleared: bool
    message: str


class ReloadResponse(BaseModel):
    reloaded: bool
    changed: bool
    content_hash: str
    chunks_indexed: int
    projects_count: int
    skills_count: int
    reload_latency_ms: float


class SyncRequest(BaseModel):
    """Optional portfolio knowledge-base synchronization request."""

    cms_api_url: Optional[str] = Field(
        default=None,
        description="Optional external CMS API endpoint"
    )

    portfolioData: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Jaya Sonica's personal and professional portfolio information"
    )

    projects: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Portfolio projects such as RAG, Customer Intelligence, and Trackora"
    )

    skills: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Programming, AI/ML, GenAI, RAG, BI, frontend, and backend skills"
    )

    education: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Academic details and educational qualifications"
    )

    internship: Optional[Dict[str, Any]] = Field(
        default=None,
        description="AI and Machine Learning internship information"
    )

    music: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Veena journey, music qualifications, and achievements"
    )


class SyncResponse(BaseModel):
    synced: bool
    source: str
    changed: bool
    message: str
    content_hash: str
    chunks_indexed: int
    projects_count: int
    skills_count: int
    sync_latency_ms: float


class StatusResponse(BaseModel):
    status: str
    app_name: str
    version: str
    uses_pretrained_models: bool
    uses_external_ai_apis: bool
    uptime_seconds: float
    knowledge_base: Dict[str, Any]
    active_sessions: int


class SuggestionsResponse(BaseModel):
    suggestions: List[str]