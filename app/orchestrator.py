
"""End-to-end Jaya Sonica Portfolio Chat Orchestrator.

Coordinates knowledge-base ingestion, preprocessing, question understanding,
hybrid retrieval, conversation management, and grounded answer generation.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.answer_engine import AnswerGenerationEngine
from app.config import AppConfig, DEFAULT_SUGGESTED_QUESTIONS
from app.conversation import ConversationContextResolver, SessionMemoryStore
from app.ingestion import (
    DocumentIngestionEngine,
    PortfolioDocumentParser,
    build_merged_kb_text,
    load_merged_from_cms,
)
from app.models import GeneratedAnswer, KnowledgeCatalog, SessionState
from app.nlp import QuestionUnderstandingEngine
from app.preprocessing import TextPreprocessingEngine
from app.retrieval import HybridRetrievalEngine


class PortfolioChatOrchestrator:
    """
    Central application service for Jaya Sonica's portfolio chatbot.

    Manages the complete chatbot pipeline:
    - Portfolio knowledge-base ingestion
    - Text preprocessing
    - Question understanding
    - Hybrid information retrieval
    - Multi-turn conversation resolution
    - Grounded answer generation
    - Session memory
    - Optional CMS synchronization
    - Optional analytics telemetry

    Supports atomic, thread-safe knowledge-base hot reloading.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()

        self._lock = threading.RLock()
        self._started_at = datetime.now(timezone.utc)

        # Knowledge-base ingestion
        self._ingestion = DocumentIngestionEngine(
            self.config.knowledge_base_path
        )

        # Conversation session management
        self._sessions = SessionMemoryStore(
            max_turns=self.config.max_session_turns,
            ttl_seconds=self.config.session_ttl_seconds,
            max_sessions=self.config.max_sessions,
        )

        # Pipeline components
        self._catalog: KnowledgeCatalog
        self._preprocessor: TextPreprocessingEngine
        self._nlp: QuestionUnderstandingEngine
        self._retriever: HybridRetrievalEngine
        self._resolver: ConversationContextResolver
        self._generator: AnswerGenerationEngine

        # Knowledge-base synchronization state
        self._kb_source_mode: str = "local_file"
        self._last_synced_at: Optional[str] = None

        # Build the initial pipeline using Jaya's input.txt
        catalog = self._ingestion.load()
        self._build_pipeline(catalog)

        # Optional CMS synchronization
        if self.config.cms_api_url:
            threading.Thread(
                target=self._background_cms_hydrate,
                daemon=True,
            ).start()

    # -----------------------------------------------------------------------
    # Pipeline initialization
    # -----------------------------------------------------------------------

    def _background_cms_hydrate(self) -> None:
        """Load optional CMS data without blocking application startup."""

        try:
            self.sync_from_cms()
        except Exception:
            pass

    def _build_pipeline(self, catalog: KnowledgeCatalog) -> None:
        """Build all NLP and retrieval components from a knowledge catalog."""

        preprocessor = TextPreprocessingEngine.from_catalog(catalog)

        nlp = QuestionUnderstandingEngine(
            catalog,
            preprocessor,
        )

        retriever = HybridRetrievalEngine(
            catalog=catalog,
            preprocessor=preprocessor,
            weights=self.config.retrieval_weights,
            thresholds=self.config.thresholds,
        )

        resolver = ConversationContextResolver(
            catalog,
            preprocessor,
        )

        generator = AnswerGenerationEngine(
            catalog=catalog,
            preprocessor=preprocessor,
            dedup_threshold=self.config.thresholds.dedup_similarity,
        )

        # Atomically replace the active pipeline
        with self._lock:
            self._catalog = catalog
            self._preprocessor = preprocessor
            self._nlp = nlp
            self._retriever = retriever
            self._resolver = resolver
            self._generator = generator

    # -----------------------------------------------------------------------
    # Chat processing
    # -----------------------------------------------------------------------

    def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, GeneratedAnswer]:
        """
        Process a visitor's message.

        Returns:
            Tuple containing the session ID and generated answer.
        """

        t0 = time.perf_counter()

        if not message or not message.strip():
            raise ValueError("Message cannot be empty.")

        session = self._sessions.get_or_create(session_id)

        # Obtain a consistent snapshot of the active pipeline
        with self._lock:
            resolver = self._resolver
            nlp = self._nlp
            retriever = self._retriever
            generator = self._generator

        # 1. Resolve references from previous conversation turns
        resolved_context = resolver.resolve(
            message,
            session,
        )

        # 2. Analyze the rewritten standalone question
        analysis = nlp.analyze(
            resolved_context.rewritten_query
        )

        # 3. Exclude previously displayed chunks for "show more" requests
        excluded_chunk_ids = set()

        if resolved_context.is_more_request and session.turns:
            for previous_turn in session.turns[-3:]:
                if (
                    previous_turn.active_entity
                    == resolved_context.inherited_entity
                ):
                    excluded_chunk_ids.update(
                        previous_turn.source_chunk_ids
                    )

        # 4. Perform hybrid retrieval
        retrieval = retriever.retrieve(
            analysis=analysis,
            top_k=top_k or self.config.default_top_k,
            is_follow_up=resolved_context.is_follow_up,
            excluded_chunk_ids=excluded_chunk_ids,
        )

        # 5. Generate a grounded portfolio answer
        generated = generator.generate(
            retrieval=retrieval,
            context=resolved_context,
        )

        generated.latency_ms = round(
            (time.perf_counter() - t0) * 1000.0,
            2,
        )

        # 6. Store the conversation turn
        self._sessions.record_turn(
            session.session_id,
            message,
            generated,
        )

        # 7. Send optional analytics asynchronously
        if self.config.cms_api_url:
            self._emit_chat_analytics_async(
                message,
                generated,
            )

        return session.session_id, generated

    # -----------------------------------------------------------------------
    # Analytics
    # -----------------------------------------------------------------------

    def _emit_chat_analytics_async(
        self,
        raw_query: str,
        generated: GeneratedAnswer,
    ) -> None:
        """Send optional chatbot analytics to the configured CMS."""

        payload = {
            "query": raw_query[:500],
            "resolvedQuery": generated.resolved_query[:500],
            "intent": generated.intent,
            "decision": generated.decision,
            "activeEntity": generated.active_entity,
            "activeEntityType": generated.active_entity_type,
            "confidence": generated.confidence,
            "latencyMs": generated.latency_ms,
            "wasContextResolved": generated.was_context_resolved,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        cms_url = self.config.cms_api_url
        api_key = self.config.reload_api_key

        def _send() -> None:
            try:
                headers = {
                    "Content-Type": "application/json",
                }

                if api_key:
                    headers["X-API-Key"] = api_key

                with httpx.Client(timeout=30.0) as client:
                    client.post(
                        f"{cms_url}/api/analytics/chat-event",
                        json=payload,
                        headers=headers,
                    )

            except Exception:
                pass

        threading.Thread(
            target=_send,
            daemon=True,
        ).start()

    # -----------------------------------------------------------------------
    # Conversation session management
    # -----------------------------------------------------------------------

    def create_session(
        self,
        session_id: Optional[str] = None,
    ) -> SessionState:
        """Create a new chatbot conversation session."""

        return self._sessions.create_session(session_id)

    def get_session(
        self,
        session_id: str,
    ) -> Optional[SessionState]:
        """Retrieve an existing conversation session."""

        return self._sessions.get_session(session_id)

    def clear_session(self, session_id: str) -> bool:
        """Clear conversation history while retaining the session."""

        return self._sessions.clear_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation session."""

        return self._sessions.delete_session(session_id)

    # -----------------------------------------------------------------------
    # Knowledge-base reload
    # -----------------------------------------------------------------------

    def reload_knowledge_base(
        self,
        path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Reload Jaya's input.txt and rebuild all NLP and retrieval indexes.

        This operation replaces the active pipeline atomically.
        """

        t0 = time.perf_counter()

        if path is not None:
            catalog = self._ingestion.load(path)
            changed = True
        else:
            catalog, changed = self._ingestion.reload(force=True)

        self._build_pipeline(catalog)

        with self._lock:
            self._kb_source_mode = "local_file"
            self._last_synced_at = None

        elapsed_ms = round(
            (time.perf_counter() - t0) * 1000.0,
            2,
        )

        return {
            "reloaded": True,
            "changed": changed,
            "content_hash": catalog.content_hash[:12],
            "chunks_indexed": len(catalog.chunks),
            "projects_count": len(catalog.projects),
            "skills_count": len(catalog.skills),
            "internships_count": len(catalog.internships),
            "reload_latency_ms": elapsed_ms,
        }

    # -----------------------------------------------------------------------
    # Optional CMS synchronization
    # -----------------------------------------------------------------------

    def sync_from_cms(
        self,
        cms_api_url: Optional[str] = None,
        portfolio_data: Optional[Dict[str, Any]] = None,
        projects: Optional[List[Dict[str, Any]]] = None,
        capabilities: Optional[List[Dict[str, Any]]] = None,
        viyan_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Synchronize optional portfolio CMS data.

        The local input.txt remains the primary source of Jaya's portfolio
        information.

        The legacy viyan_data argument is retained only for compatibility
        with older callers. It is intentionally not merged into the
        portfolio knowledge base.
        """

        t0 = time.perf_counter()
        prev_hash = self._catalog.content_hash

        merged_text: Optional[str] = None
        source_label = "cms_push"

        # Direct CMS payload
        if (
            portfolio_data is not None
            or projects is not None
            or capabilities is not None
        ):
            base_text = self._ingestion.knowledge_base_path.read_text(
                encoding="utf-8-sig"
            )

            merged_text = build_merged_kb_text(
                base_kb_text=base_text,
                portfolio_data=portfolio_data,
                projects=projects,
                capabilities=capabilities,
            )

        else:
            # Pull data from the configured CMS
            target_url = (
                cms_api_url
                or self.config.cms_api_url
                or ""
            ).strip().rstrip("/")

            if not target_url:
                return {
                    "synced": False,
                    "source": "local_file",
                    "changed": False,
                    "message": (
                        "CMS_API_URL is not configured and "
                        "no portfolio payload was supplied."
                    ),
                    "content_hash": prev_hash[:12],
                    "chunks_indexed": len(self._catalog.chunks),
                    "projects_count": len(self._catalog.projects),
                    "skills_count": len(self._catalog.skills),
                    "sync_latency_ms": round(
                        (time.perf_counter() - t0) * 1000.0,
                        2,
                    ),
                }

            source_label = f"cms_pull:{target_url}"

            merged_text = load_merged_from_cms(
                target_url,
                self._ingestion.knowledge_base_path,
            )

        # Do not replace the active knowledge base with empty CMS data
        if not merged_text:
            return {
                "synced": False,
                "source": source_label,
                "changed": False,
                "message": (
                    "CMS returned no portfolio records. "
                    "The existing knowledge base was preserved."
                ),
                "content_hash": prev_hash[:12],
                "chunks_indexed": len(self._catalog.chunks),
                "projects_count": len(self._catalog.projects),
                "skills_count": len(self._catalog.skills),
                "sync_latency_ms": round(
                    (time.perf_counter() - t0) * 1000.0,
                    2,
                ),
            }

        # Parse and rebuild the complete knowledge catalog
        parser = PortfolioDocumentParser()

        catalog = parser.parse_text(
            merged_text,
            source_path=source_label,
        )

        self._build_pipeline(catalog)

        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self._kb_source_mode = "cms_live_sync"
            self._last_synced_at = now_iso

        return {
            "synced": True,
            "source": source_label,
            "changed": catalog.content_hash != prev_hash,
            "message": (
                "Portfolio knowledge base synchronized "
                "and retrieval indexes rebuilt."
            ),
            "content_hash": catalog.content_hash[:12],
            "chunks_indexed": len(catalog.chunks),
            "projects_count": len(catalog.projects),
            "skills_count": len(catalog.skills),
            "internships_count": len(catalog.internships),
            "sync_latency_ms": round(
                (time.perf_counter() - t0) * 1000.0,
                2,
            ),
        }

    # -----------------------------------------------------------------------
    # Application health and knowledge-base status
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return chatbot health and portfolio knowledge-base statistics."""

        with self._lock:
            catalog = self._catalog
            source_mode = self._kb_source_mode
            last_synced = self._last_synced_at

        uptime_sec = round(
            (
                datetime.now(timezone.utc)
                - self._started_at
            ).total_seconds(),
            1,
        )

        return {
            "status": "healthy",
            "app_name": self.config.app_name,
            "version": self.config.app_version,
            "uses_pretrained_models": True,
            "uses_external_ai_apis": False,
            "uptime_seconds": uptime_sec,
            "knowledge_base": {
                "source_path": str(catalog.source_path),
                "source_mode": source_mode,
                "last_synced_at": last_synced,
                "content_hash": catalog.content_hash[:12],
                "loaded_at": catalog.loaded_at.isoformat(),
                "total_lines": catalog.total_lines,
                "sections_count": len(catalog.sections),
                "chunks_count": len(catalog.chunks),
                "projects_count": len(catalog.projects),
                "skills_count": len(catalog.skills),
                "internships_count": len(catalog.internships),
                "technologies_indexed": len(
                    catalog.all_technologies
                ),
            },
            "active_sessions": self._sessions.active_session_count(),
        }

    # -----------------------------------------------------------------------
    # Suggested questions
    # -----------------------------------------------------------------------

    @staticmethod
    def get_suggested_questions() -> List[str]:
        """Return suggested questions for Jaya Sonica's portfolio chatbot."""

        return list(DEFAULT_SUGGESTED_QUESTIONS)
