"""Thread-safe session memory store for the Jaya Sonica Portfolio Chatbot.

Tracks conversation history, active portfolio entities, and previously
displayed information to support contextual follow-up questions.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from app.models import GeneratedAnswer, SessionState, TurnRecord


class SessionMemoryStore:
    """
    In-memory per-session conversation store.

    Features:
      - Full conversation history.
      - Active portfolio entity and entity type.
      - Previously listed entities for ordinal questions.
      - Previously displayed facets to reduce repetitive answers.
      - Automatic session expiration using TTL.
      - Bounded conversation history and session capacity.
      - Thread-safe session operations.
    """

    def __init__(
        self,
        max_turns: int = 30,
        ttl_seconds: int = 3600,
        max_sessions: int = 1000,
    ) -> None:
        self._max_turns = max_turns
        self._ttl_seconds = ttl_seconds
        self._max_sessions = max_sessions

        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()

    def create_session(
        self,
        session_id: Optional[str] = None,
    ) -> SessionState:
        """Create a new conversation session."""

        with self._lock:
            self._evict_expired_locked()

            sid = (session_id or "").strip() or uuid.uuid4().hex
            now = datetime.now(timezone.utc)

            state = SessionState(
                session_id=sid,
                created_at=now,
                updated_at=now,
            )

            self._sessions[sid] = state
            self._enforce_capacity_locked()

            return state

    def get_session(
        self,
        session_id: str,
    ) -> Optional[SessionState]:
        """Retrieve an existing session if it has not expired."""

        with self._lock:
            self._evict_expired_locked()
            return self._sessions.get(session_id)

    def get_or_create(
        self,
        session_id: Optional[str] = None,
    ) -> SessionState:
        """Retrieve an existing session or create a new one."""

        with self._lock:
            self._evict_expired_locked()

            if session_id and session_id.strip() in self._sessions:
                return self._sessions[session_id.strip()]

            return self.create_session(session_id)

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        generated: GeneratedAnswer,
    ) -> TurnRecord:
        """Save a conversation turn and update portfolio context."""

        with self._lock:
            state = self.get_or_create(session_id)
            now = datetime.now(timezone.utc)

            turn = TurnRecord(
                turn_index=len(state.turns) + 1,
                timestamp=now,
                user_message=user_message,
                rewritten_query=generated.resolved_query,
                intent=generated.intent,
                decision=generated.decision,
                answer=generated.answer,
                active_entity=generated.active_entity,
                active_entity_type=generated.active_entity_type,
                listed_entities=list(generated.listed_entities),
                facets_shown=list(generated.facets_shown),
                source_chunk_ids=[
                    source.chunk_id for source in generated.sources
                ],
            )

            state.turns.append(turn)

            if len(state.turns) > self._max_turns:
                state.turns = state.turns[-self._max_turns:]

            state.updated_at = now
            state.last_intent = generated.intent

            # Update conversational focus only for grounded answers.
            if generated.decision == "answer":

                if generated.active_entity:
                    state.active_entity = generated.active_entity
                    state.active_entity_type = generated.active_entity_type

                if generated.listed_entities:
                    state.last_listed_entities = list(
                        generated.listed_entities
                    )

                if generated.active_entity and generated.facets_shown:
                    bucket = state.shown_facets.setdefault(
                        generated.active_entity,
                        [],
                    )

                    for facet in generated.facets_shown:
                        if facet not in bucket:
                            bucket.append(facet)

            return turn

    def clear_session(self, session_id: str) -> bool:
        """Clear conversation history and contextual memory."""

        with self._lock:
            state = self._sessions.get(session_id)

            if state is None:
                return False

            now = datetime.now(timezone.utc)

            state.turns.clear()
            state.active_entity = None
            state.active_entity_type = None
            state.last_listed_entities.clear()
            state.last_intent = None
            state.shown_facets.clear()
            state.updated_at = now

            return True

    def delete_session(self, session_id: str) -> bool:
        """Permanently remove a session from memory."""

        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def active_session_count(self) -> int:
        """Return the number of active, non-expired sessions."""

        with self._lock:
            self._evict_expired_locked()
            return len(self._sessions)

    def recent_entity_of_type(
        self,
        session: SessionState,
        allowed_types: Tuple[str, ...],
    ) -> Optional[Tuple[str, str]]:
        """
        Find the most recently active portfolio entity matching
        one of the requested entity types.
        """

        if (
            session.active_entity
            and session.active_entity_type in allowed_types
        ):
            return (
                session.active_entity,
                session.active_entity_type,
            )

        for turn in reversed(session.turns):
            if (
                turn.active_entity
                and turn.active_entity_type in allowed_types
            ):
                return (
                    turn.active_entity,
                    turn.active_entity_type,
                )

        return None

    def _evict_expired_locked(self) -> None:
        """Remove sessions that have exceeded their TTL."""

        cutoff = datetime.now(timezone.utc) - timedelta(
            seconds=self._ttl_seconds
        )

        expired = [
            sid
            for sid, state in self._sessions.items()
            if state.updated_at < cutoff
        ]

        for sid in expired:
            self._sessions.pop(sid, None)

    def _enforce_capacity_locked(self) -> None:
        """Remove oldest sessions when the session limit is exceeded."""

        if len(self._sessions) <= self._max_sessions:
            return

        oldest = sorted(
            self._sessions.items(),
            key=lambda item: item[1].updated_at,
        )

        excess = len(self._sessions) - self._max_sessions

        for sid, _ in oldest[:excess]:
            self._sessions.pop(sid, None)