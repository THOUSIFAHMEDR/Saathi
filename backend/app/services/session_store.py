"""In-memory session and conversation context manager for active SAATHI sessions.

Privacy guarantee: No raw camera images or audio recordings are stored here or persisted to disk.
All conversational turns and observations are cleared when the session stops.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Literal

from app.languages import normalize_language_code
from app.models.schemas import ComparisonResult, ObservationResult, SessionStateResponse

MAX_CONVERSATION_TURNS = 12


@dataclass
class ConversationTurn:
    """Single ephemeral conversation turn inside an active session."""

    role: Literal["user", "assistant"]
    text: str
    language: str
    intent: str = ""
    referenced_class: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ActiveSession:
    """In-memory state and temporary context for a single SAATHI awareness session."""

    session_id: str
    status: Literal["idle", "active", "paused"] = "idle"
    active_language: str = "en"
    preferred_language: str | None = None
    observation_1: ObservationResult | None = None
    observation_2: ObservationResult | None = None
    comparison: ComparisonResult | None = None
    turns: deque[ConversationTurn] = field(
        default_factory=lambda: deque(maxlen=MAX_CONVERSATION_TURNS)
    )
    last_referenced_class: str | None = None
    last_assistant_response: str | None = None
    last_response_details: str | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionStore:
    """Thread-safe in-memory session and conversation context registry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._sessions: dict[str, ActiveSession] = {}

    def get_or_create(self, session_id: str = "default") -> ActiveSession:
        """Return existing session or create a fresh idle one."""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = ActiveSession(session_id=session_id)
            return self._sessions[session_id]

    def start_session(self, session_id: str = "default", language: str | None = None) -> ActiveSession:
        """Activate a session and reset stale observations while preserving explicit language preference."""
        with self._lock:
            existing = self._sessions.get(session_id)
            pref = existing.preferred_language if existing else None
            lang = (
                normalize_language_code(language)
                if language
                else (existing.active_language if existing else "en")
            )
            session = ActiveSession(
                session_id=session_id,
                status="active",
                active_language=lang,
                preferred_language=pref,
                updated_at=datetime.now(timezone.utc),
            )
            self._sessions[session_id] = session
            return session

    def pause_session(self, session_id: str = "default") -> ActiveSession:
        """Pause an active session while keeping current observations and conversation in memory."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(session_id=session_id)
            if session.status == "active":
                session.status = "paused"
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session
            return session

    def resume_session(self, session_id: str = "default") -> ActiveSession:
        """Resume a paused or idle session."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(session_id=session_id)
            session.status = "active"
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session
            return session

    def stop_and_clear(self, session_id: str = "default") -> ActiveSession:
        """Stop awareness and immediately wipe observations, comparisons, and conversation history."""
        with self._lock:
            existing = self._sessions.get(session_id)
            lang = existing.active_language if existing else "en"
            pref = existing.preferred_language if existing else None
            cleared = ActiveSession(
                session_id=session_id,
                status="idle",
                active_language=lang,
                preferred_language=pref,
                observation_1=None,
                observation_2=None,
                comparison=None,
                turns=deque(maxlen=MAX_CONVERSATION_TURNS),
                last_referenced_class=None,
                last_assistant_response=None,
                last_response_details=None,
                updated_at=datetime.now(timezone.utc),
            )
            self._sessions[session_id] = cleared
            return cleared

    def set_language(
        self,
        session_id: str,
        language: str,
        is_explicit_preference: bool = False,
    ) -> ActiveSession:
        """Update the active language (and optionally explicit preferred language) for a session."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(session_id=session_id)
            norm = normalize_language_code(language)
            session.active_language = norm
            if is_explicit_preference:
                session.preferred_language = norm
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session
            return session

    def set_observation(
        self,
        session_id: str,
        obs: ObservationResult,
        promote_previous: bool = False,
    ) -> ActiveSession:
        """Store observation 1 or 2. When promote_previous is True, slide previous obs2 into obs1."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(
                session_id=session_id, status="active"
            )
            if obs.observation_index == 1:
                session.observation_1 = obs
                session.observation_2 = None
                session.comparison = None
            else:
                if promote_previous and session.observation_2 is not None:
                    promoted = session.observation_2.model_copy(update={"observation_index": 1})
                    session.observation_1 = promoted
                session.observation_2 = obs
                session.comparison = None
            if obs.detections and not session.last_referenced_class:
                session.last_referenced_class = obs.detections[0].class_name
            session.last_assistant_response = obs.spoken_summary
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session
            return session

    def set_comparison(self, session_id: str, comparison: ComparisonResult) -> ActiveSession:
        """Store comparison result in the active session."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(
                session_id=session_id, status="active"
            )
            session.comparison = comparison
            session.last_assistant_response = comparison.spoken_summary
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session
            return session

    def record_turn(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        text: str,
        language: str,
        intent: str = "",
        referenced_class: str | None = None,
        details: str | None = None,
    ) -> None:
        """Append a conversation turn and update coreference context."""
        with self._lock:
            session = self._sessions.get(session_id) or ActiveSession(session_id=session_id)
            session.turns.append(
                ConversationTurn(
                    role=role,
                    text=text,
                    language=language,
                    intent=intent,
                    referenced_class=referenced_class,
                )
            )
            if referenced_class:
                session.last_referenced_class = referenced_class
            if role == "assistant":
                session.last_assistant_response = text
                if details is not None:
                    session.last_response_details = details
            session.updated_at = datetime.now(timezone.utc)
            self._sessions[session_id] = session

    def to_response(self, session: ActiveSession, message: str = "") -> SessionStateResponse:
        """Convert internal session state to API response schema."""
        return SessionStateResponse(
            session_id=session.session_id,
            status=session.status,
            active_language=session.active_language,
            preferred_language=session.preferred_language,
            has_observation_1=session.observation_1 is not None,
            has_observation_2=session.observation_2 is not None,
            has_comparison=session.comparison is not None,
            last_referenced_class=session.last_referenced_class,
            turn_count=len(session.turns),
            observation_1=session.observation_1,
            observation_2=session.observation_2,
            comparison=session.comparison,
            message=message,
        )


session_store = SessionStore()
