"""Grounded follow-up Q&A entrypoint backed by the hybrid contextual reasoning engine."""

from __future__ import annotations

from app.models.schemas import AskResponse, IntentAnalysis
from app.services.reasoning import reason_about_question
from app.services.session_store import ActiveSession


def answer_question(
    session: ActiveSession,
    question: str,
    language_override: str | None = None,
    analysis: IntentAnalysis | None = None,
) -> AskResponse:
    """Answer a follow-up question strictly from session observation and comparison context."""
    return reason_about_question(
        session=session,
        question=question,
        language_override=language_override,
        analysis=analysis,
    )
