"""Pydantic schemas for ChronosTutor API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


QuestionType = Literal["objective", "open_ended", "hybrid"]


class StartSessionRequest(BaseModel):
    """Request payload to start a tutoring session."""

    target_concept: str = "导数的几何意义"
    learning_path: list[str] | None = None
    initial_mastery: dict[str, float] = Field(default_factory=dict)
    total_time: int = 1800


class StartSessionResponse(BaseModel):
    """Response payload for a created session."""

    session_id: str
    state: dict[str, Any]
    tutor_response: str
    mode_reason: str


class TurnRequest(BaseModel):
    """Request payload for one user turn."""

    user_response: str
    question_type: QuestionType = "open_ended"
    is_correct: bool | None = None
    turn_seconds: int | None = Field(default=None, ge=0)


class TurnResponse(BaseModel):
    """Response payload for one tutor turn."""

    session_id: str
    state: dict[str, Any]
    tutor_response: str
    mode_reason: str
    evaluation_strategy: str | None


class SessionStateResponse(BaseModel):
    """Current state response payload."""

    session_id: str
    state: dict[str, Any]


class SessionLogsResponse(BaseModel):
    """Session logs response payload."""

    session_id: str
    events: list[dict[str, Any]]


class EndSessionResponse(BaseModel):
    """Session final summary payload."""

    session_id: str
    summary: dict[str, Any]
