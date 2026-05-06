"""Structured decision model for Supervisor orchestration."""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing_extensions import Literal


class SupervisorDecision(BaseModel):
    """Supervisor decision output."""

    next_mode: Literal["normal", "accelerated", "remedial", "wrap_up"] = Field(
        description="Next pacing mode",
    )
    next_agent: Literal["Tutor", "Planner", "Evaluator"] = Field(
        default="Tutor",
        description="Next responsible sub-agent",
    )
    reason: str = Field(
        description="Decision explanation for debugging and logs",
    )
    adjust_path: bool = Field(
        default=False,
        description="Whether Planner should re-plan the learning path",
    )
    skip_current: bool = Field(
        default=False,
        description="Whether current concept should be skipped",
    )
