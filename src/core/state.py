"""State definitions and helpers for ChronosTutor."""

from __future__ import annotations

from typing import Dict, List, Literal, TypedDict

from config.settings import TIME_CONFIG


class ChronosState(TypedDict):
    """Core workflow state shared by all agents."""

    total_time: int
    remaining_time: int
    elapsed_time: int
    target_concept: str
    current_concept: str
    mastery_score: Dict[str, float]
    global_mastery: float
    pacing_mode: Literal["normal", "accelerated", "remedial", "wrap_up"]
    learning_path: List[str]
    dialogue_history: List[Dict[str, str]]
    script_index: int


def create_initial_state(
    target_concept: str,
    learning_path: List[str],
    mastery_score: Dict[str, float] | None = None,
    total_time: int = TIME_CONFIG.total_time_budget_seconds,
) -> ChronosState:
    """Create a normalized initial state for a new session."""
    concept_mastery = dict(mastery_score or {})
    path = list(learning_path)
    current = path[0] if path else target_concept

    return {
        "total_time": total_time,
        "remaining_time": total_time,
        "elapsed_time": 0,
        "target_concept": target_concept,
        "current_concept": current,
        "mastery_score": concept_mastery,
        "global_mastery": _compute_global_mastery(concept_mastery),
        "pacing_mode": "normal",
        "learning_path": path,
        "dialogue_history": [],
        "script_index": 0,
    }


def advance_time(state: ChronosState, delta_seconds: int) -> ChronosState:
    """Update elapsed/remaining time while keeping values in valid range."""
    if delta_seconds < 0:
        raise ValueError("delta_seconds must be non-negative")

    elapsed = min(state["elapsed_time"] + delta_seconds, state["total_time"])
    remaining = max(state["total_time"] - elapsed, 0)

    updated_state = dict(state)
    updated_state["elapsed_time"] = elapsed
    updated_state["remaining_time"] = remaining
    return updated_state


def _compute_global_mastery(mastery_score: Dict[str, float]) -> float:
    """Compute average mastery score, defaulting to 0.0 for empty input."""
    if not mastery_score:
        return 0.0
    return sum(mastery_score.values()) / len(mastery_score)
