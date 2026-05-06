"""Tests for real-time session timer behavior."""

from __future__ import annotations

import time

from api.schemas import StartSessionRequest, TurnRequest
from api.session_manager import SessionManager
from src.agents.supervisor import SupervisorAgent


class FakeClock:
    """Deterministic clock for timer tests."""

    def __init__(self) -> None:
        self._value = 0.0

    def __call__(self) -> float:
        return self._value

    def advance(self, seconds: float) -> None:
        self._value += seconds


def test_timer_starts_immediately_after_session_creation() -> None:
    """Countdown should start right after session start."""
    clock = FakeClock()
    manager = SessionManager(
        supervisor=SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED),
        time_fn=clock,
        enable_background_timer=False,
    )

    start = manager.start_session(request=StartSessionRequest(target_concept="导数的几何意义"))
    session_id = start["session_id"]

    clock.advance(15)
    state_after_wait = manager.get_state(session_id)["state"]
    assert state_after_wait["elapsed_time"] == 15
    assert state_after_wait["remaining_time"] == 1785

    manager.run_turn(
        session_id,
        TurnRequest(
            user_response="导数描述变化率。",
            question_type="open_ended",
            turn_seconds=0,
        ),
    )

    elapsed_after_reply = manager.get_state(session_id)["state"]["elapsed_time"]
    clock.advance(6)
    state_after_wait = manager.get_state(session_id)["state"]

    assert state_after_wait["elapsed_time"] >= elapsed_after_reply + 6
    assert state_after_wait["remaining_time"] <= 1800 - (elapsed_after_reply + 6)


def test_background_timer_counts_without_new_submissions() -> None:
    """Background thread should keep counting down without submissions."""
    manager = SessionManager(
        supervisor=SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED),
        enable_background_timer=True,
        tick_interval_seconds=0.05,
    )
    try:
        start = manager.start_session(request=StartSessionRequest(target_concept="导数的几何意义"))
        session_id = start["session_id"]

        time.sleep(0.2)
        state_before_reply = manager.get_state(session_id)["state"]
        assert state_before_reply["elapsed_time"] >= 0

        manager.run_turn(
            session_id,
            TurnRequest(user_response="先做一次回答来激活计时器。", question_type="open_ended", turn_seconds=0),
        )
        elapsed_before_idle = manager.get_state(session_id)["state"]["elapsed_time"]

        time.sleep(1.2)
        state_after_idle = manager.get_state(session_id)["state"]
        assert state_after_idle["elapsed_time"] >= elapsed_before_idle + 1
    finally:
        manager.shutdown()
