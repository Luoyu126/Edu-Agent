"""Unit tests for LLM-driven Supervisor decisions."""

from __future__ import annotations

from src.agents.supervisor import Supervisor
from src.agents.supervisor_models import SupervisorDecision
from src.core.state import create_initial_state


class FakeStructuredLLM:
    """Stub for llm.with_structured_output(...)."""

    def __init__(self, decision: SupervisorDecision | None = None, should_fail: bool = False) -> None:
        self.decision = decision
        self.should_fail = should_fail

    def invoke(self, _: object) -> SupervisorDecision:
        if self.should_fail:
            raise RuntimeError("LLM unavailable")
        assert self.decision is not None
        return self.decision


class FakeChatLLM:
    """Stub ChatOpenAI-like object."""

    def __init__(self, decision: SupervisorDecision | None = None, should_fail: bool = False) -> None:
        self._structured = FakeStructuredLLM(decision=decision, should_fail=should_fail)

    def with_structured_output(self, _: object) -> FakeStructuredLLM:
        return self._structured


def _make_state() -> dict:
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "切线", "导数定义", "导数的几何意义"],
    )
    state["elapsed_time"] = 1000
    state["remaining_time"] = 800
    state["global_mastery"] = 0.25
    state["current_concept"] = "极限"
    state["mastery_score"]["极限"] = 0.22
    return state


def test_supervisor_llm_decision_returns_structured_output() -> None:
    """Supervisor should return typed decision from structured LLM."""
    expected = SupervisorDecision(
        next_mode="accelerated",
        next_agent="Planner",
        reason="时间压力较高且掌握度偏低，先压缩路径再教学。",
        adjust_path=True,
        skip_current=False,
    )
    supervisor = Supervisor(mode=Supervisor.MODE_LLM_BASED, llm=FakeChatLLM(decision=expected))
    decision = supervisor.decide(_make_state())

    assert isinstance(decision, SupervisorDecision)
    assert decision.next_mode in ["normal", "accelerated", "remedial", "wrap_up"]
    assert decision.reason
    assert decision.adjust_path is True


def test_supervisor_fallback_on_llm_error() -> None:
    """When LLM fails, Supervisor should fallback to rule decision."""
    supervisor = Supervisor(mode=Supervisor.MODE_LLM_BASED, llm=FakeChatLLM(should_fail=True))
    state = _make_state()
    decision = supervisor.decide(state)

    assert isinstance(decision, SupervisorDecision)
    assert decision.reason.startswith("Fallback:")
    assert decision.next_mode in ["normal", "accelerated", "remedial", "wrap_up"]
