"""Tests for ChronosState creation and update logic."""

import pytest

from src.core.state import advance_time, create_initial_state


def test_create_initial_state_sets_expected_defaults() -> None:
    """New sessions should get normalized default fields."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
        mastery_score={"函数": 0.2, "极限": 0.4},
    )

    assert state["total_time"] == 1800
    assert state["remaining_time"] == 1800
    assert state["elapsed_time"] == 0
    assert state["target_concept"] == "导数的几何意义"
    assert state["current_concept"] == "函数"
    assert state["global_mastery"] == pytest.approx(0.3)
    assert state["pacing_mode"] == "normal"
    assert state["dialogue_history"] == []
    assert state["script_index"] == 0


def test_advance_time_updates_elapsed_and_remaining() -> None:
    """Time update should increment elapsed and decrement remaining."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
    )
    updated = advance_time(state, delta_seconds=300)

    assert updated["elapsed_time"] == 300
    assert updated["remaining_time"] == 1500
