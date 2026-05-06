"""Tests for prompt rendering and tutor style differences."""

from config.prompts import (
    render_evaluator_prompt,
    render_supervisor_prompt,
    render_tutor_prompt,
)
from src.agents.tutor import TutorAgent
from src.core.state import create_initial_state


def test_prompt_templates_render_without_missing_variables() -> None:
    """All prompt templates should render with runtime values."""
    supervisor_prompt = render_supervisor_prompt(
        time_progress=0.62,
        global_mastery=0.28,
        current_mode="accelerated",
    )
    tutor_prompt = render_tutor_prompt(
        mode="remedial",
        concept="极限",
        core_idea="极限描述逼近过程。",
        prerequisite="函数",
    )
    evaluator_prompt = render_evaluator_prompt(
        concept="导数定义",
        user_response="导数是变化率在极限意义下的刻画。",
    )

    assert "0.62" in supervisor_prompt
    assert "0.28" in supervisor_prompt
    assert "accelerated" in supervisor_prompt
    assert "极限" in tutor_prompt
    assert "函数" in tutor_prompt
    assert "导数定义" in evaluator_prompt


def test_tutor_output_varies_by_mode() -> None:
    """Tutor style should differ across pacing modes."""
    tutor = TutorAgent()
    base_state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "切线", "导数定义", "导数的几何意义"],
    )
    base_state["current_concept"] = "导数定义"

    normal_state = dict(base_state)
    normal_state["pacing_mode"] = "normal"

    accelerated_state = dict(base_state)
    accelerated_state["pacing_mode"] = "accelerated"

    remedial_state = dict(base_state)
    remedial_state["pacing_mode"] = "remedial"

    wrap_up_state = dict(base_state)
    wrap_up_state["pacing_mode"] = "wrap_up"

    normal_text = tutor.respond(normal_state)
    accelerated_text = tutor.respond(accelerated_state)
    remedial_text = tutor.respond(remedial_state)
    wrap_up_text = tutor.respond(wrap_up_state)

    assert "正常模式" in normal_text
    assert "加速模式" in accelerated_text
    assert "补救模式" in remedial_text
    assert "总结模式" in wrap_up_text
    assert len({normal_text, accelerated_text, remedial_text, wrap_up_text}) == 4
