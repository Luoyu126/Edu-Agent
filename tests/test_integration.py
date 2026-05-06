"""Integration tests for multi-agent orchestration."""

from src.agents.supervisor import SupervisorAgent
from src.core.state import create_initial_state
from src.graph.workflow import build_workflow


def test_supervisor_orchestrates_sub_agents_and_switches_mode() -> None:
    """Supervisor should coordinate mode decision + tutor generation."""
    supervisor = SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED)
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "切线", "导数定义", "导数的几何意义"],
    )
    state["elapsed_time"] = 1080
    state["remaining_time"] = 720
    state["global_mastery"] = 0.2

    result = supervisor.run(state, user_response="", turn_seconds=0)
    updated = result["state"]

    assert updated["pacing_mode"] == "accelerated"
    assert result["tutor_response"]
    assert updated["script_index"] == 1
    assert updated["dialogue_history"][-1]["role"] == "assistant"


def test_workflow_runs_full_agent_chain() -> None:
    """Workflow graph should execute evaluator->supervisor->planner->tutor."""
    app = build_workflow(supervisor=SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED))
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "切线", "导数定义", "导数的几何意义"],
    )
    state.update(
        {
            "user_response": "因为导数是极限下的切线斜率，所以和几何意义相关。",
            "question_type": "hybrid",
            "is_correct": True,
            "turn_seconds": 120,
        }
    )

    output = app.invoke(state)

    assert output["tutor_response"]
    assert output["script_index"] == 1
    assert output["elapsed_time"] == 120
    assert output["evaluation_strategy"] == "hybrid"
    assert output["dialogue_history"][-1]["role"] == "assistant"
