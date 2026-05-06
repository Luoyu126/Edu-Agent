"""LangGraph workflow definitions for ChronosTutor multi-agent orchestration."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from config.prompts import EVALUATOR_PROMPT, SUPERVISOR_PROMPT, TUTOR_PROMPT
from src.agents.evaluator import EvaluatorAgent
from src.agents.planner import PlannerAgent
from src.agents.supervisor import SupervisorAgent
from src.agents.tutor import TutorAgent
from src.core.state import ChronosState, advance_time


class WorkflowState(ChronosState, total=False):
    """Chronos state plus per-turn runtime fields."""

    user_response: str
    question_type: Literal["objective", "open_ended", "hybrid"]
    is_correct: bool
    turn_seconds: int
    tutor_response: str
    mode_reason: str
    evaluation_strategy: str
    next_agent: str
    adjust_path: bool
    skip_current: bool


def build_workflow(
    supervisor: SupervisorAgent | None = None,
    checkpointer: InMemorySaver | None = None,
):
    """Build deterministic workflow graph for local testing and CLI demo."""
    active_supervisor = supervisor or SupervisorAgent()
    graph = StateGraph(WorkflowState)

    def evaluator_node(state: WorkflowState) -> dict:
        user_response = state.get("user_response", "").strip()
        if not user_response:
            return {}

        question_type = state.get("question_type", "open_ended")
        is_correct = state.get("is_correct")
        result = active_supervisor.evaluator.evaluate(
            state=state,
            user_response=user_response,
            question_type=question_type,
            is_correct=is_correct,
        )
        return {
            "dialogue_history": [
                *state["dialogue_history"],
                {"role": "user", "content": user_response},
            ],
            "mastery_score": result["mastery_scores"],
            "global_mastery": result["global_mastery"],
            "evaluation_strategy": result["strategy"],
        }

    def supervisor_node(state: WorkflowState) -> dict:
        turn_seconds = int(state.get("turn_seconds", 60))
        timed_state = advance_time(state, delta_seconds=turn_seconds)
        decision = active_supervisor.decide(timed_state)
        return {
            "elapsed_time": timed_state["elapsed_time"],
            "remaining_time": timed_state["remaining_time"],
            "pacing_mode": decision.next_mode,
            "mode_reason": decision.reason,
            "next_agent": decision.next_agent,
            "adjust_path": decision.adjust_path,
            "skip_current": decision.skip_current,
        }

    def planner_node(state: WorkflowState) -> dict:
        if state.get("adjust_path") or state.get("next_agent") == "Planner":
            planned_path = active_supervisor.planner.plan(state)
        else:
            planned_path = list(state.get("learning_path", []))
            if state.get("skip_current") and len(planned_path) > 1:
                current = state.get("current_concept")
                if current in planned_path:
                    idx = planned_path.index(current)
                    planned_path = [*planned_path[:idx], *planned_path[idx + 1 :]]
                else:
                    planned_path = planned_path[1:]
            if not planned_path:
                planned_path = active_supervisor.planner.plan(state)
        current_concept = planned_path[0] if planned_path else state["target_concept"]
        return {
            "learning_path": planned_path,
            "current_concept": current_concept,
        }

    def tutor_node(state: WorkflowState) -> dict:
        tutor_response = active_supervisor.tutor.respond(state)
        return {
            "tutor_response": tutor_response,
            "dialogue_history": [
                *state["dialogue_history"],
                {"role": "assistant", "content": tutor_response},
            ],
            "script_index": state["script_index"] + 1,
        }

    graph.add_node("evaluator", evaluator_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("planner", planner_node)
    graph.add_node("tutor", tutor_node)

    graph.add_edge(START, "evaluator")
    graph.add_edge("evaluator", "supervisor")
    graph.add_edge("supervisor", "planner")
    graph.add_edge("planner", "tutor")
    graph.add_edge("tutor", END)

    return graph.compile(checkpointer=checkpointer)


def build_prebuilt_supervisor_workflow(model, checkpointer: InMemorySaver | None = None):
    """Build LangGraph Supervisor workflow using create_supervisor.

    This function is API-ready for real LLM mode while `build_workflow`
    stays deterministic for local tests.
    """
    tutor_agent = create_react_agent(
        model=model,
        tools=[],
        name="tutor",
        prompt=TUTOR_PROMPT,
    )
    planner_agent = create_react_agent(
        model=model,
        tools=[],
        name="planner",
        prompt=(
            "你是路径规划Agent。根据掌握度和目标概念，输出下一步学习路径，"
            "优先保证前置依赖完整，在加速模式下允许压缩路径。"
        ),
    )
    evaluator_agent = create_react_agent(
        model=model,
        tools=[],
        name="evaluator",
        prompt=EVALUATOR_PROMPT,
    )

    supervisor_graph = create_supervisor(
        agents=[tutor_agent, planner_agent, evaluator_agent],
        model=model,
        prompt=SUPERVISOR_PROMPT,
        supervisor_name="chronos_supervisor",
    )
    return supervisor_graph.compile(checkpointer=checkpointer)
