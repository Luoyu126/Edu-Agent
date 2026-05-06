"""LLM-driven Supervisor orchestrating planner, tutor, and evaluator."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, TypedDict

from langchain_openai import ChatOpenAI

from config.prompts import SUPERVISOR_SYSTEM_PROMPT, build_supervisor_prompt
from config.settings import LLM_CONFIG
from src.agents.evaluator import EvaluatorAgent
from src.agents.planner import PlannerAgent
from src.agents.supervisor_models import SupervisorDecision
from src.agents.tutor import TutorAgent
from src.core.state import ChronosState, advance_time


class SupervisorResult(TypedDict):
    """Structured result for one orchestration turn."""

    state: ChronosState
    tutor_response: str
    mode_reason: str
    evaluation_strategy: str | None


class PreparedTurn(TypedDict):
    """Intermediate orchestration output before tutor generation."""

    state: ChronosState
    mode_reason: str
    evaluation_strategy: str | None
    decision: SupervisorDecision


class Supervisor:
    """Coordinates all sub-agents for each tutoring turn."""

    MODE_RULE_BASED = "rule"
    MODE_LLM_BASED = "llm"

    def __init__(
        self,
        planner: PlannerAgent | None = None,
        tutor: TutorAgent | None = None,
        evaluator: EvaluatorAgent | None = None,
        mode: str = MODE_LLM_BASED,
        llm: ChatOpenAI | None = None,
    ) -> None:
        self.planner = planner or PlannerAgent()
        self.tutor = tutor or TutorAgent()
        self.evaluator = evaluator or EvaluatorAgent()
        self.mode = mode
        self.system_prompt = SUPERVISOR_SYSTEM_PROMPT

        self.llm = llm or _build_chat_openai()
        self.llm_with_structure = self.llm.with_structured_output(SupervisorDecision) if self.llm else None

    def run(
        self,
        state: ChronosState,
        user_response: str = "",
        question_type: Literal["objective", "open_ended", "hybrid"] = "open_ended",
        is_correct: bool | None = None,
        turn_seconds: int = 60,
    ) -> SupervisorResult:
        """Run one full loop: evaluate -> decide mode -> plan -> tutor."""
        prepared = self.prepare_turn(
            state=state,
            user_response=user_response,
            question_type=question_type,
            is_correct=is_correct,
            turn_seconds=turn_seconds,
        )
        tutor_response = self.tutor.respond(prepared["state"])
        updated_state = self.finalize_turn(prepared["state"], tutor_response)

        return {
            "state": updated_state,
            "tutor_response": tutor_response,
            "mode_reason": prepared["decision"].reason,
            "evaluation_strategy": prepared["evaluation_strategy"],
        }

    def run_stream(
        self,
        state: ChronosState,
        user_response: str = "",
        question_type: Literal["objective", "open_ended", "hybrid"] = "open_ended",
        is_correct: bool | None = None,
        turn_seconds: int = 60,
    ) -> tuple[PreparedTurn, Iterator[str]]:
        """Prepare a turn and return tutor response stream iterator."""
        prepared = self.prepare_turn(
            state=state,
            user_response=user_response,
            question_type=question_type,
            is_correct=is_correct,
            turn_seconds=turn_seconds,
        )
        return prepared, self.tutor.respond_stream(prepared["state"])

    def prepare_turn(
        self,
        state: ChronosState,
        user_response: str = "",
        question_type: Literal["objective", "open_ended", "hybrid"] = "open_ended",
        is_correct: bool | None = None,
        turn_seconds: int = 60,
    ) -> PreparedTurn:
        """Evaluate + schedule + plan before generating tutor content."""
        updated_state: ChronosState = dict(state)
        dialogue_history = list(updated_state["dialogue_history"])

        if user_response.strip():
            dialogue_history.append({"role": "user", "content": user_response})
            eval_result = self.evaluator.evaluate(
                state=updated_state,
                user_response=user_response,
                question_type=question_type,
                is_correct=is_correct,
            )
            updated_state["mastery_score"] = eval_result["mastery_scores"]
            updated_state["global_mastery"] = eval_result["global_mastery"]
            evaluation_strategy = eval_result["strategy"]
        else:
            evaluation_strategy = None

        updated_state["dialogue_history"] = dialogue_history
        updated_state = advance_time(updated_state, delta_seconds=turn_seconds)

        decision = self.decide(updated_state)
        updated_state["pacing_mode"] = decision.next_mode

        should_adjust_path = decision.adjust_path or decision.next_agent == "Planner"
        learning_path = list(updated_state["learning_path"])
        if should_adjust_path:
            learning_path = self.planner.plan(updated_state)

        if decision.skip_current:
            learning_path = self._skip_current_concept(updated_state, learning_path)

        if not learning_path:
            learning_path = self.planner.plan(updated_state)
        updated_state["learning_path"] = learning_path
        if learning_path:
            updated_state["current_concept"] = learning_path[0]

        return {
            "state": updated_state,
            "mode_reason": decision.reason,
            "evaluation_strategy": evaluation_strategy,
            "decision": decision,
        }

    @staticmethod
    def finalize_turn(state: ChronosState, tutor_response: str) -> ChronosState:
        """Append assistant output and increment script index."""
        updated_state: ChronosState = dict(state)
        updated_state["dialogue_history"] = [
            *updated_state["dialogue_history"],
            {"role": "assistant", "content": tutor_response},
        ]
        updated_state["script_index"] += 1
        return updated_state

    def decide(self, state: ChronosState, conversation_summary: str = "") -> SupervisorDecision:
        """LLM-driven decision entrypoint with fallback strategy."""
        if self.mode == self.MODE_RULE_BASED:
            return self._fallback_rule_decision(state)

        return self._llm_based_decision(state, conversation_summary=conversation_summary)

    def _llm_based_decision(self, state: ChronosState, conversation_summary: str = "") -> SupervisorDecision:
        if self.llm_with_structure is None:
            return self._fallback_rule_decision(state)

        remaining_ratio = self._compute_remaining_ratio(state)
        current_mastery = self._extract_current_mastery(state)
        global_mastery = state.get("global_mastery", 0.5)
        current_mode = state.get("pacing_mode", "normal")
        remaining_path = self._extract_remaining_path(state)
        recent_behavior = self._extract_recent_behavior(state)

        user_prompt = build_supervisor_prompt(
            time_ratio=remaining_ratio,
            current_mastery=current_mastery,
            global_mastery=global_mastery,
            current_mode=current_mode,
            remaining_path=remaining_path,
            recent_behavior=recent_behavior,
            conversation_summary=conversation_summary or self._build_conversation_summary(state),
        )
        try:
            decision = self.llm_with_structure.invoke(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
        except Exception:
            return self._fallback_rule_decision(state)

        if isinstance(decision, SupervisorDecision):
            return decision
        try:
            return SupervisorDecision.model_validate(decision)
        except Exception:
            return self._fallback_rule_decision(state)

    def _fallback_rule_decision(self, state: ChronosState) -> SupervisorDecision:
        """Rule-based fallback to keep orchestrator robust."""
        remaining_ratio = self._compute_remaining_ratio(state)
        mastery = state.get("global_mastery", 0.5)
        adjust_path = False

        if remaining_ratio < 0.15:
            mode = "wrap_up"
            reason = "Fallback: remaining time <= 15%, switch to wrap-up."
        elif remaining_ratio < 0.5 and mastery < 0.3:
            mode = "accelerated"
            reason = "Fallback: time pressure + low mastery, accelerate."
            adjust_path = True
        elif remaining_ratio > 0.5 and mastery < 0.2:
            mode = "remedial"
            reason = "Fallback: early phase with very low mastery, remedial."
            adjust_path = True
        else:
            mode = "normal"
            reason = "Fallback: keep normal mode."

        return SupervisorDecision(
            next_mode=mode,
            next_agent="Tutor",
            reason=reason,
            adjust_path=adjust_path,
            skip_current=False,
        )

    def _extract_recent_behavior(self, state: ChronosState) -> str:
        """Infer user behavior from recent dialogue and current metrics."""
        history = state.get("dialogue_history", [])
        recent = history[-6:]
        if not recent:
            return "用户刚开始学习，暂无交互。"

        user_turns = [item for item in recent if item.get("role") == "user"]
        if not user_turns:
            return "最近以系统输出为主，用户输入较少。"

        negative_markers = ("不知道", "不懂", "不会", "没思路", "错")
        negative_hits = 0
        for item in user_turns[-3:]:
            content = item.get("content", "")
            if any(marker in content for marker in negative_markers):
                negative_hits += 1

        current_mastery = self._extract_current_mastery(state)
        if negative_hits >= 2:
            return f"用户最近多次表达困难（{negative_hits}/3），当前概念掌握度约 {current_mastery:.2f}。"
        return f"最近有 {len(user_turns)} 次用户回答，当前概念掌握度约 {current_mastery:.2f}。"

    @staticmethod
    def _compute_remaining_ratio(state: ChronosState) -> float:
        total_time = max(1, state.get("total_time", 1800))
        elapsed_time = max(0, state.get("elapsed_time", 0))
        ratio = 1.0 - (elapsed_time / total_time)
        return max(0.0, min(1.0, ratio))

    @staticmethod
    def _extract_current_mastery(state: ChronosState) -> float:
        current_concept = state.get("current_concept", "")
        mastery_scores = state.get("mastery_score", {})
        if current_concept and current_concept in mastery_scores:
            return float(mastery_scores[current_concept])
        return float(state.get("global_mastery", 0.5))

    @staticmethod
    def _extract_remaining_path(state: ChronosState) -> list[str]:
        learning_path = list(state.get("learning_path", []))
        current_concept = state.get("current_concept", "")
        if current_concept in learning_path:
            return learning_path[learning_path.index(current_concept) :]
        return learning_path

    @staticmethod
    def _build_conversation_summary(state: ChronosState) -> str:
        history = state.get("dialogue_history", [])
        if not history:
            return ""
        snippets = [f"{item.get('role', 'unknown')}: {item.get('content', '')}" for item in history[-4:]]
        return " | ".join(snippets)

    @staticmethod
    def _skip_current_concept(state: ChronosState, path: list[str]) -> list[str]:
        if not path:
            return path
        current = state.get("current_concept")
        if current in path and len(path) > 1:
            idx = path.index(current)
            if idx == 0:
                return path[1:]
            return [*path[:idx], *path[idx + 1 :]]
        if len(path) > 1:
            return path[1:]
        return path


def _normalize_chat_model_base_url(url: str) -> str:
    """Normalize OpenAI-compatible base URL for ChatOpenAI."""
    clean = (url or "").strip().rstrip("/")
    suffix = "/chat/completions"
    if clean.endswith(suffix):
        clean = clean[: -len(suffix)]
    return clean


def _build_chat_openai() -> ChatOpenAI | None:
    """Build default ChatOpenAI client; return None if unavailable."""
    try:
        return ChatOpenAI(
            model=LLM_CONFIG.model_name,
            temperature=0.3,
            api_key=LLM_CONFIG.api_key or None,
            base_url=_normalize_chat_model_base_url(LLM_CONFIG.base_url),
            timeout=LLM_CONFIG.timeout_seconds,
        )
    except Exception:
        return None


# Backward compatibility: keep existing import path stable.
SupervisorAgent = Supervisor
