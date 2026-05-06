"""Tests for LLM-enabled planner, evaluator, and tutor behaviors."""

from src.agents.evaluator import EvaluatorAgent
from src.agents.planner import PlannerAgent
from src.agents.tutor import TutorAgent
from src.core.state import create_initial_state


class StubLLMClient:
    """Simple deterministic test double for LLM client."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        chat_response: str | None = None,
        parsed_path: list[str] | None = None,
        parsed_float: float | None = None,
    ) -> None:
        self.enabled = enabled
        self._chat_response = chat_response
        self._parsed_path = parsed_path
        self._parsed_float = parsed_float

    def chat(self, **_: object) -> str | None:
        return self._chat_response

    def chat_stream(self, **_: object):
        if self._chat_response is None:
            return None

        def _gen():
            yield self._chat_response

        return _gen()

    def parse_path_json(self, _: str | None) -> list[str] | None:
        return self._parsed_path

    def parse_float(self, _: str | None) -> float | None:
        return self._parsed_float


class StubMasteryModel:
    """Deterministic mastery model to verify evaluator control flow."""

    def update(self, mastery_prior: float, is_correct: bool) -> float:
        _ = mastery_prior
        return 0.9 if is_correct else 0.1

    def assess_confidence(self, user_response: str, concept: str) -> float:
        _ = (user_response, concept)
        return 0.33

    def compute_global_mastery(self, mastery_scores: dict[str, float], concept_weights: dict[str, float]) -> float:
        _ = concept_weights
        return sum(mastery_scores.values()) / len(mastery_scores)


def test_tutor_uses_llm_output_when_available() -> None:
    """Tutor should return LLM-generated content when provided."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
    )
    tutor = TutorAgent(llm_client=StubLLMClient(chat_response="这是来自模型的引导问题。"))
    assert tutor.respond(state) == "这是来自模型的引导问题。"


def test_tutor_stream_emits_incremental_chunks() -> None:
    """Streaming API should surface tutor chunks progressively."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
    )

    class ChunkLLM(StubLLMClient):
        def chat_stream(self, **_: object):
            def _gen():
                yield "第一句。"
                yield "第二句。"

            return _gen()

    tutor = TutorAgent(llm_client=ChunkLLM())
    chunks = list(tutor.respond_stream(state))
    assert chunks == ["第一句。", "第二句。"]


def test_planner_refined_path_filters_unknown_concepts_and_keeps_target() -> None:
    """LLM path refinement should reject unknown concepts and append target."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "切线", "导数定义", "导数的几何意义"],
    )
    planner = PlannerAgent(llm_client=StubLLMClient(parsed_path=["未知概念", "导数定义"]))
    baseline = ["函数", "极限", "导数定义", "导数的几何意义"]

    refined = planner._llm_refine_path(state, baseline)
    assert refined == ["导数定义", "导数的几何意义"]


def test_evaluator_open_ended_uses_llm_score_and_bkt_update() -> None:
    """Open-ended branch should map LLM score to correctness then apply BKT update."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
        mastery_score={"函数": 0.2},
    )
    state["current_concept"] = "函数"
    evaluator = EvaluatorAgent(
        mastery_model=StubMasteryModel(),
        llm_client=StubLLMClient(chat_response="0.91", parsed_float=0.91),
    )

    result = evaluator.evaluate(
        state=state,
        user_response="函数描述输入和输出关系。",
        question_type="open_ended",
    )
    assert result["strategy"] == "llm"
    assert result["confidence"] == 0.91
    assert result["updated_mastery"] == 0.9


def test_evaluator_falls_back_to_heuristic_when_llm_parse_fails() -> None:
    """If LLM score cannot be parsed, evaluator should use heuristic fallback."""
    state = create_initial_state(
        target_concept="导数的几何意义",
        learning_path=["函数", "极限", "导数定义", "导数的几何意义"],
        mastery_score={"函数": 0.2},
    )
    state["current_concept"] = "函数"
    evaluator = EvaluatorAgent(
        mastery_model=StubMasteryModel(),
        llm_client=StubLLMClient(chat_response="N/A", parsed_float=None),
    )

    result = evaluator.evaluate(
        state=state,
        user_response="我不太确定。",
        question_type="open_ended",
    )
    assert result["confidence"] == 0.33
    assert result["updated_mastery"] == 0.1
