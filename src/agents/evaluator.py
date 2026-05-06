"""Evaluator agent for mastery updates."""

from __future__ import annotations

from typing import Dict, Literal, TypedDict

from config.prompts import render_evaluator_prompt
from src.core.knowledge_graph import KnowledgeGraph
from src.core.mastery_model import BKTMasteryModel
from src.core.state import ChronosState
from src.utils.llm_client import LLMClient


class EvaluationResult(TypedDict):
    """Structured evaluation output consumed by supervisor/workflow."""

    concept: str
    strategy: Literal["bkt", "llm", "hybrid"]
    updated_mastery: float
    global_mastery: float
    confidence: float | None
    mastery_scores: Dict[str, float]


class EvaluatorAgent:
    """Estimate mastery from user response using selectable strategy."""

    def __init__(
        self,
        mastery_model: BKTMasteryModel | None = None,
        knowledge_graph: KnowledgeGraph | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.mastery_model = mastery_model or BKTMasteryModel()
        self.knowledge_graph = knowledge_graph or KnowledgeGraph()
        self.llm_client = llm_client or LLMClient()

    def evaluate(
        self,
        state: ChronosState,
        user_response: str,
        question_type: Literal["objective", "open_ended", "hybrid"] = "open_ended",
        is_correct: bool | None = None,
    ) -> EvaluationResult:
        """Update current concept mastery and return global aggregation."""
        concept = state["current_concept"]
        prior = state["mastery_score"].get(concept, 0.2)

        confidence: float | None = None
        if question_type == "objective":
            correctness = self._resolve_correctness(user_response=user_response, is_correct=is_correct)
            strategy: Literal["bkt", "llm", "hybrid"] = "bkt"
            updated_mastery = self.mastery_model.update(mastery_prior=prior, is_correct=correctness)
        elif question_type == "hybrid":
            confidence = self._score_open_ended_response(concept=concept, user_response=user_response)
            llm_judgement = (confidence or 0.0) >= 0.6
            if is_correct is None:
                correctness = llm_judgement
            else:
                correctness = is_correct and llm_judgement
            strategy = "hybrid"
            updated_mastery = self.mastery_model.update(mastery_prior=prior, is_correct=correctness)
        else:
            confidence = self._score_open_ended_response(concept=concept, user_response=user_response)
            correctness = (confidence or 0.0) >= 0.6
            strategy = "llm"
            updated_mastery = self.mastery_model.update(mastery_prior=prior, is_correct=correctness)

        mastery_scores = dict(state["mastery_score"])
        mastery_scores[concept] = updated_mastery

        concept_weights = {
            node: self.knowledge_graph.get_difficulty(node) if node in self.knowledge_graph.concepts else 1.0
            for node in mastery_scores
        }
        global_mastery = self.mastery_model.compute_global_mastery(mastery_scores, concept_weights)

        return {
            "concept": concept,
            "strategy": strategy,
            "updated_mastery": updated_mastery,
            "global_mastery": global_mastery,
            "confidence": confidence,
            "mastery_scores": mastery_scores,
        }

    @staticmethod
    def _resolve_correctness(user_response: str, is_correct: bool | None) -> bool:
        if is_correct is not None:
            return is_correct

        normalized = user_response.strip().lower()
        negative_markers = ("不知道", "不懂", "不会", "错", "wrong", "no")
        if any(marker in normalized for marker in negative_markers):
            return False
        return True

    def _score_open_ended_response(self, concept: str, user_response: str) -> float:
        """Score short-answer quality with LLM API; fallback to heuristic."""
        prompt = render_evaluator_prompt(concept=concept, user_response=user_response)
        llm_raw = self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=32,
        )
        llm_score = self.llm_client.parse_float(llm_raw)
        if llm_score is not None:
            return llm_score
        return self.mastery_model.assess_confidence(user_response=user_response, concept=concept)
