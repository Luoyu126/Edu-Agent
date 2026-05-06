"""Mastery estimation with decoupled BKT and confidence evaluators."""

from __future__ import annotations

from typing import Dict, Literal, Protocol

from config.settings import BKT_CONFIG


class ConfidenceAssessor(Protocol):
    """Interface for confidence scoring backends (LLM/heuristic/etc.)."""

    def assess_confidence(self, user_response: str, concept: str) -> float:
        """Return understanding confidence in [0, 1]."""


class HeuristicConfidenceAssessor:
    """Simple local fallback scorer used before real LLM integration."""

    def assess_confidence(self, user_response: str, concept: str) -> float:
        text = user_response.strip()
        if not text:
            return 0.0

        score = 0.35
        if concept and concept in text:
            score += 0.2
        if len(text) >= 12:
            score += 0.2
        if any(token in text for token in ("因为", "所以", "因此", "斜率", "极限", "切线")):
            score += 0.25
        if any(token in text for token in ("不知道", "不会", "不懂", "乱说")):
            score -= 0.3
        return max(0.0, min(1.0, score))


class BKTMasteryModel:
    """Bayesian Knowledge Tracing with optional confidence-based updates."""

    def __init__(
        self,
        guess_prob: float = BKT_CONFIG.guess_prob,
        slip_prob: float = BKT_CONFIG.slip_prob,
        learn_rate: float = BKT_CONFIG.learn_rate,
        alpha: float = BKT_CONFIG.alpha,
        confidence_assessor: ConfidenceAssessor | None = None,
    ) -> None:
        self.guess_prob = guess_prob
        self.slip_prob = slip_prob
        self.learn_rate = learn_rate
        self.alpha = alpha
        self.confidence_assessor = confidence_assessor or HeuristicConfidenceAssessor()

    def update(self, mastery_prior: float, is_correct: bool) -> float:
        """Pure BKT update based on binary correctness signal."""
        prior = self._clamp_probability(mastery_prior)
        if is_correct:
            numerator = prior * (1 - self.slip_prob)
            denominator = numerator + (1 - prior) * self.guess_prob
        else:
            numerator = prior * self.slip_prob
            denominator = numerator + (1 - prior) * (1 - self.guess_prob)

        if denominator <= 0:
            posterior = prior
        else:
            posterior = numerator / denominator

        posterior_with_learning = posterior + (1 - posterior) * self.learn_rate
        return self._clamp_probability(posterior_with_learning)

    def update_from_confidence(
        self,
        mastery_prior: float,
        answer_confidence: float,
        alpha: float | None = None,
    ) -> float:
        """Soft update using confidence signal from open-ended responses."""
        prior = self._clamp_probability(mastery_prior)
        confidence = self._clamp_probability(answer_confidence)
        blend_alpha = self.alpha if alpha is None else self._clamp_probability(alpha)
        updated = prior * blend_alpha + confidence * (1 - blend_alpha)
        return self._clamp_probability(updated)

    def update_with_strategy(
        self,
        mastery_prior: float,
        strategy: Literal["bkt", "llm", "hybrid"],
        is_correct: bool | None = None,
        answer_confidence: float | None = None,
    ) -> float:
        """Composable update entrypoint for scheduler-controlled strategies."""
        if strategy == "bkt":
            if is_correct is None:
                raise ValueError("is_correct is required for strategy='bkt'")
            return self.update(mastery_prior=mastery_prior, is_correct=is_correct)

        if strategy == "llm":
            if answer_confidence is None:
                raise ValueError("answer_confidence is required for strategy='llm'")
            return self.update_from_confidence(mastery_prior=mastery_prior, answer_confidence=answer_confidence)

        if strategy == "hybrid":
            if is_correct is None or answer_confidence is None:
                raise ValueError("Both is_correct and answer_confidence are required for strategy='hybrid'")
            bkt_updated = self.update(mastery_prior=mastery_prior, is_correct=is_correct)
            return self.update_from_confidence(mastery_prior=bkt_updated, answer_confidence=answer_confidence)

        raise ValueError(f"Unknown update strategy: {strategy}")

    def compute_global_mastery(
        self,
        mastery_scores: Dict[str, float],
        concept_weights: Dict[str, float],
    ) -> float:
        """Compute weighted global mastery score."""
        if not mastery_scores:
            return 0.0

        if not concept_weights:
            return sum(self._clamp_probability(v) for v in mastery_scores.values()) / len(mastery_scores)

        weighted_sum = 0.0
        total_weight = 0.0
        for concept, score in mastery_scores.items():
            weight = concept_weights.get(concept, 1.0)
            weighted_sum += self._clamp_probability(score) * weight
            total_weight += weight

        if total_weight <= 0:
            return 0.0
        return self._clamp_probability(weighted_sum / total_weight)

    def assess_confidence(self, user_response: str, concept: str) -> float:
        """Delegate confidence assessment to pluggable backend."""
        confidence = self.confidence_assessor.assess_confidence(user_response=user_response, concept=concept)
        return self._clamp_probability(confidence)

    @staticmethod
    def _clamp_probability(value: float) -> float:
        return max(0.0, min(1.0, value))
