"""Tests for BKT and confidence-based mastery updates."""

import pytest

from src.core.mastery_model import BKTMasteryModel


def test_bkt_model_init_defaults() -> None:
    """Default constructor values should match requirements."""
    model = BKTMasteryModel()
    assert model.guess_prob == 0.2
    assert model.slip_prob == 0.1
    assert model.learn_rate == 0.3


def test_update_correct_answer_increases_mastery() -> None:
    """Correct response should raise mastery."""
    model = BKTMasteryModel()
    prior = 0.3
    updated = model.update(mastery_prior=prior, is_correct=True)
    assert updated > prior


def test_update_incorrect_answer_decreases_mastery() -> None:
    """Incorrect response should lower mastery."""
    model = BKTMasteryModel()
    prior = 0.7
    updated = model.update(mastery_prior=prior, is_correct=False)
    assert updated < prior


def test_multiple_correct_answers_converge_towards_one() -> None:
    """Repeated correct observations should approach mastery ceiling."""
    model = BKTMasteryModel()
    mastery = 0.2
    for _ in range(8):
        mastery = model.update(mastery_prior=mastery, is_correct=True)
    assert mastery > 0.95


def test_compute_global_mastery_weighted_average() -> None:
    """Global mastery should follow weighted mean."""
    model = BKTMasteryModel()
    mastery_scores = {"函数": 0.9, "极限": 0.6, "导数定义": 0.3}
    concept_weights = {"函数": 1.0, "极限": 2.0, "导数定义": 3.0}
    global_mastery = model.compute_global_mastery(mastery_scores, concept_weights)

    expected = (0.9 * 1.0 + 0.6 * 2.0 + 0.3 * 3.0) / 6.0
    assert global_mastery == pytest.approx(expected)


def test_confidence_update_follows_alpha_formula() -> None:
    """Confidence update should match requirement formula."""
    model = BKTMasteryModel(alpha=0.7)
    updated = model.update_from_confidence(mastery_prior=0.5, answer_confidence=1.0)
    assert updated == pytest.approx(0.65)


def test_hybrid_strategy_combines_binary_and_confidence_signals() -> None:
    """Hybrid strategy should apply BKT then confidence blending."""
    model = BKTMasteryModel(alpha=0.7)
    updated = model.update_with_strategy(
        mastery_prior=0.4,
        strategy="hybrid",
        is_correct=True,
        answer_confidence=0.9,
    )
    assert 0.4 < updated <= 1.0


def test_assess_confidence_returns_probability_range() -> None:
    """Confidence assessor output should always be clipped to [0, 1]."""
    model = BKTMasteryModel()
    confidence = model.assess_confidence("导数是切线斜率，因为是极限过程。", "导数")
    assert 0.0 <= confidence <= 1.0
