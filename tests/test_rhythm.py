"""Tests for rhythm mode decision and path compression."""

from src.core.rhythm_controller import compress_path, decide_mode


def test_decide_mode_returns_accelerated_when_time_is_late_and_mastery_low() -> None:
    """Requirement case: progress=0.6 and mastery=0.2."""
    assert decide_mode(0.6, 0.2) == "accelerated"


def test_decide_mode_returns_remedial_when_early_and_mastery_very_low() -> None:
    """Requirement case: progress=0.3 and mastery=0.15."""
    assert decide_mode(0.3, 0.15) == "remedial"


def test_decide_mode_returns_wrap_up_when_near_end_and_mastery_insufficient() -> None:
    """Requirement case: progress=0.85 and mastery=0.4."""
    assert decide_mode(0.85, 0.4) == "wrap_up"


def test_decide_mode_returns_normal_for_non_triggering_values() -> None:
    """Normal mode should be the default fallback."""
    assert decide_mode(0.4, 0.6) == "normal"


def test_compress_path_keeps_start_and_target() -> None:
    """Path compression should preserve boundary concepts."""
    path = ["函数", "极限", "割线", "切线", "导数定义", "导数的几何意义"]
    compressed = compress_path(path, target="导数的几何意义", threshold=0.4)

    assert compressed[0] == "函数"
    assert compressed[-1] == "导数的几何意义"
    assert len(compressed) < len(path)
