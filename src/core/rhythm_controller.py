"""Rhythm control algorithms for mode decision and path compression."""

from __future__ import annotations

import math
from typing import List

from config.settings import PACING_THRESHOLDS


def decide_mode(time_progress: float, global_mastery: float) -> str:
    """Select pacing mode from time progress and mastery thresholds."""
    progress = max(0.0, min(1.0, time_progress))
    mastery = max(0.0, min(1.0, global_mastery))

    if (
        progress > PACING_THRESHOLDS.wrap_up_time_progress
        and mastery < PACING_THRESHOLDS.wrap_up_mastery_max
    ):
        return "wrap_up"
    if (
        progress > PACING_THRESHOLDS.accelerated_time_progress
        and mastery < PACING_THRESHOLDS.accelerated_mastery_max
    ):
        return "accelerated"
    if (
        progress < PACING_THRESHOLDS.remedial_time_progress_max
        and mastery < PACING_THRESHOLDS.remedial_mastery_max
    ):
        return "remedial"
    return "normal"


def compress_path(path: List[str], target: str, threshold: float) -> List[str]:
    """Compress a learning path while preserving start and target concepts.

    `threshold` is interpreted as a keep ratio in [0, 1]:
    - 1.0 keeps the original path
    - 0.0 keeps only the first concept and target
    """
    if not path:
        return [target]

    unique_path = _unique_preserve_order(path)
    if unique_path[-1] != target:
        unique_path.append(target)

    keep_ratio = max(0.0, min(1.0, threshold))
    if keep_ratio >= 1.0:
        return unique_path

    if len(unique_path) <= 2:
        return unique_path

    # Keep at least start and target; fill middle points proportionally.
    target_len = max(2, math.ceil(len(unique_path) * keep_ratio))
    middle = unique_path[1:-1]
    middle_to_keep = max(0, target_len - 2)
    if middle_to_keep == 0:
        return [unique_path[0], unique_path[-1]]

    step = len(middle) / middle_to_keep
    selected_middle = [middle[min(int(i * step), len(middle) - 1)] for i in range(middle_to_keep)]
    selected_middle = _unique_preserve_order(selected_middle)
    return [unique_path[0], *selected_middle, unique_path[-1]]


def _unique_preserve_order(items: List[str]) -> List[str]:
    """Remove duplicates while preserving first-seen order."""
    seen: set[str] = set()
    unique_items: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        unique_items.append(item)
    return unique_items
