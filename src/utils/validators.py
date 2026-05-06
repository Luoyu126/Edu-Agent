"""Validation helpers placeholder for Phase 0."""

from __future__ import annotations


def non_empty_text(value: str) -> bool:
    """Basic string validator."""
    return bool(value and value.strip())
