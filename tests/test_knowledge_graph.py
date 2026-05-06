"""Tests for JSON knowledge graph behavior."""

from src.core.knowledge_graph import KnowledgeGraph


def test_get_prerequisite_chain_for_target_concept() -> None:
    """Should return a valid prerequisite chain for target concept."""
    kg = KnowledgeGraph()
    chain = kg.get_prerequisite_chain("导数的几何意义")

    assert chain == ["函数", "极限", "割线", "切线", "导数定义"]


def test_plan_path_returns_expected_learning_order() -> None:
    """Planned path should follow prerequisite-first ordering."""
    kg = KnowledgeGraph()
    path = kg.plan_path(start="函数", target="导数的几何意义", mastery={})

    assert path == ["函数", "极限", "割线", "切线", "导数定义", "导数的几何意义"]


def test_plan_path_skips_mastered_concepts() -> None:
    """Mastered concepts should be omitted from non-target steps."""
    kg = KnowledgeGraph()
    mastery = {"函数": 0.95, "极限": 0.9, "割线": 0.85}
    path = kg.plan_path(start="函数", target="导数的几何意义", mastery=mastery)

    assert path == ["切线", "导数定义", "导数的几何意义"]
